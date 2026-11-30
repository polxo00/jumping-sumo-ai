"""
Web interface for the Jumping Sumo:  https://localhost

  venv\\Scripts\\python.exe server.py [--no-browser]

- Live video (with the AI overlays), keyboard / touch joystick driving.
- Modes: manual, follow person, avoid obstacles, scan the flat, go to a room.
- Connects the PC to the drone's WiFi by itself, retrying until it works, and reconnects
  if the link is lost. Goes back to your previous WiFi when it exits.
- Listens on 127.0.0.1 only: other computers cannot reach it.
- The HTTPS certificate is self-signed (certs/): the browser warns the first time.
"""
import asyncio
import collections
import datetime
import ipaddress
import json
import os
import sys
import threading
import time

import cv2
import numpy as np
from aiohttp import WSMsgType, web

import brains
import mapping
import recorder
import wifi
from sumo import JumpingSumo

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(HERE, "static")
CERT_DIR = os.path.join(HERE, "certs")
CAPTURES = os.path.join(HERE, "captures")

MANUAL_TIMEOUT = 0.4   # s without movement commands from the browser -> stop (safety)
LINK_TIMEOUT = 4.0     # s without any packet from the drone -> link lost


# ------------------------------------------------------------------ HTTPS certificate
def ensure_cert():
    cert, key = os.path.join(CERT_DIR, "localhost.pem"), os.path.join(CERT_DIR, "localhost-key.pem")
    if os.path.exists(cert) and os.path.exists(key):
        return cert, key
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    os.makedirs(CERT_DIR, exist_ok=True)
    k = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now = datetime.datetime.now(datetime.timezone.utc)
    c = (x509.CertificateBuilder()
         .subject_name(name).issuer_name(name).public_key(k.public_key())
         .serial_number(x509.random_serial_number())
         .not_valid_before(now - datetime.timedelta(days=1))
         .not_valid_after(now + datetime.timedelta(days=825))
         .add_extension(x509.SubjectAlternativeName([
             x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), critical=False)
         .sign(k, hashes.SHA256()))
    with open(key, "wb") as f:
        f.write(k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL,
                                serialization.NoEncryption()))
    with open(cert, "wb") as f:
        f.write(c.public_bytes(serialization.Encoding.PEM))
    return cert, key


# ------------------------------------------------------------------ drone service
class DroneService:
    def __init__(self):
        self.drone = None
        self.auto_connect = True
        self.connecting = False
        self.events = collections.deque(maxlen=60)
        self._ev_id = 0
        self._lock = threading.Lock()
        self._raw = (None, -1)
        self.raw_frame = None
        self.out_jpeg, self.out_seq = self._placeholder("Waiting for the drone..."), 0
        self.manual = brains.Brain()
        self.modes = {"manual": self.manual}
        self.brain = self.manual
        self.mode_key = "manual"
        self.last_manual = 0.0
        self.fps = 0.0
        # map
        self.cal = mapping.load_calibration()
        self.odom = mapping.Odometry(self.cal)
        self.fmap = mapping.FlatMap()
        self.pending_rooms = []      # new rooms waiting for a name
        self.rec = None              # data recorder (datasets/) while recording
        self.last_nav_path = []
        # automatic WiFi (disabled when SUMO_IP points to a simulated drone)
        self.wifi_auto = "SUMO_IP" not in os.environ
        cur = wifi.current_ssid() if self.wifi_auto else None
        self.home_ssid = None if wifi.is_drone(cur) else cur
        self.wifi_state = ""
        self._searching_logged = False
        for target in (self._process_loop, self._link_loop, self._control_loop):
            threading.Thread(target=target, daemon=True).start()
        # load YOLO in the background so the AI modes respond at once when selected
        threading.Thread(target=brains.warm_up, daemon=True).start()

    # ---- helpers
    def log(self, text):
        self._ev_id += 1
        self.events.append({"id": self._ev_id, "t": time.strftime("%H:%M:%S"), "text": text})
        if self.rec:
            self.rec.event("log", text=text)
        print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)

    @staticmethod
    def _placeholder(text):
        img = np.full((480, 640, 3), 24, np.uint8)
        cv2.putText(img, text, (40, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2)
        return cv2.imencode(".jpg", img)[1].tobytes()

    @property
    def connected(self):
        return self.drone is not None

    # ---- connection
    def connect(self):
        if self.drone or self.connecting:
            return
        self.connecting = True
        try:
            d = JumpingSumo(ip=os.environ.get("SUMO_IP", "192.168.2.1"), verbose=False)
            d.connect(timeout=2)
            d.last_rx = time.time()
            d.video(True, on_frame=self._on_frame)
            self.drone = d
            self.log("Connected to the drone")
        except OSError:
            pass  # the PC is not on the drone's WiFi or the drone is off
        except Exception as e:
            self.log(f"Connection error: {e}")
        finally:
            self.connecting = False

    def disconnect(self, reason="Disconnected"):
        d, self.drone = self.drone, None
        self._set_mode("manual", self.manual, d)
        if d:
            try:
                d.stop()
                d.video(False)
            except Exception:
                pass
            d.disconnect()
            self.log(reason)
        self.out_jpeg = self._placeholder(reason)
        self.out_seq += 1

    def _link_loop(self):
        while True:
            d = self.drone
            if d is None:
                if self.auto_connect:
                    if self._ensure_wifi():
                        self.connect()
                    if self.drone:
                        self._searching_logged = False
                        self.wifi_state = (wifi.current_ssid() or "") if self.wifi_auto else ""
            elif time.time() - d.last_rx > LINK_TIMEOUT:
                self.disconnect("Lost the drone's signal")
            time.sleep(0.2 if self.drone else 2)

    def _ensure_wifi(self):
        """If the PC is not on the drone's WiFi, look for it and connect (called in a loop until it works).
        Returns True when the PC is on the drone's WiFi."""
        if not self.wifi_auto:
            return True
        try:
            cur = wifi.current_ssid()
            if wifi.is_drone(cur):
                self.wifi_state = cur
                return True
            if not self._searching_logged:
                self.log("Looking for the drone's WiFi (turn the drone on if it is off)...")
                self._searching_logged = True
            self.wifi_state = "Looking for the drone..."
            ssid = wifi.connect_drone(log=self.log)
            self.wifi_state = ssid or "Looking for the drone..."
            return bool(ssid)
        except Exception as e:
            self.wifi_state = f"WiFi error: {e}"
            return False

    def restore_wifi(self):
        if self.wifi_auto and self.home_ssid and wifi.is_drone(wifi.current_ssid()):
            print(f"Going back to WiFi {self.home_ssid}...", flush=True)
            wifi.reconnect(self.home_ssid)

    # ---- control loop: odometry, manual watchdog, navigation without camera
    def _control_loop(self):
        while True:
            d = self.drone
            self.odom.update(d)
            if d is not None and self.rec:
                self.rec.command(d._speed, d._turn, self.odom.pose(), self.mode_key, d.battery,
                                 d.state.get("posture"))
            if d is not None:
                b = self.brain
                if (b is self.manual or getattr(b, "accepts_manual", False)) \
                        and time.time() - self.last_manual > MANUAL_TIMEOUT:
                    d.stop()
                if hasattr(b, "tick"):
                    try:
                        b.tick(d)
                    except Exception as e:
                        self.log(f"Error in {b.name}: {e}")
                        self._set_mode("manual", self.manual)
                if getattr(b, "done", False):
                    self._set_mode("manual", self.manual)
            time.sleep(0.05)

    # ---- video + AI
    def _on_frame(self, jpeg, num):
        with self._lock:
            self._raw = (jpeg, num)
        if self.rec:
            self.rec.frame(jpeg, num)

    def _process_loop(self):
        shown, n, t0 = -1, 0, time.time()
        while True:
            with self._lock:
                jpeg, num = self._raw
            d = self.drone
            if d is None or jpeg is None or num == shown:
                time.sleep(0.005)
            else:
                shown = num
                img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    self.raw_frame = img.copy()
                    b = self.brain
                    try:
                        img = b.step(img, d)
                    except Exception as e:
                        self.log(f"Error in {b.name}: {e}")
                        self._set_mode("manual", self.manual)
                    self.out_jpeg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
                    self.out_seq += 1
                    n += 1
            if time.time() - t0 >= 1:
                self.fps, n, t0 = n / (time.time() - t0), 0, time.time()

    # ---- modes
    def _new_mode(self, key):
        if key not in self.modes:
            try:
                if key == "follow":
                    self.modes[key] = brains.FollowPerson()
                elif key == "avoid":
                    self.modes[key] = brains.AvoidObstacles()
                else:
                    return None
                self.modes[key].log = self.log
            except Exception as e:
                self.log(f"Cannot start this mode: {e}")
                return None
        return self.modes[key]

    def _set_mode(self, key, b, drone=None):
        if self.brain is b:
            return
        old, d = self.brain, drone or self.drone
        if d is not None:
            try:
                old.stop(d)
            except Exception:
                pass
        if isinstance(old, mapping.MapScanner):
            self._finish_scan(old)
        if isinstance(old, mapping.Navigator):
            self.last_nav_path = []
            if not old.done:
                self.log("Navigation cancelled")
        b.log = self.log
        self.brain, self.mode_key = b, key
        self.log(f"Mode: {b.name}")

    def _finish_scan(self, scanner):
        new = scanner.finish()
        self.pending_rooms = [r for r in self.pending_rooms if self.fmap.room(r)] + new
        self.log(f"Map saved: {len(self.fmap.nodes)} places"
                 + (f", {len(new)} new rooms to name" if new else ""))

    # ---- commands from the browser
    def handle(self, m):
        t = m.get("type")
        d = self.drone

        # map commands that do not need the drone
        if t == "room_rename":
            self.fmap.rename_room(int(m["id"]), m.get("name", ""))
            self.pending_rooms = [r for r in self.pending_rooms if r != int(m["id"])]
            self.fmap.save()
            return
        if t == "room_skip":
            self.pending_rooms = [r for r in self.pending_rooms if r != int(m["id"])]
            return
        if t == "room_delete":
            self.fmap.delete_room(int(m["id"]))
            self.pending_rooms = [r for r in self.pending_rooms if r != int(m["id"])]
            self.fmap.save()
            return
        if t == "map_delete":
            self._set_mode("manual", self.manual)
            self.fmap.clear()
            self.pending_rooms = []
            self.odom.set(0, 0, 0)
            self.log("Map deleted")
            return
        if t == "record_start":
            if not self.rec:
                self.rec = recorder.Recorder({"calibration": self.cal, "turn_sign": brains.TURN_SIGN})
                self.log(f"Recording data to {self.rec.summary()['dir']}")
            return
        if t == "record_stop":
            self.stop_recording()
            return
        if t == "connect":
            self.auto_connect = True
            self.connect()
            if not self.drone:
                self.log("Drone not found: is the PC on the JumpingSumo WiFi?")
            return
        if t == "disconnect":
            self.auto_connect = False
            self.disconnect()
            return
        if t in ("mode", "stop") and m.get("mode", "manual") == "manual":
            self._set_mode("manual", self.manual)
            if d:
                d.stop()
            return

        if d is None:
            if t not in ("move",):
                self.log("Connect the drone first")
            return

        if t == "mode":
            b = self._new_mode(m.get("mode"))
            if b:
                self._set_mode(m.get("mode"), b)
        elif t == "scan_start":
            sc = mapping.MapScanner(self.fmap, self.odom, auto=bool(m.get("auto")))
            self._set_mode("scan", sc)
        elif t == "scan_stop":
            if isinstance(self.brain, mapping.MapScanner):
                self._set_mode("manual", self.manual)
        elif t == "goto":
            room = self.fmap.room(int(m["id"]))
            if not room:
                return
            nav = mapping.Navigator(self.fmap, self.odom, room, use_camera=bool(m.get("camera", True)))
            nav.log = self.log
            self._set_mode("nav", nav)
            self.last_nav_path = nav.path_xy()
        elif t == "place_add":
            x, y, _ = self.odom.pose()
            rid = self.fmap.add_room_here(m.get("name", "").strip() or "Place", x, y)
            if rid is None:
                self.log("Scan the flat first")
            else:
                self.fmap.save()
                self.log(f"Place saved: {m.get('name')}")
        elif t == "calibrate":
            self._set_mode("calibrate", mapping.TurnCalibrator(self.cal, lambda: None))
        elif t == "move":
            b = self.brain
            if b is not self.manual and not getattr(b, "accepts_manual", False):
                self._set_mode("manual", self.manual)  # touching the controls stops the AI
            self.last_manual = time.time()
            speed, turn = float(m.get("speed", 0)), float(m.get("turn", 0))
            b = self.brain
            if getattr(b, "hold_until", 0) > time.time():
                d.stop()                      # scanning: holding still for a sharp picture
                return
            if hasattr(b, "max_speed") and b is not self.manual:
                speed = brains.clamp(speed, -b.max_speed, b.max_speed)
                turn = brains.clamp(turn, -b.max_turn, b.max_turn)
            d.move(speed, turn * brains.TURN_SIGN)
        elif t == "jump":
            d.jump("high" if m.get("kind") == "high" else "long")
            if self.rec:
                self.rec.event("jump", kind=m.get("kind", "long"))
        elif t == "posture":
            d.posture(m.get("name", "standing"))
        elif t == "animation":
            d.animation(m.get("name", "spin"))
        elif t == "photo":
            d.take_picture()
            self.log("Photo taken (stored on the drone)")
        elif t == "snapshot":
            img = self.raw_frame
            if img is not None:
                os.makedirs(CAPTURES, exist_ok=True)
                path = os.path.join(CAPTURES, time.strftime("sumo_%Y%m%d_%H%M%S.jpg"))
                cv2.imwrite(path, img)
                self.log(f"Image saved to captures\\{os.path.basename(path)}")

    def stop_recording(self):
        rec, self.rec = self.rec, None
        if rec:
            s = rec.stop()
            self.log(f"Recording saved: {s['dir']} ({s['seconds']} s, {s['frames']} frames, {s['mb']} MB)")

    def stop_all(self):
        self._set_mode("manual", self.manual)
        if self.drone:
            self.drone.stop()

    def status(self):
        d = self.drone
        x, y, th = self.odom.pose()
        b = self.brain
        if isinstance(b, mapping.Navigator) and b.path:
            self.last_nav_path = b.path_xy()
        return {
            "type": "status",
            "connected": d is not None,
            "wifi": self.wifi_state,
            "battery": d.battery if d else None,
            "posture": d.state.get("posture") if d else None,
            "alert": d.state.get("alert") if d else None,
            "fps": round(self.fps, 1),
            "mode": self.mode_key,
            "mode_name": b.name,
            "pose": [round(x, 3), round(y, 3), round(th, 3)],
            "nav_path": self.last_nav_path,
            "map_version": f"{len(self.fmap.nodes)}:{len(self.fmap.edges)}:{len(self.fmap.rooms)}:"
                           + "|".join(str(r.get('name')) for r in self.fmap.rooms),
            "pending_rooms": self.pending_rooms,
            "recording": self.rec.summary() if self.rec else None,
            "events": list(self.events),
        }


# ------------------------------------------------------------------ web
svc = DroneService()
clients = set()


async def index(request):
    return web.FileResponse(os.path.join(STATIC, "index.html"))


async def video(request):
    resp = web.StreamResponse(headers={
        "Content-Type": "multipart/x-mixed-replace; boundary=frame",
        "Cache-Control": "no-cache, no-store", "Pragma": "no-cache"})
    await resp.prepare(request)
    last = -1
    try:
        while True:
            seq, jpg = svc.out_seq, svc.out_jpeg
            if seq != last and jpg:
                last = seq
                await resp.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
            await asyncio.sleep(0.02)
    except (ConnectionResetError, asyncio.CancelledError):
        pass
    return resp


async def api_map(request):
    return web.json_response(svc.fmap.summary())


async def api_thumb(request):
    try:
        node = int(request.match_info["node"])
    except ValueError:
        raise web.HTTPNotFound()
    path = os.path.join(svc.fmap.path, "thumbs", f"{node}.jpg")
    if not os.path.exists(path):
        raise web.HTTPNotFound()
    return web.FileResponse(path)


async def ws_handler(request):
    ws = web.WebSocketResponse(heartbeat=10)
    await ws.prepare(request)
    clients.add(ws)
    loop = asyncio.get_running_loop()
    try:
        async for msg in ws:
            if msg.type == WSMsgType.TEXT:
                try:
                    data = json.loads(msg.data)
                except ValueError:
                    continue
                await loop.run_in_executor(None, svc.handle, data)
    finally:
        clients.discard(ws)
        if not clients:
            svc.stop_all()  # browser closed -> the drone stops
    return ws


async def broadcaster(app):
    async def run():
        while True:
            if clients:
                msg = json.dumps(svc.status())
                for ws in list(clients):
                    try:
                        await ws.send_str(msg)
                    except Exception:
                        clients.discard(ws)
            await asyncio.sleep(0.3)
    task = asyncio.create_task(run())
    yield
    task.cancel()


def make_app(open_url=None):
    app = web.Application()
    if open_url:
        async def open_browser(_app):
            import webbrowser
            asyncio.get_running_loop().call_later(1.0, webbrowser.open, open_url)
        app.on_startup.append(open_browser)
    app.router.add_get("/", index)
    app.router.add_get("/video", video)
    app.router.add_get("/ws", ws_handler)
    app.router.add_get("/api/map", api_map)
    app.router.add_get("/api/thumb/{node}", api_thumb)
    app.router.add_static("/static/", STATIC)
    app.cleanup_ctx.append(broadcaster)
    return app


def main():
    import ssl
    cert, key = ensure_cert()
    ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    ctx.load_cert_chain(cert, key)
    open_browser = "--no-browser" not in sys.argv

    # Closing the window with the X: stop the drone and go back to the home WiFi
    import ctypes
    HANDLER = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_uint)

    def on_console_close(event):
        if event in (2, 5, 6):  # close window, logoff, shutdown
            svc.stop_recording()
            svc.auto_connect = False
            svc.disconnect("Server stopped")
            if svc.wifi_auto and svc.home_ssid:
                wifi.reconnect(svc.home_ssid, timeout=0)
        return False

    main._handler = HANDLER(on_console_close)  # keep a reference so it is not garbage collected
    ctypes.windll.kernel32.SetConsoleCtrlHandler(main._handler, True)
    try:
        for port in (443, 8443):
            try:
                url = "https://localhost" + ("" if port == 443 else f":{port}")
                print(f"Interface at {url}  (close this window or press Ctrl+C to stop)", flush=True)
                web.run_app(make_app(url if open_browser else None), host="127.0.0.1", port=port,
                            ssl_context=ctx, print=None)
                break
            except OSError as e:
                print(f"Port {port} is not available ({e}); trying the next one...", flush=True)
    finally:
        svc.stop_recording()
        svc.auto_connect = False
        svc.disconnect("Server stopped")
        svc.restore_wifi()


if __name__ == "__main__":
    main()
