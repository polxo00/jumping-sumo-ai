"""
Minimal controller for Parrot ground drones (Jumping Sumo / Jumping Race / Jumping Night)
without the Parrot app. Speaks the ARSDK3 protocol (ARNetworkAL) directly over WiFi.

Usage:
  1. Turn the drone on and connect the PC to its WiFi network (JumpingSumo-xxxx, Race_xxxx...).
  2. python sumo.py            -> keyboard control in the terminal
     or from your own code:
        from sumo import JumpingSumo
        d = JumpingSumo(); d.connect()
        d.move(speed=50, turn=0); ...; d.stop(); d.disconnect()
"""

import json
import socket
import struct
import threading
import time
from datetime import datetime, timezone

DRONE_IP = "192.168.2.1"
DISCOVERY_PORT = 44444
D2C_PORT = 43210  # UDP port where the PC receives data from the drone

# ARNetworkAL frame types
FRAME_ACK = 1
FRAME_DATA = 2
FRAME_LOW_LATENCY = 3
FRAME_DATA_WITH_ACK = 4

# Buffers (channels)
BUF_PING = 0
BUF_PONG = 1
BUF_C2D_NONACK = 10      # continuous piloting (PCMD)
BUF_C2D_ACK = 11         # commands that must arrive
BUF_C2D_EMERGENCY = 12
BUF_C2D_VIDEO_ACK = 13
BUF_D2C_VIDEO = 125
BUF_D2C_ACK = 126
BUF_D2C_NONACK = 127

HEADER = struct.Struct("<BBBI")           # type, id, seq, size (header included)
ARSTREAM_HEADER = struct.Struct("<HBBB")  # frameNumber, flags, fragmentNumber, fragmentsPerFrame

# Projects (arsdk-xml)
PRJ_COMMON = 0
PRJ_SUMO = 3

POSTURES = {"standing": 0, "jumper": 1, "kicker": 2}
JUMPS = {"long": 0, "high": 1}
ANIMATIONS = {"stop": 0, "spin": 1, "tap": 2, "slowshake": 3, "metronome": 4,
              "ondulation": 5, "spinjump": 6, "spintoposture": 7, "spiral": 8, "slalom": 9}


def _cmd(project, cls, cmd, fmt="", *args):
    return struct.pack("<BBH", project, cls, cmd) + (struct.pack("<" + fmt, *args) if fmt else b"")


def _cmd_str(project, cls, cmd, text):
    return struct.pack("<BBH", project, cls, cmd) + text.encode() + b"\x00"


class JumpingSumo:
    def __init__(self, ip=DRONE_IP, d2c_port=D2C_PORT, verbose=True):
        self.ip = ip
        self.d2c_port = d2c_port
        self.c2d_port = None
        self.verbose = verbose
        self.battery = None
        self.state = {}
        self._seq = {}
        self._acks = {}
        self._lock = threading.Lock()
        self._speed = 0
        self._turn = 0
        self._running = False
        self._sock = None
        # video
        self.on_frame = None          # callback(jpeg_bytes, frame_number)
        self.last_frame = None        # last complete JPEG received
        self.frame_count = 0
        self.last_rx = 0.0            # time of the last packet received from the drone
        self.last_jump = 0.0          # time of the last jump (odometry is unreliable around it)
        self._vid_num = None
        self._vid_frags = {}
        self._vid_total = 0

    # ---------- connection ----------
    def connect(self, timeout=5):
        with socket.create_connection((self.ip, DISCOVERY_PORT), timeout=timeout) as s:
            s.sendall(json.dumps({
                "controller_type": "computer",
                "controller_name": "jumping-sumo-ai",
                "d2c_port": self.d2c_port,
            }).encode() + b"\x00")
            reply = s.recv(4096).rstrip(b"\x00").decode()
        info = json.loads(reply)
        if info.get("status", 0) != 0:
            raise RuntimeError(f"The drone refused the connection: {info}")
        self.c2d_port = info["c2d_port"]
        self._log(f"Connected. Handshake reply: {info}")

        # One socket to send and receive: the Windows firewall then treats the drone's
        # packets as replies to our own traffic.
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind(("0.0.0.0", self.d2c_port))
        self._sock.settimeout(0.5)

        self._running = True
        threading.Thread(target=self._recv_loop, daemon=True).start()
        threading.Thread(target=self._pcmd_loop, daemon=True).start()

        now = datetime.now(timezone.utc)
        self.send_ack(_cmd_str(PRJ_COMMON, 4, 1, now.strftime("%Y-%m-%d")))      # CurrentDate
        self.send_ack(_cmd_str(PRJ_COMMON, 4, 2, now.strftime("T%H%M%S+0000")))  # CurrentTime
        self.send_ack(_cmd(PRJ_COMMON, 2, 0))  # AllSettings
        self.send_ack(_cmd(PRJ_COMMON, 4, 0))  # AllStates
        return self

    def disconnect(self):
        self.stop()
        time.sleep(0.1)
        self._running = False
        if self._sock:
            self._sock.close()

    # ---------- high level commands ----------
    def move(self, speed=0, turn=0):
        """speed and turn in -100..100. Sent continuously until changed or stop()."""
        self._speed = max(-100, min(100, int(speed)))
        self._turn = max(-100, min(100, int(turn)))

    def stop(self):
        self.move(0, 0)

    def posture(self, name="standing"):
        self.send_ack(_cmd(PRJ_SUMO, 0, 1, "I", POSTURES[name]))

    def turn_by(self, radians):
        self.send_ack(_cmd(PRJ_SUMO, 0, 2, "f", radians))  # addCapOffset

    def jump(self, kind="long"):
        self.last_jump = time.time()
        self.send_ack(_cmd(PRJ_SUMO, 2, 3, "I", JUMPS[kind]))

    def animation(self, name="spin"):
        self.send_ack(_cmd(PRJ_SUMO, 2, 4, "I", ANIMATIONS[name]))

    def video(self, enable=True, on_frame=None):
        """Enables the video stream. Each JPEG goes to on_frame(jpeg, num) and to last_frame."""
        if on_frame is not None:
            self.on_frame = on_frame
        self.send_ack(_cmd(PRJ_SUMO, 18, 0, "B", 1 if enable else 0))  # MediaStreaming.VideoEnable

    def take_picture(self):
        """Takes a photo and stores it in the drone's memory."""
        self.send_ack(_cmd(PRJ_SUMO, 6, 1, "B", 0))  # MediaRecord.PictureV2

    def volume(self, percent):
        self.send_ack(_cmd(PRJ_SUMO, 12, 0, "B", max(0, min(100, percent))))  # AudioSettings.MasterVolume

    # ---------- low level ----------
    def _next_seq(self, buf):
        with self._lock:
            self._seq[buf] = (self._seq.get(buf, -1) + 1) & 0xFF
            return self._seq[buf]

    def _send_frame(self, ftype, buf, payload, seq=None):
        if seq is None:
            seq = self._next_seq(buf)
        frame = HEADER.pack(ftype, buf, seq, HEADER.size + len(payload)) + payload
        self._sock.sendto(frame, (self.ip, self.c2d_port))
        return seq

    def send(self, payload):
        self._send_frame(FRAME_DATA, BUF_C2D_NONACK, payload)

    def send_ack(self, payload, retries=5, wait=0.15):
        seq = self._next_seq(BUF_C2D_ACK)
        ev = threading.Event()
        self._acks[seq] = ev
        for _ in range(retries):
            self._send_frame(FRAME_DATA_WITH_ACK, BUF_C2D_ACK, payload, seq)
            if ev.wait(wait):
                break
        else:
            self._log(f"Warning: command not acknowledged (seq {seq})")
        self._acks.pop(seq, None)

    def _pcmd_loop(self):
        while self._running:
            flag = 1 if (self._speed or self._turn) else 0
            try:
                self.send(_cmd(PRJ_SUMO, 0, 0, "Bbb", flag, self._speed, self._turn))
            except OSError:
                break
            time.sleep(0.025)

    def _recv_loop(self):
        while self._running:
            try:
                data, _ = self._sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                break
            self.last_rx = time.time()
            off = 0
            while off + HEADER.size <= len(data):
                ftype, buf, seq, size = HEADER.unpack_from(data, off)
                if size < HEADER.size:
                    break
                payload = data[off + HEADER.size: off + size]
                off += size
                self._handle(ftype, buf, seq, payload)

    def _handle(self, ftype, buf, seq, payload):
        if buf == BUF_PING:
            self._send_frame(FRAME_DATA, BUF_PONG, payload)
            return
        if ftype == FRAME_ACK:
            # the drone acknowledges one of our commands: buffer 128+11, payload = seq
            if payload:
                ev = self._acks.get(payload[0])
                if ev:
                    ev.set()
            return
        if buf == BUF_D2C_VIDEO:
            self._handle_video(payload)
            return
        if ftype == FRAME_DATA_WITH_ACK:
            self._send_frame(FRAME_ACK, (buf + 128) & 0xFF, bytes([seq]))
        if buf in (BUF_D2C_ACK, BUF_D2C_NONACK) and len(payload) >= 4:
            self._decode(payload)

    def _handle_video(self, p):
        if len(p) < ARSTREAM_HEADER.size:
            return
        num, _flags, frag, total = ARSTREAM_HEADER.unpack_from(p)
        if num != self._vid_num:
            self._vid_num, self._vid_frags, self._vid_total = num, {}, total
        self._vid_frags[frag] = p[ARSTREAM_HEADER.size:]
        # ARStream ack: bitfield of received fragments (0-63 low, 64-127 high)
        low = high = 0
        for f in self._vid_frags:
            if f < 64:
                low |= 1 << f
            else:
                high |= 1 << (f - 64)
        self._send_frame(FRAME_DATA, BUF_C2D_VIDEO_ACK, struct.pack("<HQQ", num, high, low))
        if len(self._vid_frags) == self._vid_total:
            jpeg = b"".join(self._vid_frags[i] for i in range(self._vid_total))
            self._vid_frags = {}
            self.last_frame = jpeg
            self.frame_count += 1
            if self.on_frame:
                try:
                    self.on_frame(jpeg, num)
                except Exception as e:  # a callback error must not stop reception
                    self._log(f"Error in on_frame: {e}")

    def _decode(self, p):
        prj, cls, cmd = struct.unpack_from("<BBH", p)
        args = p[4:]
        key = (prj, cls, cmd)
        if key == (0, 5, 1) and args:
            self.battery = args[0]
            self._log(f"Battery: {self.battery}%")
        elif key == (3, 4, 0) and len(args) >= 4:
            v = struct.unpack_from("<I", args)[0]
            names = {0: "standing", 1: "jumper", 2: "kicker", 3: "stuck", 4: "unknown"}
            self.state["posture"] = names.get(v, v)
            self._log(f"Posture: {self.state['posture']}")
        elif key == (3, 4, 1) and len(args) >= 4:
            v = struct.unpack_from("<I", args)[0]
            self.state["alert"] = {0: "none", 1: "critical_battery", 2: "low_battery"}.get(v, v)
            self._log(f"Alert: {self.state['alert']}")
        else:
            self.state[key] = args

    def _log(self, msg):
        if self.verbose:
            print(msg, flush=True)


# ---------- keyboard control in the terminal (Windows) ----------
def keyboard_control():
    import msvcrt

    print(__doc__)
    d = JumpingSumo().connect()
    print("""
Keys:  W/S forward/back   A/D turn   SPACE stop
       J long jump   H high jump   1/2/3 posture (standing/jumper/kicker)
       R spin   B battery   Q quit
""")
    last = time.time()
    try:
        while True:
            if msvcrt.kbhit():
                k = msvcrt.getwch().lower()
                last = time.time()
                if k == "w": d.move(60, 0)
                elif k == "s": d.move(-60, 0)
                elif k == "a": d.move(0, -50)
                elif k == "d": d.move(0, 50)
                elif k == " ": d.stop()
                elif k == "j": d.jump("long")
                elif k == "h": d.jump("high")
                elif k == "1": d.posture("standing")
                elif k == "2": d.posture("jumper")
                elif k == "3": d.posture("kicker")
                elif k == "r": d.animation("spin")
                elif k == "b": print(f"Battery: {d.battery}%")
                elif k == "q": break
            elif time.time() - last > 0.3:
                d.stop()  # release the key -> stop
            time.sleep(0.01)
    finally:
        d.disconnect()
        print("Disconnected.")


if __name__ == "__main__":
    keyboard_control()
