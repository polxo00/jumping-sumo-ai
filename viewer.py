"""
Desktop viewer (OpenCV window) + manual driving + AI modes for the Jumping Sumo.
The web interface (server.py) is the main UI; this is a lightweight alternative.

  python viewer.py

With the video window focused:
  Manual:  W/S forward/back   A/D turn   SPACE stop (and back to manual)
           J long jump   H high jump   1/2/3 posture   R spin   P photo on drone   G save image to PC
  AI:      F follow person   O avoid obstacles   M manual
  Q or ESC quit

Any manual driving key stops the AI.
"""
import os
import threading
import time

import cv2
import numpy as np

import brains
from sumo import JumpingSumo

SAVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "captures")
WIN = "Jumping Sumo"


def main():
    d = JumpingSumo(verbose=True)
    latest = {"jpeg": None, "num": -1}
    lock = threading.Lock()

    def on_frame(jpeg, num):
        with lock:
            latest["jpeg"], latest["num"] = jpeg, num

    manual = brains.Brain()
    modes = {"m": manual}
    state = {"brain": manual}

    def set_mode(b):
        if state["brain"] is not b:
            state["brain"].stop(d)
            state["brain"] = b
            print(f"Mode: {b.name}", flush=True)

    def get_mode(key):
        if key not in modes:
            try:
                if key == "f":
                    modes[key] = brains.FollowPerson()
                elif key == "o":
                    modes[key] = brains.AvoidObstacles()
                print(f"Loaded mode {modes[key].name}", flush=True)
            except Exception as e:
                print(f"Cannot start this mode: {e}", flush=True)
                return None
        return modes[key]

    d.connect()
    d.video(True, on_frame=on_frame)
    print(__doc__)

    shown = -1
    last_key = time.time()
    fps_t, fps_n, fps = time.time(), 0, 0.0
    frame = np.zeros((480, 640, 3), np.uint8)
    cv2.putText(frame, "Waiting for video...", (170, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    raw = frame
    try:
        while True:
            with lock:
                jpeg, num = latest["jpeg"], latest["num"]
            if jpeg is not None and num != shown:
                img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    raw = img.copy()
                    try:
                        frame = state["brain"].step(img, d)
                    except Exception as e:
                        print(f"Error in mode {state['brain'].name}: {e}", flush=True)
                        set_mode(manual)
                        frame = img
                    shown = num
                    fps_n += 1
            if time.time() - fps_t >= 1:
                fps, fps_n, fps_t = fps_n / (time.time() - fps_t), 0, time.time()

            view = frame.copy()
            cv2.putText(view, f"Battery {d.battery if d.battery is not None else '?'}%  {fps:.0f} fps  "
                              f"Mode: {state['brain'].name}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
            cv2.imshow(WIN, view)

            k = cv2.waitKey(15) & 0xFF
            if k != 255:
                c = chr(k).lower()
                if c in "wsad":
                    set_mode(manual)
                    last_key = time.time()
                    d.move(*{"w": (60, 0), "s": (-60, 0),
                             "a": (0, -50 * brains.TURN_SIGN), "d": (0, 50 * brains.TURN_SIGN)}[c])
                elif c == " ":
                    set_mode(manual)
                    d.stop()
                elif c in "fo":
                    b = get_mode(c)
                    if b:
                        set_mode(b)
                elif c == "m":
                    set_mode(manual)
                elif c == "j": d.jump("long")
                elif c == "h": d.jump("high")
                elif c == "1": d.posture("standing")
                elif c == "2": d.posture("jumper")
                elif c == "3": d.posture("kicker")
                elif c == "r": d.animation("spin")
                elif c == "p": d.take_picture()
                elif c == "g":
                    os.makedirs(SAVE_DIR, exist_ok=True)
                    path = os.path.join(SAVE_DIR, time.strftime("sumo_%Y%m%d_%H%M%S.jpg"))
                    cv2.imwrite(path, raw)
                    print("Saved", path, flush=True)
                elif c == "q" or k == 27:
                    break
            if state["brain"] is manual and time.time() - last_key > 0.3:
                d.stop()  # in manual mode, releasing the key stops the drone
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        state["brain"].stop(d)
        d.video(False)
        d.disconnect()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
