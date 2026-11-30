"""
Records real driving data for later learning (system identification, imitation, sim-to-real).

  datasets/<YYYYmmdd_HHMMSS>/
    frames/000123.jpg   every camera frame exactly as the drone sent it (original JPEG)
    frames.csv          t, frame_number, file
    commands.csv        t, speed_cmd, turn_cmd, odom_x, odom_y, odom_th, mode, battery, posture
    events.jsonl        {"t": ..., "type": "log"|"jump"|"mode"|..., ...}
    meta.json           calibration and settings at the start of the recording

Files are written by a background thread so the drone link is never blocked.
"""
import csv
import json
import os
import queue
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DATASETS = os.environ.get("SUMO_DATASETS_DIR") or os.path.join(HERE, "datasets")


class Recorder:
    def __init__(self, meta=None):
        self.dir = os.path.join(DATASETS, time.strftime("%Y%m%d_%H%M%S"))
        os.makedirs(os.path.join(self.dir, "frames"), exist_ok=True)
        with open(os.path.join(self.dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump({"started": time.time(), **(meta or {})}, f, indent=2)
        self._q = queue.Queue(maxsize=600)
        self.started = time.time()
        self.frames = 0
        self.bytes = 0
        self.dropped = 0
        self._running = True
        self._files = {
            "frames": open(os.path.join(self.dir, "frames.csv"), "w", newline="", encoding="utf-8"),
            "commands": open(os.path.join(self.dir, "commands.csv"), "w", newline="", encoding="utf-8"),
            "events": open(os.path.join(self.dir, "events.jsonl"), "w", encoding="utf-8"),
        }
        self._csv = {k: csv.writer(self._files[k]) for k in ("frames", "commands")}
        self._csv["frames"].writerow(["t", "frame_number", "file"])
        self._csv["commands"].writerow(["t", "speed_cmd", "turn_cmd", "odom_x", "odom_y", "odom_th",
                                        "mode", "battery", "posture"])
        self._thread = threading.Thread(target=self._writer, daemon=True)
        self._thread.start()

    # ---- called from the server (cheap: they only queue)
    def frame(self, jpeg, num):
        self._put(("frame", time.time(), num, jpeg))

    def command(self, speed, turn, pose, mode, battery, posture):
        self._put(("command", time.time(), speed, turn, pose, mode, battery, posture))

    def event(self, event_type, **data):
        self._put(("event", time.time(), event_type, data))

    def _put(self, item):
        if not self._running:
            return
        try:
            self._q.put_nowait(item)
        except queue.Full:
            self.dropped += 1  # disk too slow: drop rather than block the drone link

    # ---- writer thread
    def _writer(self):
        while self._running or not self._q.empty():
            try:
                item = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            kind, t = item[0], item[1]
            if kind == "frame":
                num, jpeg = item[2], item[3]
                name = f"{self.frames:06d}.jpg"
                with open(os.path.join(self.dir, "frames", name), "wb") as f:
                    f.write(jpeg)
                self.frames += 1
                self.bytes += len(jpeg)
                self._csv["frames"].writerow([f"{t:.3f}", num, f"frames/{name}"])
            elif kind == "command":
                _, _, speed, turn, pose, mode, battery, posture = item
                self._csv["commands"].writerow([f"{t:.3f}", speed, turn, f"{pose[0]:.4f}", f"{pose[1]:.4f}",
                                                f"{pose[2]:.4f}", mode, battery, posture])
            else:
                self._files["events"].write(json.dumps({"t": round(t, 3), "type": item[2], **item[3]}) + "\n")

    def stop(self):
        self._running = False
        self._thread.join(timeout=5)
        for f in self._files.values():
            f.close()
        return self.summary()

    def summary(self):
        return {"dir": os.path.relpath(self.dir, HERE), "seconds": round(time.time() - self.started),
                "frames": self.frames, "mb": round(self.bytes / 1e6, 1), "dropped": self.dropped}
