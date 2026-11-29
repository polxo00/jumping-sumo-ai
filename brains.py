"""
AI modes for the Jumping Sumo. Each mode receives every camera frame (OpenCV BGR array),
decides the motion with drone.move(speed, turn) and returns the frame with overlays.

  FollowPerson    - follows the person in front; jumps at them if they show the middle finger
  AvoidObstacles  - drives on its own, speeds up when the way is clear and slows down near objects

Everything runs locally (YOLO + MediaPipe), no internet needed.
"""
import collections
import math
import os
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
# Keep YOLO's settings and weights inside this folder instead of AppData
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(HERE, ".ultralytics"))
YOLO_WEIGHTS = os.path.join(HERE, "models", "yolov8n.pt")
HAND_MODEL = os.path.join(HERE, "models", "hand_landmarker.task")
HAND_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                  "hand_landmarker/float16/1/hand_landmarker.task")

import cv2
import numpy as np

# If the drone turns the opposite way, set this to -1.
TURN_SIGN = 1

_yolo = None
_yolo_lock = threading.Lock()


def yolo():
    """Loads the YOLO model once (downloaded on first use, ~6 MB)."""
    global _yolo
    with _yolo_lock:
        if _yolo is None:
            from ultralytics import YOLO
            os.makedirs(os.path.dirname(YOLO_WEIGHTS), exist_ok=True)
            _yolo = YOLO(YOLO_WEIGHTS)
        return _yolo


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def label(img, text, y=50, color=(0, 255, 255)):
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


class Ramp:
    """Smooths speed changes: gentle acceleration, quicker braking."""

    def __init__(self, accel=90.0, brake=250.0):
        self.accel, self.brake = accel, brake  # speed units per second
        self.value, self.t = 0.0, time.time()

    def update(self, target):
        now = time.time()
        dt, self.t = min(0.3, now - self.t), now
        rate = self.accel if abs(target) > abs(self.value) and target * self.value >= 0 else self.brake
        step = rate * dt
        self.value += clamp(target - self.value, -step, step)
        return self.value

    def reset(self):
        self.value, self.t = 0.0, time.time()


class Brain:
    name = "manual"

    def __init__(self):
        self.log = print  # the server replaces this to show events in the web UI

    def step(self, frame, drone):
        return frame

    def stop(self, drone):
        drone.stop()


# ======================================================================================
class ObstacleSensor:
    """
    Estimates how close obstacles are in three corridors (left / center / right) of the lower
    half of the image: 0 = clear, 1 = about to touch.

    Signals:
      - YOLO objects: the camera sits a few cm above the floor, so the lower the bottom edge of
        an object is in the image, the closer it is.
      - Edge density compared with a learned baseline of the floor's own texture (so a busy rug
        is not an obstacle, but a chair leg or a box on it is).
      - A big uniform patch filling the corridor (a wall or a door right in front).
    """

    HORIZON = 0.50  # fraction of the image height where the floor meets the walls far away

    def __init__(self):
        self.baseline = None  # learned edge density of the free floor

    def assess(self, frame, draw=True):
        h, w = frame.shape[:2]
        y0 = int(h * 0.55)
        zones = {"left": (0, int(w * 0.33)), "center": (int(w * 0.33), int(w * 0.67)), "right": (int(w * 0.67), w)}

        # --- YOLO objects
        res = yolo()(frame, imgsz=320, conf=0.35, verbose=False)[0]
        boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.empty((0, 4))
        obj = {k: 0.0 for k in zones}
        for b in boxes:
            near_bottom = clamp((b[3] / h - self.HORIZON) / 0.45, 0, 1)
            near_size = clamp(((b[3] - b[1]) / h - 0.3) / 0.5, 0, 1)
            prox = max(near_bottom, near_size)
            for k, (x1, x2) in zones.items():
                overlap = max(0.0, min(b[2], x2) - max(b[0], x1)) / (x2 - x1)
                obj[k] = max(obj[k], prox * min(1.0, overlap * 1.5))
            if draw:
                c = (0, 0, 255) if prox > 0.6 else (0, 165, 255) if prox > 0.3 else (200, 200, 200)
                cv2.rectangle(frame, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), c, 2)

        # --- edge texture vs. learned floor texture
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 60, 150)
        dens = {k: float(np.count_nonzero(edges[y0:, x1:x2])) / ((h - y0) * (x2 - x1)) for k, (x1, x2) in zones.items()}
        if self.baseline is None:
            self.baseline = max(0.02, float(np.mean(list(dens.values()))))
        edge = {k: clamp((v / self.baseline - 1.5) / 1.5, 0, 1) for k, v in dens.items()}
        if obj["center"] < 0.2 and edge["center"] < 0.3:  # looks free: keep learning the floor
            self.baseline = max(0.02, 0.97 * self.baseline + 0.03 * dens["center"])

        # --- big uniform patch (wall / door very close)
        wall = {}
        for k, (x1, x2) in zones.items():
            patch = gray[int(h * 0.3):, x1:x2]
            wall[k] = 0.65 if float(patch.std()) < 10 and dens[k] < 0.3 * self.baseline else 0.0

        close = {k: max(obj[k], 0.8 * edge[k], wall[k]) for k in zones}
        if draw:
            for k, (x1, x2) in zones.items():
                c = close[k]
                color = (0, int(255 * (1 - c)), int(255 * c))
                cv2.rectangle(frame, (x1 + 2, h - 14), (x2 - 2, h - 4), color, -1)
        return close, boxes


# ======================================================================================
class AvoidObstacles(Brain):
    name = "avoid obstacles"

    def __init__(self, max_speed=55, min_speed=12):
        super().__init__()
        self.sensor = ObstacleSensor()
        self.ramp = Ramp()
        self.max_speed, self.min_speed = max_speed, min_speed
        self.prev_small = None
        self.still_since = None
        self.escape_until = 0.0
        self.escape_turn = 50

    def stop(self, drone):
        self.ramp.reset()
        drone.stop()

    def step(self, frame, drone):
        now = time.time()

        # 1) escape manoeuvre in progress (back up, then turn)
        if now < self.escape_until:
            backing = now < self.escape_until - 0.6
            drone.move(-35 if backing else 0, TURN_SIGN * self.escape_turn)
            self.ramp.reset()
            label(frame, "STUCK -> backing up and turning", color=(0, 0, 255))
            return frame

        close, _ = self.sensor.assess(frame)
        c, l, r = close["center"], close["left"], close["right"]

        # 2) stuck: driving forward but the image does not change
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (80, 60))
        if self.prev_small is not None and self.ramp.value > 15:
            if float(np.mean(cv2.absdiff(small, self.prev_small))) < 2.0:
                self.still_since = self.still_since or now
                if now - self.still_since > 1.5:
                    self.escape_turn = 50 if l > r else -50
                    self.escape_until = now + 1.4
                    self.still_since = None
            else:
                self.still_since = None
        self.prev_small = small

        # 3) speed proportional to free space ahead, steering away from the closer side
        if c > 0.8:
            target, turn = 0, (45 if l > r else -45)
            state, color = "BLOCKED -> turning", (0, 0, 255)
        else:
            free = 1 - c / 0.8
            target = self.min_speed + (self.max_speed - self.min_speed) * free ** 1.3
            turn = clamp((l - r) * 60, -40, 40)
            state = "clear" if c < 0.25 else "slowing down"
            color = (0, 255, 0) if c < 0.25 else (0, 200, 255)
        speed = self.ramp.update(target)
        drone.move(speed, TURN_SIGN * turn)
        label(frame, f"{state}  ahead {c:.2f}  speed {speed:.0f}  turn {turn:+.0f}", color=color)
        return frame


# ======================================================================================
class MiddleFingerDetector:
    """Hand landmarks with MediaPipe; true when only the middle finger is extended."""

    def __init__(self):
        if not os.path.exists(HAND_MODEL):
            import urllib.request
            os.makedirs(os.path.dirname(HAND_MODEL), exist_ok=True)
            urllib.request.urlretrieve(HAND_MODEL_URL, HAND_MODEL)
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self._mp = mp
        self.landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=HAND_MODEL), num_hands=2,
            min_hand_detection_confidence=0.4, min_hand_presence_confidence=0.4))

    @staticmethod
    def is_middle_finger(lm):
        """lm: 21 landmarks with .x/.y. Middle finger straight, index/ring/pinky curled."""
        def d(a, b):
            return math.hypot(lm[a].x - lm[b].x, lm[a].y - lm[b].y)

        def extended(tip, pip):
            return d(0, tip) > d(0, pip) * 1.15

        def curled(tip, pip):
            return d(0, tip) < d(0, pip) * 1.05

        return extended(12, 10) and curled(8, 6) and curled(16, 14) and curled(20, 18)

    def detect(self, bgr):
        """Returns (gesture_found, hands) where hands is a list of landmark lists (crop coords 0..1)."""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        hands = self.landmarker.detect(img).hand_landmarks or []
        return any(self.is_middle_finger(h) for h in hands), hands


class FollowPerson(Brain):
    name = "follow person"

    def __init__(self, target_height=0.55, max_speed=55, max_turn=60, attack=True):
        super().__init__()
        self.target_height = target_height  # person height in the image to keep (fraction)
        self.max_speed, self.max_turn = max_speed, max_turn
        self.ramp = Ramp(accel=120)
        self.last_seen = 0.0
        self.last_cx = None
        self.attack = attack
        self._gesture = None
        self.gesture_hits = collections.deque(maxlen=6)
        self.last_attack = 0.0

    def stop(self, drone):
        self.ramp.reset()
        drone.stop()

    def _gesture_detector(self):
        if self._gesture is None:
            try:
                self._gesture = MiddleFingerDetector()
            except Exception as e:
                self.log(f"Hand detection unavailable: {e}")
                self.attack = False
        return self._gesture

    def _check_gesture(self, frame, box):
        """Looks for the gesture inside the person's box (upscaled so small hands are visible)."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = box
        pad = 0.15 * (x2 - x1)
        x1, x2 = int(max(0, x1 - pad)), int(min(w, x2 + pad))
        y1, y2 = int(max(0, y1)), int(min(h, y1 + (y2 - y1) * 0.8))
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return False
        scale = max(1.0, 320 / max(1, crop.shape[0]))
        if scale > 1:
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        det = self._gesture_detector()
        if det is None:
            return False
        found, hands = det.detect(crop)
        for hand in hands:  # draw the hand skeleton on the frame
            pts = [(int(x1 + p.x * (x2 - x1)), int(y1 + p.y * (y2 - y1))) for p in hand]
            for p in pts:
                cv2.circle(frame, p, 2, (255, 0, 255) if found else (255, 255, 0), -1)
        return found

    def step(self, frame, drone):
        h, w = frame.shape[:2]
        res = yolo()(frame, classes=[0], imgsz=320, conf=0.4, verbose=False)[0]
        boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.empty((0, 4))
        now = time.time()

        if len(boxes):
            # keep tracking the person closest to the previous one; otherwise the biggest
            if self.last_cx is not None:
                idx = int(np.argmin([abs((b[0] + b[2]) / 2 - self.last_cx) for b in boxes]))
            else:
                idx = int(np.argmax([(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]))
            box = boxes[idx]
            cx = (box[0] + box[2]) / 2
            self.last_cx, self.last_seen = cx, now

            off = (cx / w - 0.5) * 2                  # -1 left ... +1 right
            turn = 0 if abs(off) < 0.08 else off * self.max_turn
            err = self.target_height - (box[3] - box[1]) / h  # positive = far away
            target = 0 if abs(err) < 0.04 else err * 160
            if abs(off) > 0.5:
                target *= 0.3                          # face the person first, then approach
            speed = self.ramp.update(clamp(target, -40, self.max_speed))

            # middle finger -> jump at them
            facing = abs(off) < 0.3 and (box[3] - box[1]) / h > 0.35
            hit = self.attack and facing and self._check_gesture(frame, box)
            self.gesture_hits.append(bool(hit))
            if sum(self.gesture_hits) >= 3 and now - self.last_attack > 4:
                self.last_attack = now
                self.gesture_hits.clear()
                self.ramp.reset()
                drone.stop()
                drone.jump("long")
                self.log("Middle finger detected - attack jump!")
            elif now - self.last_attack < 1.2:
                drone.stop()                           # let the jump finish
            else:
                drone.move(speed, TURN_SIGN * clamp(turn, -self.max_turn, self.max_turn))

            for i, b in enumerate(boxes):
                c = (0, 255, 0) if i == idx else (120, 120, 120)
                cv2.rectangle(frame, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), c, 2)
            if now - self.last_attack < 1.5:
                label(frame, "ATTACK!", y=90, color=(0, 0, 255))
            label(frame, f"FOLLOWING  speed {speed:+.0f}  turn {turn:+.0f}"
                         + ("  [hand check]" if facing and self.attack else ""))
        else:
            self.ramp.update(0)
            if now - self.last_seen < 2:
                drone.stop()
                label(frame, "Person lost...", color=(0, 165, 255))
            else:
                self.last_cx = None
                drone.move(0, TURN_SIGN * 25)          # search by turning slowly
                label(frame, "Searching for a person (turning)", color=(0, 165, 255))
        return frame
