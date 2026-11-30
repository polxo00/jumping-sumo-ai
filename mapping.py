"""
Flat map for the Jumping Sumo: visual "teach & repeat" with dead reckoning.

How it works
  - Odometry: the drone has no wheel encoders, so its position is estimated by integrating the
    speed/turn commands over time (calibration in maps/calibration.json).
  - Scanning: while the drone drives around (you drive it, or it explores on its own avoiding
    obstacles), every ~30 cm it stores a node: estimated pose + ORB image features + thumbnail.
    Consecutive nodes are linked, so the map is a graph of places the drone has really driven.
  - Relocalisation: when the camera sees something that matches a stored node, the pose estimate
    snaps back to that node (removes drift) and the two places are linked (loop closure).
  - Scanning again extends the map: a new scan first tries to recognise where it starts. If it
    starts somewhere unknown (e.g. behind a door that was closed), it records in its own frame and
    is merged into the map the first time it passes a known place.
  - Rooms: after a scan, nodes are grouped by area and you are asked to name each new group.
  - Go to a room: shortest path over the graph, followed with odometry and corrected with the
    camera when available (it also works without camera, with less accuracy).
"""
import heapq
import json
import math
import os
import shutil
import threading
import time

import cv2
import numpy as np

from brains import Brain, ObstacleSensor, Ramp, TURN_SIGN, clamp, label, object_labels, yolo

HERE = os.path.dirname(os.path.abspath(__file__))
MAP_DIR = os.environ.get("SUMO_MAP_DIR") or os.path.join(HERE, "maps", "home")
CAL_FILE = os.path.join(HERE, "maps", "calibration.json")

DEFAULT_CAL = {
    "m_per_s_per_unit": 0.018,   # metres per second for each speed unit (100 -> ~1.8 m/s)
    "rad_per_s_per_unit": 0.05,  # radians per second for each turn unit
    "camera_hfov_deg": 65.0,     # horizontal field of view of the camera
}

# Objects (YOLO / COCO names) that hint at what a room is, with a weight
ROOM_HINTS = [
    ("Kitchen", {"refrigerator": 3, "oven": 3, "microwave": 3, "toaster": 2, "sink": 1}),
    ("Bathroom", {"toilet": 4, "sink": 1, "toothbrush": 2, "hair drier": 2}),
    ("Bedroom", {"bed": 4}),
    ("Living room", {"couch": 3, "tv": 2, "remote": 1}),
    ("Dining room", {"dining table": 2}),
    ("Office", {"laptop": 2, "keyboard": 2, "mouse": 1}),
]
IGNORED_LABELS = {"person"}

KEYFRAME_DIST = 0.30   # m between nodes
KEYFRAME_TURN = 0.45   # rad between nodes when turning in place
KEYFRAME_MAX_DT = 2.0  # s: add a node at least this often while moving
CAL_TURN = 15         # turn command used to calibrate and to turn in place while navigating
# Stop-and-go: the camera blurs while moving, so the drone moves in short pulses and only looks
# when stopped and the image has settled.
PULSE_TURN_T = 0.4    # s of turning per step
HOP_T = 0.7           # s of driving forward per step while exploring
SCAN_SPEED = 18       # speed command while exploring / scanning
SETTLE_TIME = 0.7     # s to wait after stopping before using the image
MATCH_MIN = 25        # geometrically consistent ORB matches to accept "same place"
MATCH_STRONG = 50


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def load_calibration():
    cal = dict(DEFAULT_CAL)
    try:
        with open(CAL_FILE, encoding="utf-8") as f:
            cal.update(json.load(f))
    except (OSError, ValueError):
        pass
    return cal


def save_calibration(cal):
    os.makedirs(os.path.dirname(CAL_FILE), exist_ok=True)
    with open(CAL_FILE, "w", encoding="utf-8") as f:
        json.dump(cal, f, indent=2)


# ======================================================================================
class Odometry:
    """Dead reckoning from the commands sent to the drone. x/y in metres, th in radians
    (positive = turned right). Call update() often (the server does it at 20 Hz)."""

    def __init__(self, cal):
        self.cal = cal
        self.x = self.y = self.th = 0.0
        self._t = None
        self.lock = threading.Lock()

    def update(self, drone):
        now = time.time()
        with self.lock:
            dt = 0.0 if self._t is None else min(0.2, now - self._t)
            self._t = now
            if drone is None or now - getattr(drone, "last_jump", 0) < 1.5:
                return  # unknown displacement while jumping
            v = drone._speed * self.cal["m_per_s_per_unit"]
            w = drone._turn * TURN_SIGN * self.cal["rad_per_s_per_unit"]
            self.th = wrap(self.th + w * dt)
            self.x += v * math.cos(self.th) * dt
            self.y += v * math.sin(self.th) * dt

    def set(self, x, y, th):
        with self.lock:
            self.x, self.y, self.th = x, y, wrap(th)

    def pose(self):
        with self.lock:
            return self.x, self.y, self.th


# ======================================================================================
class Features:
    def __init__(self):
        self.orb = cv2.ORB_create(nfeatures=600, fastThreshold=12)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)

    def compute(self, frame):
        """Returns (descriptors, keypoint xy array) or (None, None) if the image has too little texture."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        kps, des = self.orb.detectAndCompute(gray, None)
        if des is None or len(kps) < 20:
            return None, None
        return des, np.array([k.pt for k in kps], np.float32)

    def match(self, des_a, pts_a, des_b, pts_b):
        """Returns (geometrically consistent matches, horizontal shift of A relative to B in pixels).
        Ratio-test matches are verified with RANSAC (similarity transform), which rejects
        look-alike places whose features do not move together."""
        if des_a is None or des_b is None or len(des_b) < 2:
            return 0, 0.0
        pairs = self.bf.knnMatch(des_a, des_b, k=2)
        good = [m for m, *n in pairs if n and m.distance < 0.75 * n[0].distance and m.distance < 64]
        if len(good) < 8:
            return 0, 0.0
        a = np.float32([pts_a[m.queryIdx] for m in good])
        b = np.float32([pts_b[m.trainIdx] for m in good])
        M, mask = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=6.0)
        if M is None or mask is None:
            return 0, 0.0
        inl = mask.ravel().astype(bool)
        scale = math.hypot(M[0, 0], M[1, 0])
        if not 0.6 < scale < 1.6:  # same place seen from roughly the same spot
            return 0, 0.0
        dx = float(np.median(a[inl, 0] - b[inl, 0])) if inl.any() else 0.0
        return int(inl.sum()), dx


FEATURES = Features()


# ======================================================================================
class FlatMap:
    def __init__(self, path=MAP_DIR):
        self.path = path
        self.lock = threading.RLock()
        self.nodes, self.edges, self.rooms, self.sessions = [], [], [], []
        self.des, self.pts = {}, {}
        self.load()

    # ---- persistence
    def load(self):
        try:
            with open(os.path.join(self.path, "map.json"), encoding="utf-8") as f:
                data = json.load(f)
            self.nodes, self.edges = data["nodes"], [tuple(e) for e in data["edges"]]
            self.rooms, self.sessions = data["rooms"], data["sessions"]
            feats = np.load(os.path.join(self.path, "features.npz"))
            for n in self.nodes:
                i = n["id"]
                if f"d{i}" in feats:
                    self.des[i], self.pts[i] = feats[f"d{i}"], feats[f"p{i}"]
        except (OSError, ValueError, KeyError):
            pass

    def save(self):
        with self.lock:
            os.makedirs(self.path, exist_ok=True)
            with open(os.path.join(self.path, "map.json"), "w", encoding="utf-8") as f:
                json.dump({"nodes": self.nodes, "edges": self.edges, "rooms": self.rooms,
                           "sessions": self.sessions}, f)
            arrays = {}
            for i, d in self.des.items():
                arrays[f"d{i}"], arrays[f"p{i}"] = d, self.pts[i]
            np.savez_compressed(os.path.join(self.path, "features.npz"), **arrays)

    def clear(self):
        with self.lock:
            self.nodes, self.edges, self.rooms, self.sessions = [], [], [], []
            self.des, self.pts = {}, {}
            shutil.rmtree(self.path, ignore_errors=True)

    # ---- graph
    def node(self, i):
        return self.nodes[i]

    def add_session(self, anchored):
        s = {"id": len(self.sessions), "started": time.strftime("%Y-%m-%d %H:%M"), "anchored": anchored}
        self.sessions.append(s)
        return s["id"]

    def add_node(self, pose, session, frame, des, pts, labels=()):
        with self.lock:
            i = len(self.nodes)
            self.nodes.append({"id": i, "x": pose[0], "y": pose[1], "th": pose[2], "session": session,
                               "labels": sorted(labels)})
            self.des[i], self.pts[i] = des, pts
            os.makedirs(os.path.join(self.path, "thumbs"), exist_ok=True)
            cv2.imwrite(os.path.join(self.path, "thumbs", f"{i}.jpg"), cv2.resize(frame, (160, 120)))
            return i

    def add_edge(self, a, b, loop=False):
        with self.lock:
            if a != b and (a, b, loop) not in self.edges and (b, a, loop) not in self.edges:
                self.edges.append((a, b, loop))

    def anchored_ids(self):
        ok = {s["id"] for s in self.sessions if s["anchored"]}
        return [n["id"] for n in self.nodes if n["session"] in ok]

    def neighbours(self):
        adj = {n["id"]: [] for n in self.nodes}
        for a, b, loop in self.edges:
            na, nb = self.nodes[a], self.nodes[b]
            w = math.hypot(na["x"] - nb["x"], na["y"] - nb["y"]) + (0.2 if loop else 0.0)
            adj[a].append((b, w))
            adj[b].append((a, w))
        return adj

    def shortest_path(self, start, goal):
        adj, dist, prev = self.neighbours(), {start: 0.0}, {}
        heap = [(0.0, start)]
        while heap:
            d, u = heapq.heappop(heap)
            if u == goal:
                path = [u]
                while u in prev:
                    u = prev[u]
                    path.append(u)
                return path[::-1]
            if d > dist.get(u, 1e9):
                continue
            for v, w in adj.get(u, []):
                if d + w < dist.get(v, 1e9):
                    dist[v], prev[v] = d + w, u
                    heapq.heappush(heap, (d + w, v))
        return None

    def nearest_node(self, x, y, ids=None):
        ids = self.anchored_ids() if ids is None else ids
        if not ids:
            return None
        return min(ids, key=lambda i: (self.nodes[i]["x"] - x) ** 2 + (self.nodes[i]["y"] - y) ** 2)

    # ---- place recognition
    def localize(self, des, pts, candidates=None, exclude=()):
        """Best matching node: (node_id, good_matches, dx_pixels) or (None, 0, 0)."""
        best = (None, 0, 0.0)
        for i in (self.anchored_ids() if candidates is None else candidates):
            if i in exclude or i not in self.des:
                continue
            n, dx = FEATURES.match(des, pts, self.des[i], self.pts[i])
            if n > best[1]:
                best = (i, n, dx)
        return best if best[1] >= MATCH_MIN else (None, best[1], 0.0)

    def merge_session(self, session, node_in_session, pose_in_map):
        """Moves every node of an unanchored session into the map frame, so that
        node_in_session ends up at pose_in_map."""
        with self.lock:
            n = self.nodes[node_in_session]
            dth = wrap(pose_in_map[2] - n["th"])
            c, s = math.cos(dth), math.sin(dth)
            for m in self.nodes:
                if m["session"] == session:
                    rx, ry = m["x"] - n["x"], m["y"] - n["y"]
                    m["x"], m["y"] = pose_in_map[0] + c * rx - s * ry, pose_in_map[1] + s * rx + c * ry
                    m["th"] = wrap(m["th"] + dth)
            self.sessions[session]["anchored"] = True
            return dth

    # ---- rooms
    def cluster_rooms(self):
        """Groups anchored nodes by area. Named rooms are kept; new areas far from every named room
        are added as unnamed rooms (the UI asks for a name). Returns the list of new room ids."""
        with self.lock:
            ids = self.anchored_ids()
            if len(ids) < 3:
                return []
            pts = np.float32([[self.nodes[i]["x"], self.nodes[i]["y"]] for i in ids])
            area = max(1.0, float(np.ptp(pts[:, 0]) * np.ptp(pts[:, 1])))
            k = int(clamp(round(area / 9.0), 1, min(12, len(ids) // 4 or 1)))
            if k > 1:
                crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.01)
                _, lab, centers = cv2.kmeans(pts, k, None, crit, 5, cv2.KMEANS_PP_CENTERS)
            else:
                centers = pts.mean(axis=0, keepdims=True)
            self.rooms = [r for r in self.rooms if r.get("name")]  # forget old unnamed suggestions
            new = []
            for cx, cy in centers:
                if any(math.hypot(r["x"] - cx, r["y"] - cy) < 1.5 for r in self.rooms):
                    continue
                node = self.nearest_node(float(cx), float(cy), ids)
                rid = max([r["id"] for r in self.rooms] + [-1]) + 1
                self.rooms.append({"id": rid, "name": None, "x": float(cx), "y": float(cy), "node": node})
                new.append(rid)
            self.suggest_names()
            # new areas that look like the same kind of room and are close together: one room
            merged = True
            while merged:
                merged = False
                fresh = [r for r in self.rooms if r["id"] in new]
                for a in fresh:
                    for b in fresh:
                        if a["id"] < b["id"] and a.get("suggestion") and a["suggestion"] == b.get("suggestion") \
                                and math.hypot(a["x"] - b["x"], a["y"] - b["y"]) < 3.0:
                            a["x"], a["y"] = (a["x"] + b["x"]) / 2, (a["y"] + b["y"]) / 2
                            a["node"] = self.nearest_node(a["x"], a["y"], ids)
                            self.rooms.remove(b)
                            new.remove(b["id"])
                            merged = True
                            break
                    if merged:
                        break
            self.suggest_names()
            return new

    def suggest_names(self):
        """Uses the objects the camera saw around each room to suggest a name (bed -> Bedroom...)."""
        with self.lock:
            if not self.rooms:
                return
            counts = {r["id"]: {} for r in self.rooms}
            for i in self.anchored_ids():
                n = self.nodes[i]
                r = min(self.rooms, key=lambda r: (r["x"] - n["x"]) ** 2 + (r["y"] - n["y"]) ** 2)
                for lab in n.get("labels", []):
                    counts[r["id"]][lab] = counts[r["id"]].get(lab, 0) + 1
            for r in self.rooms:
                c = counts[r["id"]]
                scores = {name: sum(w * min(c.get(lab, 0), 3) for lab, w in hints.items())
                          for name, hints in ROOM_HINTS}
                best = max(scores, key=scores.get)
                r["suggestion"] = best if scores[best] >= 2 else None
                r["objects"] = [lab for lab, _ in sorted(c.items(), key=lambda kv: -kv[1])
                                if lab not in IGNORED_LABELS][:5]

    def add_room_here(self, name, x, y):
        with self.lock:
            node = self.nearest_node(x, y)
            if node is None:
                return None
            rid = max([r["id"] for r in self.rooms] + [-1]) + 1
            self.rooms.append({"id": rid, "name": name, "x": x, "y": y, "node": node})
            return rid

    def rename_room(self, rid, name):
        with self.lock:
            for r in self.rooms:
                if r["id"] == rid:
                    r["name"] = name.strip() or None

    def delete_room(self, rid):
        with self.lock:
            self.rooms = [r for r in self.rooms if r["id"] != rid]

    def room(self, rid):
        return next((r for r in self.rooms if r["id"] == rid), None)

    def summary(self):
        with self.lock:
            return {"nodes": [[n["id"], round(n["x"], 3), round(n["y"], 3), n["session"]] for n in self.nodes],
                    "edges": [[a, b, int(loop)] for a, b, loop in self.edges],
                    "rooms": self.rooms,
                    "anchored": sorted({s["id"] for s in self.sessions if s["anchored"]})}


# ======================================================================================
class Localizer:
    """Shared helper: corrects the odometry when the camera recognises a stored node."""

    def __init__(self, fmap, odom):
        self.fmap, self.odom = fmap, odom
        self.hfov = math.radians(odom.cal.get("camera_hfov_deg", 65.0))

    def correct(self, node_id, n_matches, dx, width=640):
        node = self.fmap.node(node_id)
        th = wrap(node["th"] - dx * self.hfov / width)
        x, y, cur_th = self.odom.pose()
        a = 1.0 if n_matches >= MATCH_STRONG else 0.5
        self.odom.set(x + a * (node["x"] - x), y + a * (node["y"] - y), cur_th + a * wrap(th - cur_th))


class MapScanner(Brain):
    """Records nodes while driving. auto=True explores on its own (see Explorer);
    auto=False lets you drive with the keyboard/joystick while it records.
    Every node also stores the objects YOLO saw there, used to suggest room names."""

    def __init__(self, fmap, odom, auto=False):
        super().__init__()
        self.fmap, self.odom, self.auto = fmap, odom, auto
        self.name = "scan (auto explore)" if auto else "scan (you drive)"
        self.accepts_manual = not auto
        self.explorer = Explorer(self) if auto else None
        self.loc = Localizer(fmap, odom)
        self.session = None
        self.last_node = None
        self.last_pose = None
        self.last_t = 0.0
        self.added = 0
        self.seen = set()   # objects seen since the last node
        self.last_new_ground = time.time()  # last time a node was added away from every other node
        self.done = False
        self.hold_until = 0.0              # manual scan: drone held still until this time
        self.max_speed, self.max_turn = 25, CAL_TURN  # manual driving limits while scanning

    def begin(self, frame):
        des, pts = FEATURES.compute(frame)
        has_map = bool(self.fmap.anchored_ids())
        node, n, dx = self.fmap.localize(des, pts) if (has_map and des is not None) else (None, 0, 0)
        if node is not None:
            self.odom.set(0, 0, 0)
            self.loc.correct(node, MATCH_STRONG, dx, frame.shape[1])
            self.session = self.fmap.add_session(anchored=True)
            self.last_node = node
            self.log(f"Scan: recognised a known place (node {node}); extending the map from here")
        else:
            self.odom.set(0, 0, 0)
            self.session = self.fmap.add_session(anchored=not has_map)
            if has_map:
                self.log("Scan: this place is not in the map yet. Recording; it will be joined to the map "
                         "as soon as it passes a known place.")
        self.last_pose = None

    def step(self, frame, drone):
        if self.session is None:
            self.begin(frame)
        now = time.time()
        if self.explorer:
            # the explorer moves in stop-and-go steps and hands over a sharp image after each one
            frame = self.explorer.step(frame, drone)
            if self.explorer.want_keyframe:
                self.explorer.want_keyframe = False
                self.seen |= self.explorer.sensor.last_labels
                x, y, th = self.odom.pose()
                if self.last_pose is None \
                        or math.hypot(x - self.last_pose[0], y - self.last_pose[1]) > KEYFRAME_DIST \
                        or abs(wrap(th - self.last_pose[2])) > 0.75:
                    self._keyframe(self.explorer.sharp_frame, (x, y, th), now)
            self.done = self.explorer.done
        else:
            # manual scan: after moving a bit, hold the drone still, let the image settle, then record
            x, y, th = self.odom.pose()
            moved = self.last_pose is None \
                or math.hypot(x - self.last_pose[0], y - self.last_pose[1]) > KEYFRAME_DIST \
                or abs(wrap(th - self.last_pose[2])) > KEYFRAME_TURN \
                or (now - self.last_t > KEYFRAME_MAX_DT and (drone._speed or drone._turn))
            if moved and not self.hold_until and now - drone.last_jump > 1.5:
                self.hold_until = now + SETTLE_TIME
                drone.stop()
            if self.hold_until and now >= self.hold_until:
                self.hold_until = 0.0
                self._keyframe(frame, self.odom.pose(), now)
            if self.hold_until:
                label(frame, "HOLD ON: taking a still picture...", y=100, color=(0, 200, 255))

        sess = self.fmap.sessions[self.session]
        label(frame, f"SCANNING  nodes +{self.added}  total {len(self.fmap.nodes)}"
                     + ("" if sess["anchored"] else "  (not joined to the map yet)"),
              y=75 if self.auto else 50, color=(255, 200, 0))
        return frame

    def tick(self, drone):
        if self.explorer:
            self.explorer.tick(drone)
            self.done = self.explorer.done

    def _keyframe(self, frame, pose, now):
        des, pts = FEATURES.compute(frame)
        if des is None:
            return  # too dark / blurry
        if not self.explorer:  # manual scan: look for objects only at nodes (saves CPU)
            self.seen |= object_labels(yolo()(frame, imgsz=320, conf=0.35, verbose=False)[0])
        labels, self.seen = self.seen, set()
        sess = self.fmap.sessions[self.session]
        # ignore only this scan's latest nodes (we are obviously next to them)
        mine = [n["id"] for n in self.fmap.nodes if n["session"] == self.session]
        recent = set(mine[-15:])
        candidates = None   # unanchored scan: search the whole known map
        if sess["anchored"]:  # we know roughly where we are: only look at nearby places
            candidates = [i for i in self.fmap.anchored_ids()
                          if math.hypot(self.fmap.nodes[i]["x"] - pose[0], self.fmap.nodes[i]["y"] - pose[1]) < 3.0]
        node_id, n_match, dx = self.fmap.localize(des, pts, candidates=candidates, exclude=recent)
        far = not self.fmap.nodes or min(math.hypot(n["x"] - pose[0], n["y"] - pose[1])
                                         for n in self.fmap.nodes) > 0.4
        if node_id is None and far:
            # neither the camera nor the position says we have been here: new ground
            self.last_new_ground = now

        if node_id is not None and not sess["anchored"]:
            # first contact with the known map: move this whole session into the map frame
            i = self.fmap.add_node(pose, self.session, frame, des, pts, labels)
            if self.last_node is not None:
                self.fmap.add_edge(self.last_node, i)
            target = self.fmap.node(node_id)
            th_map = wrap(target["th"] - dx * self.loc.hfov / frame.shape[1])
            dth = self.fmap.merge_session(self.session, i, (target["x"], target["y"], th_map))
            x, y, th = self.odom.pose()
            new = self.fmap.node(i)
            self.odom.set(new["x"], new["y"], wrap(th + dth))
            self.fmap.add_edge(i, node_id, loop=True)
            self.last_node, self.added = i, self.added + 1
            self.log("Scan: joined the new area to the existing map")
        else:
            if node_id is not None:  # loop closure inside the known map: remove drift
                self.loc.correct(node_id, n_match, dx, frame.shape[1])
                pose = self.odom.pose()
            i = self.fmap.add_node(pose, self.session, frame, des, pts, labels)
            if self.last_node is not None:
                self.fmap.add_edge(self.last_node, i)
            if node_id is not None:
                self.fmap.add_edge(i, node_id, loop=True)
            self.last_node, self.added = i, self.added + 1
        self.last_pose, self.last_t = self.odom.pose(), now

    def stop(self, drone):
        drone.stop()

    def finish(self):
        """Saves the map and returns the ids of new rooms that need a name."""
        new_rooms = self.fmap.cluster_rooms()
        self.fmap.save()
        return new_rooms


class Navigator(Brain):
    """Drives to a room following the stored graph. tick() runs the control loop (also without
    camera); step() uses the camera to recognise places and to slow down near obstacles."""

    def __init__(self, fmap, odom, room, use_camera=True, max_speed=25):
        super().__init__()
        self.fmap, self.odom, self.room = fmap, odom, room
        self.name = f"go to {room.get('name') or 'room'}"
        self.use_camera = use_camera
        self.max_speed = max_speed
        self.loc = Localizer(fmap, odom)
        self.sensor = ObstacleSensor() if use_camera else None
        self.ramp = Ramp(accel=80)
        self.path, self.i = None, 0
        self.ahead = 0.0
        self.done = False
        self.result = None
        self._last_loc = 0.0
        self._created = time.time()
        if not use_camera:
            self._plan(None)

    def _plan(self, start):
        if start is None:
            x, y, _ = self.odom.pose()
            start = self.fmap.nearest_node(x, y)
        goal = self.room["node"]
        self.path = self.fmap.shortest_path(start, goal) if start is not None else None
        self.i = 0
        if not self.path:
            self._finish("No route to that room: scan the area that connects them")
        else:
            self.log(f"Route to {self.room.get('name')}: {len(self.path)} waypoints")

    def _finish(self, msg):
        self.done, self.result = True, msg
        self.log(msg)

    def path_xy(self):
        return [[self.fmap.node(i)["x"], self.fmap.node(i)["y"]] for i in (self.path or [])]

    def step(self, frame, drone):
        now = time.time()
        if self.path is None:
            des, pts = FEATURES.compute(frame)
            node, n, dx = self.fmap.localize(des, pts) if des is not None else (None, 0, 0)
            if node is not None:
                self.loc.correct(node, MATCH_STRONG, dx, frame.shape[1])
                self._plan(node)
            else:
                self.log("I don't recognise this place; using the last known position")
                self._plan(None)
        elif not self.done and now - self._last_loc > 0.6:
            self._last_loc = now
            window = self.path[max(0, self.i - 3): self.i + 6]
            des, pts = FEATURES.compute(frame)
            if des is not None:
                node, n, dx = self.fmap.localize(des, pts, candidates=window)
                if node is not None:
                    self.loc.correct(node, n, dx, frame.shape[1])
        if self.sensor and not self.done:
            close, _ = self.sensor.assess(frame)
            self.ahead = close["center"]
        if not self.done and self.path:
            label(frame, f"GOING TO {self.room.get('name')}  waypoint {self.i + 1}/{len(self.path)}"
                         f"  ahead {self.ahead:.2f}", color=(255, 200, 0))
        return frame

    def tick(self, drone):
        if self.path is None and not self.done and time.time() - self._created > 2.5:
            self.log("No video: navigating from the last known position")
            self._plan(None)
        if self.done or not self.path:
            return
        x, y, th = self.odom.pose()
        # skip waypoints already reached
        while self.i < len(self.path) - 1:
            n = self.fmap.node(self.path[self.i])
            if math.hypot(n["x"] - x, n["y"] - y) < 0.3:
                self.i += 1
            else:
                break
        n = self.fmap.node(self.path[self.i])
        dx, dy = n["x"] - x, n["y"] - y
        dist = math.hypot(dx, dy)
        last = self.i == len(self.path) - 1
        if last and dist < 0.2:
            drone.stop()
            self.ramp.reset()
            self._finish(f"Arrived at {self.room.get('name')}")
            return
        err = wrap(math.atan2(dy, dx) - th)
        if abs(err) > 0.6:
            self.ramp.reset()
            # face the next waypoint, turning at the same rate used for calibration
            drone.move(0, TURN_SIGN * (CAL_TURN if err > 0 else -CAL_TURN))
            return
        target = min(self.max_speed, 15 + dist * (40 if last else 80))
        if self.ahead > 0.85:
            target = 0           # something right in front: wait
        else:
            target *= 1 - 0.7 * self.ahead
        drone.move(self.ramp.update(target), TURN_SIGN * clamp(err * 50, -CAL_TURN, CAL_TURN))

    def stop(self, drone):
        self.ramp.reset()
        drone.stop()


class Pulser:
    """Stop-and-go motion: move for a short time, stop, wait until the camera image is still.
    The Jumping Sumo camera blurs a lot while moving, so every observation is taken stopped."""

    def __init__(self):
        self.phase = "idle"    # idle -> moving -> settling -> ready
        self.until = 0.0

    def start(self, drone, speed, turn, seconds):
        drone.move(speed, TURN_SIGN * turn)
        self.phase, self.until = "moving", time.time() + seconds

    def update(self, drone):
        """Call every frame. Returns True once, when the image has settled after the movement."""
        now = time.time()
        if self.phase == "moving" and now >= self.until:
            drone.stop()
            self.phase, self.until = "settling", now + SETTLE_TIME
        elif self.phase == "settling" and now >= self.until:
            self.phase = "ready"
            return True
        elif self.phase == "moving":
            pass
        return False

    @property
    def busy(self):
        return self.phase in ("moving", "settling")


class TurnCalibrator(Brain):
    """Turns in small steps (pulse, stop, look) until the camera sees the starting view again.
    Angle per pulse -> rad_per_s_per_unit, valid for the same pulsed turns used while exploring."""

    name = "calibrate turning"
    MAX_PULSES = 90

    def __init__(self, cal, on_done):
        super().__init__()
        self.cal, self.on_done = cal, on_done
        self.hfov = math.radians(cal.get("camera_hfov_deg", 65.0))
        self.pulser = Pulser()
        self.ref = None
        self.pulses = 0
        self.best = (0, 0, 0.0)   # (matches, pulses, dx)
        self.left_start = False   # the starting view has gone out of sight
        self.done = False

    def step(self, frame, drone):
        if self.done:
            return frame
        if self.ref is None:
            des, pts = FEATURES.compute(frame)
            if des is None:
                label(frame, "Calibration: point the drone at something with texture", color=(0, 0, 255))
                return frame
            self.ref = (des, pts)
            self.pulser.start(drone, 0, CAL_TURN, PULSE_TURN_T)
            self.pulses = 1
        elif self.pulser.update(drone):
            self._look(frame, drone)
            if not self.done:
                self.pulser.start(drone, 0, CAL_TURN, PULSE_TURN_T)
                self.pulses += 1
        label(frame, f"CALIBRATING TURN  step {self.pulses}  best match {self.best[0]}"
                     f"  {'(image settling)' if self.pulser.phase == 'settling' else ''}", color=(255, 200, 0))
        return frame

    def _look(self, frame, drone):
        des, pts = FEATURES.compute(frame)
        n, dx = FEATURES.match(des, pts, *self.ref) if des is not None else (0, 0.0)
        if not self.left_start:
            if self.pulses >= 6 and n >= MATCH_MIN and abs(dx) < 20:
                return self._end(drone, "Calibration failed: the drone does not seem to be turning "
                                        "(turn power too low for this floor?)")
            self.left_start = n < MATCH_MIN // 2
        elif n > self.best[0]:
            self.best = (n, self.pulses, dx)
        elif self.best[0] >= MATCH_MIN and n < self.best[0] * 0.7:
            # peak passed: full turn = 2*pi, corrected by how far the view is still shifted
            _, k, dx_best = self.best
            angle = 2 * math.pi - dx_best * self.hfov / frame.shape[1]
            per_pulse = angle / k
            rate = per_pulse / (PULSE_TURN_T * CAL_TURN)
            self.cal["rad_per_s_per_unit"] = rate
            save_calibration(self.cal)
            return self._end(drone, f"Calibration done: {k} steps for a full turn "
                                    f"({math.degrees(per_pulse):.0f} deg per step)")
        if self.pulses >= self.MAX_PULSES:
            self._end(drone, "Calibration failed: never saw the starting view again")

    def _end(self, drone, msg):
        drone.stop()
        self.done = True
        self.log(msg)
        self.on_done()


class Explorer:
    """
    Autonomous exploration for MapScanner(auto=True), everything in slow stop-and-go steps:

      look    turn 360 deg in small steps; after each step, with the image still, measure free space
              (camera + YOLO obstacle sensor) in that direction and store a map node
      choose  pick the free direction that leads furthest from places already visited (frontier)
      turn    turn towards it in small steps
      drive   short hops forward (stop and check after each hop) for up to ~1.5 m, then look again
      goto    nothing new around: go back along the map to the nearest spot with unexplored directions
      done    no frontiers left anywhere -> the scan ends and rooms are proposed
    """

    BINS = 12
    LEG = 1.5            # m driven before looking around again
    FREE_MIN = 0.75      # 1 - obstacle closeness needed to pick a direction (stricter than STOP_CLOSE,
                         # so the drone can really drive some distance that way)
    STOP_CLOSE = 0.5     # obstacle closeness that ends a drive leg
    AHEAD = 0.7          # m: the point checked for novelty in each direction (must be reachable)
    NOVELTY_MIN = 0.45   # m: a direction is new if that point is this far from every node
    NO_NEW_GROUND = 240  # s without reaching new ground -> exploration is complete
    MAX_TIME = 30 * 60   # s: hard limit for one exploration (battery, safety)

    def __init__(self, scanner):
        self.sc, self.fmap, self.odom = scanner, scanner.fmap, scanner.odom
        self.sensor = ObstacleSensor()
        self.pulser = Pulser()
        self.lookpoints = []
        self.state = None
        self.done = False
        self.want_keyframe = False
        self.sharp_frame = None
        self.nav = None
        self.target_bearing = None
        self.target_lp = None
        self.last_close = {"left": 0, "center": 0, "right": 0}
        self.blocked = []   # (x, y, bearing): directions that were blocked right away from that spot
        self.started = time.time()
        self._enter("look")

    # ---- helpers
    def _enter(self, state):
        self.state, self.t_state = state, time.time()
        x, y, th = self.odom.pose()
        if state == "look":
            self.spun, self.prev_th = 0.0, th
            self.free = [[] for _ in range(self.BINS)]
            self.first_sample = True
        elif state == "drive":
            self.leg_start = (x, y)

    def _bin(self, th):
        return int((th % (2 * math.pi)) / (2 * math.pi) * self.BINS) % self.BINS

    def _novelty(self, px, py):
        nodes = self.fmap.nodes
        if not nodes:
            return 10.0
        return min(math.hypot(n["x"] - px, n["y"] - py) for n in nodes)

    def _was_blocked(self, x, y, bearing):
        return any(math.hypot(bx - x, by - y) < 0.6 and abs(wrap(bb - bearing)) < 0.5
                   for bx, by, bb in self.blocked)

    def _finish(self, msg):
        self.done = True
        self.sc.log(msg)

    def _turn_pulse(self, err):
        """Pulse length for a turn of err radians (shorter when close)."""
        rate = self.odom.cal["rad_per_s_per_unit"] * CAL_TURN
        return clamp(abs(err) / max(rate, 1e-3), 0.12, PULSE_TURN_T)

    # ---- per frame (camera)
    def step(self, frame, drone):
        now = time.time()
        if drone.battery is not None and drone.battery < 12 and not self.done:
            self._finish("Battery low: exploration stopped")
        if self.done:
            drone.stop()
            return frame
        if now - self.sc.last_new_ground > self.NO_NEW_GROUND:
            self._finish("Exploration complete: no new ground found in the last minutes")
            drone.stop()
            return frame
        if now - self.started > self.MAX_TIME:
            self._finish("Exploration stopped after 30 minutes: scan again to extend the map")
            drone.stop()
            return frame
        if self.state == "goto":
            frame = self.nav.step(frame, drone)
            label(frame, "EXPLORING: going back to an unexplored spot", y=100, color=(255, 200, 0))
            return frame

        settled = self.pulser.update(drone)
        if settled or (not self.pulser.busy and self.pulser.phase == "idle"):
            self.sharp_frame = frame.copy()
            close, _ = self.sensor.assess(frame)
            self.last_close = close
            self.want_keyframe = True
            self.pulser.phase = "idle"
            self._decide(close, drone)
        label(frame, f"EXPLORING: {self.state}  free ahead {1 - self.last_close['center']:.2f}"
                     f"{'  (image settling)' if self.pulser.phase == 'settling' else ''}",
              y=100, color=(255, 200, 0))
        return frame

    def _decide(self, close, drone):
        """Called with a still, sharp image after every step."""
        x, y, th = self.odom.pose()
        st = self.state
        if st == "look":
            if not self.first_sample:
                self.spun += abs(wrap(th - self.prev_th))
            self.first_sample, self.prev_th = False, th
            self.free[self._bin(th)].append(1 - close["center"])
            if self.spun >= 2 * math.pi or time.time() - self.t_state > 120:
                self._choose(x, y, th)
            else:
                self.pulser.start(drone, 0, CAL_TURN, PULSE_TURN_T)
        elif st == "turn":
            err = wrap(self.target_bearing - th)
            if abs(err) < 0.2:
                self._enter("drive")
                self._decide(close, drone)
            elif time.time() - self.t_state > 60:
                self._enter("look")
                self.pulser.start(drone, 0, CAL_TURN, PULSE_TURN_T)
            else:
                self.pulser.start(drone, 0, CAL_TURN if err > 0 else -CAL_TURN, self._turn_pulse(err))
        elif st == "drive":
            travelled = math.hypot(x - self.leg_start[0], y - self.leg_start[1])
            if close["center"] > self.STOP_CLOSE or travelled >= self.LEG:
                if travelled < 0.3:  # blocked almost at once: never try this direction from here again
                    self.blocked.append((self.leg_start[0], self.leg_start[1], self.target_bearing))
                self._enter("look")
                self.pulser.start(drone, 0, CAL_TURN, PULSE_TURN_T)
            else:
                steer = clamp(wrap(self.target_bearing - th) * 20 + (close["left"] - close["right"]) * 15, -10, 10)
                self.pulser.start(drone, SCAN_SPEED, steer, HOP_T)

    def _choose(self, x, y, th):
        free = [sum(v) / len(v) if v else 0.0 for v in self.free]
        cands = []
        for b in range(self.BINS):
            if free[b] < self.FREE_MIN:
                continue
            bearing = wrap((b + 0.5) * 2 * math.pi / self.BINS)
            if self._was_blocked(x, y, bearing):
                continue
            nov = self._novelty(x + self.AHEAD * math.cos(bearing), y + self.AHEAD * math.sin(bearing))
            if nov >= self.NOVELTY_MIN:
                cands.append((bearing, free[b], nov))
        lp = {"x": x, "y": y, "node": self.sc.last_node, "frontiers": [c[0] for c in cands]}
        self.lookpoints.append(lp)
        if cands:
            best = max(cands, key=lambda c: c[1] * 0.5 + min(c[2], 2.0) + 0.3 * math.cos(wrap(c[0] - th)))
            lp["frontiers"].remove(best[0])
            self.target_bearing = best[0]
            self.sc.log(f"Exploring: {len(cands)} new directions here, heading {math.degrees(best[0]):.0f} deg")
            self._enter("turn")
        else:
            self._go_to_frontier()

    def _go_to_frontier(self):
        x, y, _ = self.odom.pose()
        best = None
        for lp in self.lookpoints:
            lp["frontiers"] = [b for b in lp["frontiers"]
                               if self._novelty(lp["x"] + self.AHEAD * math.cos(b),
                                                lp["y"] + self.AHEAD * math.sin(b)) >= self.NOVELTY_MIN
                               and not self._was_blocked(lp["x"], lp["y"], b)]
            if lp["frontiers"] and lp["node"] is not None:
                d = math.hypot(lp["x"] - x, lp["y"] - y)
                if best is None or d < best[0]:
                    best = (d, lp)
        if best is None:
            self._finish("Exploration complete: no unexplored directions left")
            return
        self.target_lp = best[1]
        self.nav = Navigator(self.fmap, self.odom, {"node": self.target_lp["node"], "name": "unexplored spot"},
                             use_camera=True, max_speed=SCAN_SPEED)
        self.nav.log = self.sc.log
        self.sc.log("Exploring: nothing new here, going back to a spot with unexplored directions")
        self._enter("goto")

    # ---- control loop (also runs without camera)
    def tick(self, drone):
        if self.state != "goto" or self.done:
            return
        self.nav.tick(drone)
        if self.nav.done:
            lp = self.target_lp
            if (self.nav.result or "").startswith("Arrived") and lp["frontiers"]:
                self.target_bearing = lp["frontiers"].pop(0)
                self._enter("turn")
            else:
                lp["frontiers"] = []          # unreachable: forget it
                self._enter("look")
            self.pulser.phase = "idle"
