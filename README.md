# Jumping Sumo AI

Control a **Parrot Jumping Sumo** (also Jumping Race / Jumping Night) from your PC without the Parrot app,
with a browser interface, live video and local AI: person following, obstacle avoidance and a map of your
home with one-click navigation to each room.

Everything runs locally on Windows. No cloud services and no API keys.

## Features

- **Own ARSDK3 implementation** (`sumo.py`): handshake, piloting, jumps, postures, animations, battery and
  the MJPEG video stream, straight over the drone's WiFi.
- **Web interface** at `https://localhost` (`server.py` + `static/index.html`): live video, keyboard
  (WASD / arrows) or touch joystick, speed sliders, actions, log.
- **Automatic WiFi**: the PC looks for the drone's network, joins it, retries until it works,
  reconnects if the link drops and goes back to your previous WiFi when you close the app.
- **Follow person** (YOLOv8): turns towards the person and keeps a distance with smooth acceleration.
  If the person in front shows the **middle finger** (MediaPipe hand landmarks), the drone jumps at them.
- **Avoid obstacles**: speeds up when the way ahead is clear and slows down progressively as it gets close
  to something, steering to the freer side. It learns the texture of your floor so patterned rugs are not
  obstacles, and backs up if it gets stuck.
- **Flat map** (`mapping.py`): scan your home while you drive (or let it explore on its own), name the
  rooms it finds and send the drone to any of them with one click.
  - Scans can be repeated to extend the map (e.g. a door was closed the first time): a new scan recognises
    known places and is merged into the existing map automatically.
  - Navigation follows the recorded graph using dead reckoning and corrects drift whenever the camera
    recognises a stored place. It also works **without camera** (less accurate).

## Requirements

- Windows 10/11 with WiFi and Python 3.12
- A Parrot Jumping Sumo / Jumping Race / Jumping Night

## Setup

```powershell
python -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt
```

Model files (YOLOv8n and MediaPipe hand landmarker) are downloaded into `models/` on first use.

## Run

Double-click `start.bat` (or run `venv\Scripts\python.exe server.py`). The browser opens `https://localhost`.
The certificate is self-signed and generated on your machine, so the browser warns the first time:
choose *Advanced → Continue to localhost*.

Turn the drone on: the PC joins its WiFi by itself. While the PC is on the drone's WiFi it has no internet
(a single WiFi adapter can only join one network). Use a network cable or a second USB WiFi adapter if you
need both at the same time.

### Windows firewall

If you get a connection but no video or battery, Windows may be blocking Python on public networks.
Mark only the drone's network as private (Settings → Network → the JumpingSumo network → Private).

## Mapping your home

1. Optional but recommended: **Calibrate turning** (the drone spins once and times a full turn with the camera).
2. **Scan · I drive** and drive slowly through the rooms, or **Scan · auto explore**.
3. **Stop scan**. The app groups the visited places into rooms and asks you to name each new one.
4. Press **Go** next to a room.
5. Scan again any time to add areas. Start from somewhere already mapped, or the new part will be joined as
   soon as the drone passes a known place.

Map data stays in `maps/` (ignored by git).

## Files

| File | What it does |
|---|---|
| `sumo.py` | ARSDK3 protocol client (commands, telemetry, video) |
| `server.py` | Web server, drone service, modes, WebSocket API |
| `static/index.html` | Browser UI |
| `brains.py` | Follow person (+ gesture jump) and obstacle avoidance |
| `mapping.py` | Odometry, place recognition (ORB + RANSAC), map graph, rooms, navigation, turn calibration |
| `wifi.py` | Finds and joins the drone's WiFi, restores the previous network |
| `viewer.py` | Lightweight OpenCV desktop viewer (alternative to the web UI) |
| `scan_ble.py` | Bluetooth LE scan for Parrot minidrones |

## Tuning

- `brains.TURN_SIGN`: set to `-1` if the drone turns the opposite way.
- `maps/calibration.json`: `m_per_s_per_unit` (forward speed per speed unit) and `rad_per_s_per_unit`
  (turn rate, set by *Calibrate turning*).

## Roadmap

- Detect stairs and steps and learn to climb small ones using jumps.

## Disclaimer

Not affiliated with Parrot. The attack jump is a toy feature: keep the drone away from faces, pets and
fragile things.
