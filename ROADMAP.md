# Roadmap: 3D map, simulator and learning (Open Duck Mini style)

Goal: train the Jumping Sumo in a simulation of the real flat with reinforcement learning and transfer the
policy to the real robot, the way Open Duck Mini is trained in simulation and then walks for real.
Tasks, in order: go to a room → move freely without hitting anything → explore and map → follow/chase.

Constraints: low-quality camera ~15 cm above the floor that blurs while moving, no wheel encoders, laptop
without an NVIDIA GPU (heavy jobs go to Google Colab), no printer (calibration targets are shown on screens).

## Phase 1 — Real data and calibration (now)

- [x] Data recorder: camera frames, commands, estimated pose and events to `datasets/` (`recorder.py`,
      "Record data" button in the web UI).
- [ ] Camera calibration: show a checkerboard full screen on a laptop/phone, the drone takes ~20 still
      pictures from different angles → intrinsics + fisheye distortion.
- [ ] Motion calibration (system identification): scripted runs (straight lines at several speeds, turns
      at several powers, stop-and-go pulses), measured with a tape measure and with the camera looking at
      a known target (screen marker) → real speed, turn rate, delays, drift and noise per command.
- [ ] 20–30 min of recorded manual driving through the flat, slowly, with collisions marked.

## Phase 2 — 3D reconstruction of the flat

- Stop-and-go photo capture (sharp images only) with the pose from odometry + place recognition.
- Monocular depth per photo (Depth Anything V2 Small; metric scale from known objects / markers on
  screens and the calibrated camera height), fused into a point cloud / mesh (Open3D TSDF).
- Optional offline photogrammetry (COLMAP) on Colab for a cleaner model.
- Outputs: 3D mesh + 2D occupancy map (walls, furniture) used to never drive into walls and to keep the
  robot localised.

## Phase 3 — Simulator

- Gymnasium environment built from the reconstructed flat (occupancy map / mesh).
- Robot model from Phase 1 (speed, turn rate, delays, noise, stop-and-go), with domain randomisation.
- Observations close to what the real robot has: low-resolution depth / free-space rays from the camera,
  estimated pose, goal direction. Collisions and getting stuck are simulated.

## Phase 4 — Learning

- Behaviour cloning from the recorded manual driving as a starting point.
- Reinforcement learning (PPO, stable-baselines3) in the simulator: small policies on the laptop CPU,
  bigger ones on Colab.
- Sim-to-real: run the policy on the real drone at limited speed with the obstacle sensor as a safety
  layer, record the runs, and feed the differences back into the simulator.
