# Bimanual Gesture Controller

Real-time bimanual gesture control for the reBot / Seeed B601 arm.

This repo packages the runtime files needed for the `bimanual_xyz_tilt_rpy_demo.py` demo:

- MediaPipe Holistic for body and hand tracking
- OpenCV for camera capture, overlays, and recording
- Pinocchio-based forward and inverse kinematics
- direct wrist-joint control for joints 4, 5, and 6
- `motorbridge` for the physical arm and gripper interface

## Demo Summary

The demo splits control across both hands:

- right hand controls Cartesian `X`, `Y`, and `Z` motion
- left hand controls wrist joints in arm mode
- both hands above shoulders switches into gripper mode
- touching both hands together or clapping sends the robot home

## Gesture Mapping

### Right Hand: XYZ translation

| Gesture | Robot action |
|---|---|
| open palm + thumb right | move `X+` |
| open palm + thumb left | move `X-` |
| thumb up | move `Z+` |
| thumb down | move `Z-` |
| closed thumb left | move `Y+` |
| closed thumb right | move `Y-` |

### Left Hand: wrist control in arm mode

| Gesture | Robot action |
|---|---|
| open left palm twist | rotate wrist joint 6 |
| left thumb up / down, palm not open | control wrist joint 4 |
| left thumb left / right, palm not open | control wrist joint 5 |

### Gripper mode

| Gesture | Robot action |
|---|---|
| both hands above shoulders | switch to gripper mode |
| left-hand pinch close / open | close / open gripper gradually |

### Home / reset

| Gesture | Robot action |
|---|---|
| touch both hands together | send robot home |
| clap | send robot home |

## Repository Layout

```text
Bimanual_Gesture_controller/
├── example/
│   ├── bimanual_xyz_tilt_rpy_demo.py
│   └── bimanual_hand_control_6dof_demo.py
├── reBotArm_control_py/
├── config/
├── models/
├── urdf/
├── docs/
├── requirements.txt
├── requirements.md
└── pyproject.toml
```

## Installation

Python `3.10+` is required.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you use `uv`:

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

## Run

From the repo root:

```bash
python example/bimanual_xyz_tilt_rpy_demo.py --record-both
```

Useful options:

```bash
python example/bimanual_xyz_tilt_rpy_demo.py \
  --camera 0 \
  --arm-camera 4 \
  --record-both
```

## Notes

- `models/holistic_landmarker.task` is included so the demo does not need to download the model on first run.
- The code expects access to the reBot / Seeed B601 hardware unless you add your own dry-run path.
- Camera indices may need to be adjusted for your machine.

## Documentation

- Demo writeup: [docs/BIMANUAL_GESTURE_DEMO.md](docs/BIMANUAL_GESTURE_DEMO.md)
- Dependency notes: [requirements.md](requirements.md)
