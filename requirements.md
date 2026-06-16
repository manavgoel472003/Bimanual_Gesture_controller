# Requirements

This repo is trimmed to the files needed to run `example/bimanual_xyz_tilt_rpy_demo.py`.

## Runtime Dependencies

Install these with `pip install -r requirements.txt`.

| Package | Why it is needed |
|---|---|
| `numpy` | vector math, smoothing, gesture state, joint state math |
| `opencv-python` | camera capture, overlays, MP4 recording |
| `mediapipe` | Holistic body and hand tracking |
| `pin` | Pinocchio rigid-body kinematics backend |
| `pyyaml` | loads `config/arm.yaml` and `config/gripper.yaml` |
| `motorbridge` | hardware communication for the arm and gripper |
| `meshcat` | retained because the packaged control library declares it and some supporting modules import trajectory/visualization helpers |
| `matplotlib` | retained for compatibility with the packaged control library |

## Included Assets

The repo also includes these non-Python runtime files:

- `models/holistic_landmarker.task`
- `config/arm.yaml`
- `config/gripper.yaml`
- `urdf/reBot-DevArm_fixend_description/...`

These are required because the demo loads:

- MediaPipe Holistic model data
- motor and gripper configuration
- the robot URDF and meshes for Pinocchio FK/IK

## System Assumptions

- Python `3.10+`
- Linux or Ubuntu is the expected target environment
- a working camera for gesture tracking
- a reachable robot transport such as `/dev/ttyACM0` or the configured CAN interface

## Install Command

```bash
pip install -r requirements.txt
```

## Optional Notes

- If OpenCV HighGUI is unavailable, the demo falls back to Tk for preview. On some systems that also means `Pillow` may be useful for preview fallback.
- If you are only reviewing the code and not controlling hardware, `motorbridge` is still imported by the control stack and remains required at import time.
