# Depth-Based Hand-Follow Controller

This branch contains only the Orbbec depth-camera hand-follow controller and
its shared motion constraints. The bimanual gesture controller is intentionally
not included on this branch.

## Files

- `example/depth_hand_follow_demo.py` — depth tracking, two-hand control,
  visualization, arm and gripper commands.
- `example/arm_teleop_constraints.py` — Cartesian workspace, axis mapping,
  smoothing, slew limits, and wrist limits.

## Behavior

The Orbbec camera tracks hands in 3D using aligned color and depth data.

- Right hand, open: control end-effector X/Y/Z.
- Right hand, closed fist: control wrist joints J4/J5/J6.
- Left-hand thumb/index pinch: control the gripper from 5% to 70% open.
- Touch both palms together: disengage and return the arm HOME.
- `e`: engage or disengage arm following.
- `Space` or `n`: capture a new neutral hand position.
- `r`: reset and disengage.
- `q` or `Esc`: quit, safely home, and disable the arm.

Use `--arm-hand left` to swap the arm and gripper hands if MediaPipe reports
camera handedness in the opposite direction.

## Safety

- Real-arm following always starts disengaged.
- `--auto-engage` is ignored when `--arm` is active.
- XYZ commands are workspace-clamped, smoothed, and speed-limited.
- Wrist commands are joint-limited and rejected when forward kinematics places
  the tool outside the Cartesian safety box.
- The gripper is restricted to 5–70% travel.
- The two-hand HOME gesture requires an eight-frame hold, release latch,
  cooldown, image proximity, and 3D depth proximity.
- Shutdown safely homes and disables the arm.

## Runtime Requirements

These two files are the depth-controller source only. They are designed to run
inside the tested `reBotArm_control_py_fresh` workspace, which supplies:

- the `reBotArm_control_py` arm package and hardware configuration;
- `example/bimanual_hand_control_6dof_demo.py`, used for the tested smoothed arm
  and gripper runtime;
- `models/hand_landmarker.task`;
- the Orbbec camera helper `wall_touch_orbbec.py`;
- OpenCV, MediaPipe, NumPy, the Orbbec SDK, Pinocchio, and MotorBridge.

Place the two files in that workspace's `example/` directory:

```text
reBotArm_control_py_fresh/
├── example/
│   ├── depth_hand_follow_demo.py
│   └── arm_teleop_constraints.py
├── models/
│   └── hand_landmarker.task
└── reBotArm_control_py/
```

## Run

First test camera-only mode:

```bash
cd reBotArm_control_py_fresh
.venv/bin/python example/depth_hand_follow_demo.py
```

Then run with the physical arm:

```bash
.venv/bin/python example/depth_hand_follow_demo.py --arm
```

To reverse which tracked hand controls the arm:

```bash
.venv/bin/python example/depth_hand_follow_demo.py --arm --arm-hand left
```

For a headless camera test:

```bash
.venv/bin/python example/depth_hand_follow_demo.py \
  --headless \
  --frames 60 \
  --save-annotated /tmp/depth-follow.png
```

## Resizable Display

The display uses OpenCV's normal, free-ratio window mode. Dragging an edge or
corner resizes the video directly without the application feeding window
dimensions back into `imshow`. This prevents snap-back and resize feedback
loops while allowing the image to fill the window.

The display path was verified at 600×400, 500×350, and 400×300.

