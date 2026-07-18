# Depth-Based Branch

This branch contains the Bimanual Gesture Controller with resizable OpenCV
display windows. It is kept separate from `main` so the display behavior can be
tested before it is merged.

> **Scope:** this branch currently updates the display behavior of the existing
> camera-based gesture demos. It does not yet include the separate Orbbec
> depth-camera hand-follow program.

## What Changed

Both gesture demos now create their OpenCV windows with:

- `WINDOW_NORMAL`, so the window can be resized by dragging its borders;
- `WINDOW_FREERATIO`, so the video fills the selected window size without
  letterboxing;
- `WINDOW_GUI_NORMAL`, so the Qt toolbar and status bar do not consume display
  space.

OpenCV scales the original camera frame directly. The application does not feed
the measured window dimensions back into `imshow`, which avoids the resize loop
that previously caused the window to snap back or ignore manual resizing.

## Installation

Python 3.10 or newer is required.

```bash
git clone https://github.com/manavgoel472003/Bimanual_Gesture_controller.git
cd Bimanual_Gesture_controller
git switch depth-based

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Run the primary bimanual controller:

```bash
python example/bimanual_xyz_tilt_rpy_demo.py --record-both
```

Or run the underlying 6-DOF gesture demo:

```bash
python example/bimanual_hand_control_6dof_demo.py
```

Camera indices can be selected when needed:

```bash
python example/bimanual_xyz_tilt_rpy_demo.py \
  --camera 0 \
  --arm-camera 4 \
  --record-both
```

After the window opens, drag any edge or corner to resize it. The camera image
should continuously fill the window.

## Gesture Summary

- Right hand controls Cartesian X, Y, and Z translation.
- Left hand controls wrist joints 4, 5, and 6 in arm mode.
- Both hands above the shoulders switch to gripper mode.
- Left-hand pinch opens or closes the gripper while in gripper mode.
- Touching both hands together or clapping sends the arm HOME.

See [README.md](README.md) and
[docs/BIMANUAL_GESTURE_DEMO.md](docs/BIMANUAL_GESTURE_DEMO.md) for the complete
gesture map and safety notes.

## Window Verification

The window configuration was tested at multiple sizes:

- 600 × 400
- 500 × 350
- 400 × 300

At each size, OpenCV reported the requested content dimensions and continued
displaying the unmodified source frame.

## Troubleshooting

If resizing still appears limited:

1. Confirm that you are on the `depth-based` branch.
2. Ensure the desktop window is not maximized or tiled by the window manager.
3. Try dragging to a size smaller than the desktop resolution.
4. Confirm that the installed OpenCV package includes GUI support; the
   `opencv-python-headless` package cannot create interactive windows.

