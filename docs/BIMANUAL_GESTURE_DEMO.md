# Bimanual Gesture Demo

This document packages the `example/bimanual_xyz_tilt_rpy_demo.py` demo for GitHub readers.

## Technical Stack

- MediaPipe Holistic for pose and hand landmarks
- OpenCV for live camera processing and recording
- Pinocchio FK/IK through `reBotArm_control_py.kinematics`
- direct wrist-joint control with FK/IK safety checks
- `motorbridge` for hardware control

## Presenter Intro

> Hi, my name is Manav, and I’m here at Seeed Studio’s US office in Santa Clara. This demo shows a bimanual gesture-based robot arm control system built on MediaPipe Holistic for real-time body and hand tracking, OpenCV for camera processing, and Pinocchio-based inverse kinematics for arm motion. My right hand controls the robot position in X, Y, and Z, while my left hand controls the wrist joints and gripper behavior. The goal is to make robot control feel more natural and intuitive using simple two-hand gestures in real time.

## Control Mapping

- Right hand:
  - open palm + thumb right -> `X+`
  - open palm + thumb left -> `X-`
  - thumb up -> `Z+`
  - thumb down -> `Z-`
  - closed thumb left -> `Y+`
  - closed thumb right -> `Y-`
- Left hand in arm mode:
  - open palm twist -> wrist joint 6
  - thumb up/down with palm not open -> wrist joint 4
  - thumb left/right with palm not open -> wrist joint 5
- Gripper mode:
  - both hands above shoulders -> gripper mode
  - left-hand pinch -> open or close gripper
- Home:
  - touch both hands together or clap -> home position
