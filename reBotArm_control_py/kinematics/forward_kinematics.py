"""reBot-DevArm forward kinematics module.

Computes the spatial pose of the robot's end-effector from joint angles,
including position (x, y, z), rotation matrix (3×3), and homogeneous
transformation matrix (4×4).
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pinocchio as pin

from .robot_model import (
    load_robot_model,
    get_end_effector_frame_id,
)

# Default end-effector frame name for this module.
_DEFAULT_FRAME = "gripper_tcp"

def compute_fk(
    model: pin.Model,
    q: np.ndarray,
    frame_name: str | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute forward kinematics and return the end-effector pose.

    Args:
        model:      Pinocchio model returned by :func:`load_robot_model`.
        q:          Joint position vector, shape (nq,), one value per joint.
                    A zero vector represents the robot's zero configuration.
        frame_name: Name of the frame whose pose is to be computed,
                    i.e. ``gripper_tcp``.

    Returns:
        Tuple (position, rotation, homogeneous):

        - **position** (*(3,)*) — x, y, z of the frame origin in the world frame (meters).
        - **rotation** (*(3, 3)*) — Rotation matrix from world to the frame R_{world}^{frame}.
        - **homogeneous** (*(4, 4)*) — SE(3) homogeneous transform matrix from world to the frame.
    """
    data = model.createData()

    if q.shape != (model.nq,):
        raise ValueError(
            f"q must have shape ({model.nq},), got {q.shape}"
        )

    # Run forward kinematics: populate data.oMi (joint poses) and data.oMf (frame poses).
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)

    if frame_name is None:
        frame_name = _DEFAULT_FRAME

    frame_id = model.getFrameId(frame_name)
    oMf = data.oMf[frame_id]

    return (
        oMf.translation.copy(),
        oMf.rotation.copy(),
        oMf.homogeneous.copy(),
    )


def joint_to_pose(
    q: np.ndarray,
    frame_name: str | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert joint angles to end-effector position and Euler angles (XYZ).

    Args:
        q:          Joint position vector (nq,).
        frame_name: Frame to query (default: ``gripper_tcp``).

    Returns:
        ``(position, euler_xyz)``
        where ``euler_xyz`` is ``[roll, pitch, yaw]`` in radians.
    """
    model = load_robot_model()
    pos, rot, _ = compute_fk(model, q, frame_name=frame_name)
    euler_xyz = pin.rpy.matrixToRpy(rot)
    return pos, euler_xyz


