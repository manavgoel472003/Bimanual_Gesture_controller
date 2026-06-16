"""reBot-DevArm robot model loading module.

This module is responsible for loading the Pinocchio rigid body model from a URDF file
and provides joint information query utilities.
Robot configuration: 6 revolute joints (joint1–joint6) + 1 fixed end joint (end_joint).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pinocchio as pin


# --------------------------------------------------------------------------- #
# Path utilities
# --------------------------------------------------------------------------- #

def _get_default_urdf_path() -> str:
    """Return the absolute path to the built-in reBot-DevArm URDF file, ensuring the package name symlink exists."""
    base = Path(__file__).resolve().parents[2] / "urdf"
    urdf_pkg_in_urdf = "reBot-DevArm_description_fixend"
    link_path = base / urdf_pkg_in_urdf
    real_path = base / "reBot-DevArm_fixend_description"
    if not link_path.exists() and real_path.exists():
        os.symlink(real_path.name, str(link_path))
    return str(base / "reBot-DevArm_fixend_description" / "urdf" / "reBot-DevArm_fixend.urdf")


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #

def load_robot_model(
    urdf_path: str | None = None,
) -> pin.Model:
    """Build a Pinocchio model from the reBot-DevArm URDF.

    Args:
        urdf_path: Absolute or relative path to the URDF file.
                   Defaults to the built-in URDF file.

    Returns:
        pin.Model with 6 revolute joints (nq=6, nv=6).
        The fixed ``end_joint`` is treated as an operational-space frame
        and does not occupy configuration variables.
    """
    if urdf_path is None:
        urdf_path = _get_default_urdf_path()

    # Relative paths are resolved relative to the current working directory.
    if not os.path.isabs(urdf_path):
        urdf_path = str(Path.cwd() / urdf_path)

    model = pin.buildModelFromUrdf(urdf_path)
    return model


# --------------------------------------------------------------------------- #
# Query utilities
# --------------------------------------------------------------------------- #

def get_joint_names(model: pin.Model) -> List[str]:
    """Return the list of names of all non-fixed joints (skipping ``universe``)."""
    return [
        name
        for name, jtype in zip(model.names[1:], model.joints[1:])
        if jtype.idx_q >= 0  # idx_q < 0 indicates a fixed joint
    ]


def get_joint_limits(model: pin.Model) -> List[Tuple[float, float]]:
    """Return the position limits (lower, upper) for each non-fixed joint.

    Continuous revolute joints with no limit defined in the URDF return ``(-inf, inf)``.
    """
    limits = []
    for joint in model.joints[1:]:
        if joint.idx_q < 0 or joint.nq <= 0:
            continue
        idx_q = joint.idx_q
        lo = float(model.lowerPositionLimit[idx_q])
        hi = float(model.upperPositionLimit[idx_q])
        limits.append((lo, hi))
    return limits


def get_frame_id(model: pin.Model, frame_name: str) -> int:
    """Return the index of the frame with the given name."""
    return model.getFrameId(frame_name)


def get_end_effector_frame_id(model: pin.Model) -> int:
    """Return the index of the end-effector operational frame ``gripper_tcp``."""
    return model.getFrameId("gripper_tcp")


def get_all_frame_names(model: pin.Model) -> List[str]:
    """Return the names of all registered frames in the model."""
    return [f.name for f in model.frames]
