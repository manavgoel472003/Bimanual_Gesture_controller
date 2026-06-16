"""Dynamics robot model module.

Wraps the Pinocchio model and provides dynamics-specific model operation utilities,
including gravity configuration, data caching, and batch Jacobian solvers.

This module shares the same URDF parsing entry point as kinematics.robot_model,
but focuses on model state and parameters required for dynamics computation.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pinocchio as pin

from ..kinematics.robot_model import load_robot_model as _load_kin_model


# --------------------------------------------------------------------------- #
# Default gravitational acceleration constants
# --------------------------------------------------------------------------- #

EARTH_GRAVITY: Tuple[float, float, float] = (0.0, 0.0, -9.81)
"""Standard Earth gravitational acceleration (m/s²), directed along the world -z axis."""

ZERO_GRAVITY: Tuple[float, float, float] = (0.0, 0.0, 0.0)
"""Zero-gravity environment."""

# Global model cache (lazy loading to avoid re-parsing the URDF on every call)
_CACHED_MODEL: Optional[pin.Model] = None


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #

def load_dynamics_model(urdf_path: Optional[str] = None) -> pin.Model:
    """Build the Pinocchio dynamics model for reBot-DevArm.

    Internally calls kinematics.robot_model.load_robot_model, sharing the same URDF.
    The model default gravity is ``(0, 0, -9.81)`` m/s².

    Args:
        urdf_path: URDF file path; defaults to the built-in reBot-DevArm URDF.

    Returns:
        pin.Model: rigid body dynamics model with 6 revolute joints (nq=6, nv=6).
    """
    global _CACHED_MODEL
    if _CACHED_MODEL is not None and urdf_path is None:
        return _CACHED_MODEL
    model = _load_kin_model(urdf_path=urdf_path)
    if urdf_path is None:
        _CACHED_MODEL = model
    return model


def create_data(model: Optional[pin.Model] = None) -> pin.Data:
    """Create a Pinocchio Data object.

    Data stores all dynamics computation results (mass matrix, Coriolis vector, etc.).
    This function must be called to reset data before each dynamics computation.

    Args:
        model: A loaded dynamics model. If None, the default model is loaded automatically.

    Returns:
        pin.Data: data container associated with the model.
    """
    if model is None:
        model = load_dynamics_model()
    return model.createData()


# --------------------------------------------------------------------------- #
# Gravity configuration
# --------------------------------------------------------------------------- #

def get_default_gravity() -> np.ndarray:
    """Return the default Earth gravity vector (3D numpy array).

    Returns:
        ndarray of shape (3,), units m/s².
        Default value: [0, 0, -9.81].
    """
    return np.array(EARTH_GRAVITY)


def set_gravity(
    model: pin.Model,
    gravity: Tuple[float, float, float] | np.ndarray,
) -> None:
    """Set the gravitational acceleration vector for the model.

    The gravity vector is written directly into ``model.gravity``,
    affecting all subsequent dynamics computations.

    Args:
        model:   Target dynamics model.
        gravity: 3D gravity vector (gx, gy, gz) in m/s².
                 Common presets:

                 - ``(0, 0, -9.81)`` — Earth (default)
                 - ``(0, 0, -1.62)`` — Moon
                 - ``(0, 0,  0  )`` — zero gravity

    Example:
        .. code-block:: python

            import pinocchio as pin
            from reBotArm_control_py.dynamics import load_dynamics_model, set_gravity

            model = load_dynamics_model()
            set_gravity(model, (0, 0, -9.81))   # Earth gravity
            set_gravity(model, (0, 0, -1.62))   # Lunar gravity
    """
    if isinstance(gravity, (tuple, list)):
        gravity = np.array(gravity, dtype=float)
    model.gravity = pin.Motion(gravity)


def get_gravity(model: pin.Model) -> np.ndarray:
    """Get the current gravitational acceleration vector of the model.

    Args:
        model: Dynamics model.

    Returns:
        ndarray of shape (3,), units m/s².
    """
    g = model.gravity
    return np.array([g.linear.x, g.linear.y, g.linear.z])


# --------------------------------------------------------------------------- #
# Zero / neutral configuration utilities
# --------------------------------------------------------------------------- #

def neutral_configuration(model: Optional[pin.Model] = None) -> np.ndarray:
    """Return the robot's zero-position joint angle vector.

    Args:
        model: Dynamics model. If None, loaded automatically.

    Returns:
        ndarray of shape (nq,), all-zero vector.
    """
    if model is None:
        model = load_dynamics_model()
    return pin.neutral(model)


def random_configuration(
    model: Optional[pin.Model] = None,
) -> np.ndarray:
    """Return a random joint angle vector (uniformly sampled within joint limits).

    Args:
        model: Dynamics model. If None, loaded automatically.

    Returns:
        ndarray of shape (nq,).
    """
    if model is None:
        model = load_dynamics_model()
    return pin.randomConfiguration(model)
