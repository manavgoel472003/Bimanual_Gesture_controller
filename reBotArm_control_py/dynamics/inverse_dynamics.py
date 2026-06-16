"""Inverse dynamics module.

Given joint positions, velocities, and accelerations, compute the required joint torques \\(\\tau\\):

\\[
    \\tau = M(q) \\ddot{q} + C(q, \\dot{q}) \\dot{q} + g(q) + J^T f_{ext}
\\]

Uses the RNEA (Recursive Newton-Euler Algorithm) with O(n) time complexity.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pinocchio as pin

from .robot_model import load_dynamics_model, create_data
from .inertia import _check_q_shape, _check_v_shape


def compute_inverse_dynamics(
    model: Optional[pin.Model] = None,
    q: Optional[np.ndarray] = None,
    v: Optional[np.ndarray] = None,
    a: Optional[np.ndarray] = None,
    fext: Optional[list[pin.Force]] = None,
    data: Optional[pin.Data] = None,
) -> np.ndarray:
    """Compute inverse dynamics: given motion, solve for torques.

    \\[
        \\tau = M(q) \\ddot{q} + C(q, \\dot{q}) \\dot{q} + g(q)
    \\]

    Uses the RNEA (Recursive Newton-Euler Algorithm), which directly accumulates
    inertial and external forces of each rigid body in O(n) time.

    Args:
        model: Dynamics model. If None, loaded automatically.
        q:     Joint position vector, shape=(nq,). If None, uses zero configuration.
        v:     Joint velocity vector, shape=(nv,). If None, uses zero velocity.
        a:     Joint acceleration vector, shape=(nv,). If None, uses zero acceleration.
        fext:  List of external forces at each joint, length model.njoints.
               ``fext[i]`` acts in the local frame of joint i.
               If None, no external forces are applied.
        data:  Pinocchio data object. If None, created automatically.

    Returns:
        Joint torque vector \\(\\tau\\) of shape (nv,) in N·m.

    Example:
        .. code-block:: python

            from reBotArm_control_py.dynamics import compute_inverse_dynamics

            q = robot.get_joint_positions()
            v = robot.get_joint_velocities()
            a = np.zeros(6)  # zero acceleration = gravity equilibrium torques

            tau_gravity_balance = compute_inverse_dynamics(q, v, a)
    """
    if model is None:
        model = load_dynamics_model()
    if data is None:
        data = create_data(model)
    if q is None:
        q = pin.neutral(model)
    if v is None:
        v = np.zeros(model.nv)
    if a is None:
        a = np.zeros(model.nv)

    _check_q_shape(model, q, "compute_inverse_dynamics")
    _check_v_shape(model, v, "compute_inverse_dynamics")
    _check_acc_shape(model, a, "compute_inverse_dynamics")

    if fext is None:
        fext = [pin.Force.Zero() for _ in range(model.njoints)]

    pin.rnea(model, data, q, v, a, fext)
    return data.tau.copy()


def compute_generalized_gravity(
    model: Optional[pin.Model] = None,
    q: Optional[np.ndarray] = None,
    data: Optional[pin.Data] = None,
) -> np.ndarray:
    """Compute the generalized gravity vector \\(g(q)\\).

    This is the equilibrium torque produced by the gravity field at the current
    joint configuration. Essentially equivalent to ``compute_inverse_dynamics(q, 0, 0)``,
    but uses a dedicated algorithm without computing the full RNEA.

    Args:
        model: Dynamics model. If None, loaded automatically.
        q:     Joint position vector, shape=(nq,). If None, uses zero configuration.
        data:  Pinocchio data object. If None, created automatically.

    Returns:
        Gravity compensation torque vector of shape (nv,) in N·m.

    Example:
        .. code-block:: python

            from reBotArm_control_py.dynamics import compute_generalized_gravity

            q = robot.get_joint_positions()
            tau_g = compute_generalized_gravity(q)

            # Gravity compensation control (gravity feedforward only)
            tau_control = tau_g
    """
    if model is None:
        model = load_dynamics_model()
    if data is None:
        data = create_data(model)
    if q is None:
        q = pin.neutral(model)

    _check_q_shape(model, q, "compute_generalized_gravity")

    pin.computeGeneralizedGravity(model, data, q)
    return data.g.copy()


def compute_static_torque(
    model: Optional[pin.Model] = None,
    q: Optional[np.ndarray] = None,
    fext: Optional[list[pin.Force]] = None,
    data: Optional[pin.Data] = None,
) -> np.ndarray:
    """Compute generalized static forces (gravity + external forces).

    \\[
        \\tau_{static} = g(q) - \\sum_i J_i^T(q) f_i^{ext}
    \\]

    Used for static analysis under zero velocity and zero acceleration conditions,
    e.g. joint torques when the end-effector is subject to an external contact force.

    Args:
        model: Dynamics model. If None, loaded automatically.
        q:     Joint position vector, shape=(nq,). If None, uses zero configuration.
        fext:  List of external forces at each joint. If None, no external forces.
        data:  Pinocchio data object. If None, created automatically.

    Returns:
        Static torque vector of shape (nv,) in N·m.
    """
    if model is None:
        model = load_dynamics_model()
    if data is None:
        data = create_data(model)
    if q is None:
        q = pin.neutral(model)

    _check_q_shape(model, q, "compute_static_torque")

    if fext is None:
        fext = [pin.Force.Zero() for _ in range(model.njoints)]

    pin.computeStaticTorque(model, data, q, fext)
    return data.tau.copy()


def _check_acc_shape(model: pin.Model, a: np.ndarray, func_name: str) -> None:
    if a.shape != (model.nv,):
        raise ValueError(
            f"{func_name}: acceleration a must have shape ({model.nv},), got {a.shape}"
        )
