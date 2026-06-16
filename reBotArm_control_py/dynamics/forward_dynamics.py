"""Forward dynamics module.

Given joint torques, compute joint accelerations \\(\\ddot{q}\\):

\\[
    \\ddot{q} = M^{-1}(q) \\left( \\tau - nle(q, \\dot{q}) \\right)
\\]

Uses the ABA (Articulated Body Algorithm) to compute joint accelerations
directly in O(n) time complexity, without inverting the mass matrix.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pinocchio as pin

from .robot_model import load_dynamics_model, create_data
from .inertia import _check_q_shape, _check_v_shape


def compute_forward_dynamics(
    model: Optional[pin.Model] = None,
    q: Optional[np.ndarray] = None,
    v: Optional[np.ndarray] = None,
    tau: Optional[np.ndarray] = None,
    data: Optional[pin.Data] = None,
) -> np.ndarray:
    """Compute forward dynamics: given torques, solve for joint accelerations.

    Uses the ABA (Articulated Body Algorithm) to directly output \\(\\ddot{q}\\).
    No explicit mass matrix inversion required; numerically stable.

    Args:
        model: Dynamics model. If None, loaded automatically.
        q:     Joint position vector, shape=(nq,). If None, uses zero configuration.
        v:     Joint velocity vector, shape=(nv,). If None, uses zero velocity.
        tau:   Joint torque vector, shape=(nv,). If None, uses zero torques.
        data:  Pinocchio data object. If None, created automatically.

    Returns:
        Joint acceleration vector \\(\\ddot{q}\\) of shape (nv,) in rad/s².
    """
    if model is None:
        model = load_dynamics_model()
    if data is None:
        data = create_data(model)
    if q is None:
        q = pin.neutral(model)
    if v is None:
        v = np.zeros(model.nv)
    if tau is None:
        tau = np.zeros(model.nv)

    _check_q_shape(model, q, "compute_forward_dynamics")
    _check_v_shape(model, v, "compute_forward_dynamics")
    _check_tau_shape(model, tau, "compute_forward_dynamics")

    pin.aba(model, data, q, v, tau)
    return data.ddq.copy()


def forward_dynamics_from_nle(
    model: Optional[pin.Model] = None,
    q: Optional[np.ndarray] = None,
    v: Optional[np.ndarray] = None,
    tau: Optional[np.ndarray] = None,
    data: Optional[pin.Data] = None,
) -> np.ndarray:
    """Compute forward dynamics via explicit mass matrix inversion.

    Equivalent to:
    \\[
        \\ddot{q} = M^{-1}(q) (\\tau - nle(q, \\dot{q}))
    \\]

    Produces the same result as :func:`compute_forward_dynamics`, but implemented
    via matrix inversion. Suitable when the mass matrix is also needed (see example).

    Args:
        model: Dynamics model. If None, loaded automatically.
        q:     Joint position vector, shape=(nq,). If None, uses zero configuration.
        v:     Joint velocity vector, shape=(nv,). If None, uses zero velocity.
        tau:   Joint torque vector, shape=(nv,). If None, uses zero torques.
        data:  Pinocchio data object. If None, created automatically.

    Returns:
        Joint acceleration vector \\(\\ddot{q}\\) of shape (nv,) in rad/s².

    Example:
        .. code-block:: python

            from reBotArm_control_py.dynamics import compute_all_terms

            M, _, nle = compute_all_terms(q, v)

            # Impedance control: desired_acc = M^{-1}(τ_des - nle)
            tau_des = np.array([0.0, 0.0, -5.0, 0.0, 0.0, 0.0])
            qddot = np.linalg.solve(M, tau_des - nle)
    """
    if model is None:
        model = load_dynamics_model()
    if data is None:
        data = create_data(model)
    if q is None:
        q = pin.neutral(model)
    if v is None:
        v = np.zeros(model.nv)
    if tau is None:
        tau = np.zeros(model.nv)

    _check_q_shape(model, q, "forward_dynamics_from_nle")
    _check_v_shape(model, v, "forward_dynamics_from_nle")
    _check_tau_shape(model, tau, "forward_dynamics_from_nle")

    pin.computeAllTerms(model, data, q, v)
    M = data.M
    nle = data.nle
    return np.linalg.solve(M, tau - nle)


def _check_tau_shape(model: pin.Model, tau: np.ndarray, func_name: str) -> None:
    if tau.shape != (model.nv,):
        raise ValueError(
            f"{func_name}: tau must have shape ({model.nv},), got {tau.shape}"
        )
