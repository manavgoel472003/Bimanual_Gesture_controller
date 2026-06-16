"""Dynamics first-order derivatives (sensitivity analysis) module.

Provides Jacobian matrices of various dynamics quantities with respect to joint state \\((q, \\dot{q})\\):

- \\(\\frac{\\partial M}{\\partial q_j}\\) — partial derivative of the mass matrix w.r.t. joint position
- \\(\\frac{\\partial nle}{\\partial q}, \\frac{\\partial nle}{\\partial \\dot{q}}\\) — partial derivatives of the nonlinear term
- \\(\\frac{\\partial \\tau}{\\partial q}, \\frac{\\partial \\tau}{\\partial \\dot{q}}, \\frac{\\partial \\tau}{\\partial \\ddot{q}}\\) — partial derivatives of the RNEA output
- \\(\\frac{\\partial g}{\\partial q}\\) — partial derivative of the gravity term (Hessian information)

These derivatives are widely used in:
- Analytical differentiation / gradient computation for optimal control (OCP)
- State Jacobians for Extended Kalman Filters (EKF)
- Gain scheduling and adaptive control
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pinocchio as pin

from .robot_model import load_dynamics_model, create_data
from .inertia import _check_q_shape, _check_v_shape


# --------------------------------------------------------------------------- #
# Partial derivative of mass matrix M(q)
# --------------------------------------------------------------------------- #

def compute_mass_matrix_derivatives(
    model: Optional[pin.Model] = None,
    q: Optional[np.ndarray] = None,
    data: Optional[pin.Data] = None,
) -> np.ndarray:
    """Compute partial derivatives of the mass matrix \\(M(q)\\) w.r.t. joint position \\(q\\).

    Returns a 3D array ``dMdq[j]``, where the j-th slice (nv, nv) is
    \\(\\frac{\\partial M}{\\partial q_j}(q)\\).

    Args:
        model: Dynamics model. If None, loaded automatically.
        q:     Joint position vector, shape=(nq,). If None, uses zero configuration.
        data:  Pinocchio data object. If None, created automatically.

    Returns:
        Partial derivative tensor of shape (nq, nv, nv).
    """
    if model is None:
        model = load_dynamics_model()
    if data is None:
        data = create_data(model)
    if q is None:
        q = pin.neutral(model)

    _check_q_shape(model, q, "compute_mass_matrix_derivatives")

    dMdq = np.zeros((model.nq, model.nv, model.nv))
    for j in range(model.nq):
        pin.computeMassMatrixDerivatives(model, data, q, j)
        dMdq[j] = data.dMassdq.copy()

    return dMdq


# --------------------------------------------------------------------------- #
# RNEA partial derivatives (Jacobians of torque w.r.t. q, q̇, q̈)
# --------------------------------------------------------------------------- #

def compute_rnea_derivatives(
    model: Optional[pin.Model] = None,
    q: Optional[np.ndarray] = None,
    v: Optional[np.ndarray] = None,
    a: Optional[np.ndarray] = None,
    data: Optional[pin.Data] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute partial derivatives of the RNEA output \\(\\tau = rnea(q, \\dot{q}, \\ddot{q})\\).

    Returns three Jacobian matrices:
    - \\(\\frac{\\partial \\tau}{\\partial q}\\) — shape=(nv, nq)
    - \\(\\frac{\\partial \\tau}{\\partial \\dot{q}}\\) — shape=(nv, nv)
    - \\(\\frac{\\partial \\tau}{\\partial \\ddot{q}}\\) — shape=(nv, nv), i.e. mass matrix M(q)

    Args:
        model: Dynamics model. If None, loaded automatically.
        q:     Joint position vector, shape=(nq,). If None, uses zero configuration.
        v:     Joint velocity vector, shape=(nv,). If None, uses zero velocity.
        a:     Joint acceleration vector, shape=(nv,). If None, uses zero acceleration.
        data:  Pinocchio data object. If None, created automatically.

    Returns:
        Tuple ``(dTau_dq, dTau_dv, dTau_da)``.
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

    _check_q_shape(model, q, "compute_rnea_derivatives")
    _check_v_shape(model, v, "compute_rnea_derivatives")

    pin.computeRNEADerivatives(model, data, q, v, a)
    return (
        data.dtau_dq.copy(),
        data.dtau_dv.copy(),
        data.dtau_da.copy(),
    )


# --------------------------------------------------------------------------- #
# Partial derivatives of the nonlinear term nle
# --------------------------------------------------------------------------- #

def compute_coriolis_derivatives(
    model: Optional[pin.Model] = None,
    q: Optional[np.ndarray] = None,
    v: Optional[np.ndarray] = None,
    data: Optional[pin.Data] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute partial derivatives of the nonlinear term \\(nle(q, \\dot{q}) = C(q, \\dot{q})\\dot{q} + g(q)\\).

    Returns:
    - \\(\\frac{\\partial nle}{\\partial q}\\) — shape=(nv, nq)
    - \\(\\frac{\\partial nle}{\\partial \\dot{q}}\\) — shape=(nv, nv)

    Args:
        model: Dynamics model. If None, loaded automatically.
        q:     Joint position vector, shape=(nq,). If None, uses zero configuration.
        v:     Joint velocity vector, shape=(nv,). If None, uses zero velocity.
        data:  Pinocchio data object. If None, created automatically.

    Returns:
        Tuple ``(dnle_dq, dnle_dv)``.
    """
    if model is None:
        model = load_dynamics_model()
    if data is None:
        data = create_data(model)
    if q is None:
        q = pin.neutral(model)
    if v is None:
        v = np.zeros(model.nv)

    _check_q_shape(model, q, "compute_coriolis_derivatives")
    _check_v_shape(model, v, "compute_coriolis_derivatives")

    pin.computeRNEADerivatives(model, data, q, v, np.zeros(model.nv))
    return (
        data.dtau_dq.copy(),
        data.dtau_dv.copy(),
    )


# --------------------------------------------------------------------------- #
# Partial derivative of the gravity term g(q)
# --------------------------------------------------------------------------- #

def compute_generalized_gravity_derivatives(
    model: Optional[pin.Model] = None,
    q: Optional[np.ndarray] = None,
    data: Optional[pin.Data] = None,
) -> np.ndarray:
    """Compute the partial derivative of the gravity term \\(g(q)\\) w.r.t. joint position.

    \\[
        \\frac{\\partial g}{\\partial q} \\in \\mathbb{R}^{nv \\times nq}
    \\]

    Also known as the Gravity Hessian.
    Used for second-order approximations in optimal control and linearization of gravity compensation.

    Args:
        model: Dynamics model. If None, loaded automatically.
        q:     Joint position vector, shape=(nq,). If None, uses zero configuration.
        data:  Pinocchio data object. If None, created automatically.

    Returns:
        Gravity partial derivative matrix of shape (nv, nq).
    """
    if model is None:
        model = load_dynamics_model()
    if data is None:
        data = create_data(model)
    if q is None:
        q = pin.neutral(model)

    _check_q_shape(model, q, "compute_generalized_gravity_derivatives")

    pin.computeRNEADerivatives(
        model, data, q,
        np.zeros(model.nv),
        np.zeros(model.nv),
    )
    return data.dtau_dq.copy()
