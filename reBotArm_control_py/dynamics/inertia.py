"""Inertia matrix and nonlinear force vector module.

Wraps the core Pinocchio dynamics quantities:

- **M(q)** — joint-space mass matrix (positive definite, symmetric)
- **C(q, q̇)** — Coriolis and centrifugal force matrix, satisfying \\(\\dot{M} - 2C\\) skew-symmetric
- **g(q)** — gravity term vector
- **nle(q, q̇)** — nonlinear term vector (= C·q̇ + g)

Also includes ``compute_all_terms`` to compute all quantities in a single call.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pinocchio as pin

from .robot_model import load_dynamics_model, create_data


# --------------------------------------------------------------------------- #
# Mass matrix M(q)
# --------------------------------------------------------------------------- #

def compute_mass_matrix(
    model: Optional[pin.Model] = None,
    q: np.ndarray | None = None,
    data: Optional[pin.Data] = None,
) -> np.ndarray:
    """Compute the joint-space mass matrix \\(M(q)\\).

    \\[
        M(q) \\ddot{q} + nle(q, \\dot{q}) = \\tau
    \\]

    Uses the CRBA (Composite Rigid Body Algorithm),
    with time complexity O(n²) where n=nv is the number of degrees of freedom.

    Args:
        model: Dynamics model. If None, loaded automatically.
        q:     Joint position vector, shape=(nq,). If None, uses zero configuration.
        data:  Pinocchio data object. If None, created automatically.

    Returns:
        Mass matrix \\(M\\) of shape (nv, nv), positive definite and symmetric.
        nv is the joint velocity dimension (6 for a 6-axis robot).
    """
    if model is None:
        model = load_dynamics_model()
    if data is None:
        data = create_data(model)
    if q is None:
        q = pin.neutral(model)

    _check_q_shape(model, q, "compute_mass_matrix")
    pin.crba(model, data, q)
    return data.M.copy()


# --------------------------------------------------------------------------- #
# Coriolis matrix C(q, q̇)
# --------------------------------------------------------------------------- #

def compute_coriolis_matrix(
    model: Optional[pin.Model] = None,
    q: Optional[np.ndarray] = None,
    v: Optional[np.ndarray] = None,
    data: Optional[pin.Data] = None,
) -> np.ndarray:
    """Compute the Coriolis and centrifugal force matrix \\(C(q, \\dot{q})\\).

    Satisfies \\(c(q, \\dot{q}) = C(q, \\dot{q}) \\dot{q}\\),
    and the matrix \\(\\dot{M} - 2C\\) is skew-symmetric (useful for numerical verification).

    Args:
        model: Dynamics model. If None, loaded automatically.
        q:     Joint position vector, shape=(nq,). If None, uses zero configuration.
        v:     Joint velocity vector, shape=(nv,). If None, uses zero velocity.
        data:  Pinocchio data object. If None, created automatically.

    Returns:
        Coriolis matrix \\(C\\) of shape (nv, nv).
    """
    if model is None:
        model = load_dynamics_model()
    if data is None:
        data = create_data(model)
    if q is None:
        q = pin.neutral(model)
    if v is None:
        v = np.zeros(model.nv)

    _check_q_shape(model, q, "compute_coriolis_matrix")
    _check_v_shape(model, v, "compute_coriolis_matrix")

    pin.computeCoriolisMatrix(model, data, q, v)
    return data.C.copy()


# --------------------------------------------------------------------------- #
# Gravity term g(q)
# --------------------------------------------------------------------------- #

def compute_gravity_vector(
    model: Optional[pin.Model] = None,
    q: Optional[np.ndarray] = None,
    data: Optional[pin.Data] = None,
) -> np.ndarray:
    """Compute the gravity term vector \\(g(q)\\).

    \\[
        g_i(q) = \\frac{\\partial U}{\\partial q_i}
    \\]
    where U is the potential energy. The result is in units of N·m (joint torque).

    Args:
        model: Dynamics model. If None, loaded automatically.
        q:     Joint position vector, shape=(nq,). If None, uses zero configuration.
        data:  Pinocchio data object. If None, created automatically.

    Returns:
        Gravity term vector \\(g\\) of shape (nv,) in N·m.
    """
    if model is None:
        model = load_dynamics_model()
    if data is None:
        data = create_data(model)
    if q is None:
        q = pin.neutral(model)

    _check_q_shape(model, q, "compute_gravity_vector")

    pin.computeGeneralizedGravity(model, data, q)
    return data.g.copy()


# --------------------------------------------------------------------------- #
# Nonlinear term nle(q, q̇) = C·q̇ + g
# --------------------------------------------------------------------------- #

def compute_nle(
    model: Optional[pin.Model] = None,
    q: Optional[np.ndarray] = None,
    v: Optional[np.ndarray] = None,
    data: Optional[pin.Data] = None,
) -> np.ndarray:
    """Compute the nonlinear term vector \\(nle(q, \\dot{q}) = C(q, \\dot{q})\\dot{q} + g(q)\\).

    Also known as the "bias force"; it is the special case of full inverse dynamics when q̈=0:

    .. code-block:: python

        nle = pin.rnea(model, data, q, v, np.zeros(nv))
        # equivalent to
        nle = compute_nle(model, q, v)

    Args:
        model: Dynamics model. If None, loaded automatically.
        q:     Joint position vector, shape=(nq,). If None, uses zero configuration.
        v:     Joint velocity vector, shape=(nv,). If None, uses zero velocity.
        data:  Pinocchio data object. If None, created automatically.

    Returns:
        Nonlinear term vector of shape (nv,) in N·m.
    """
    if model is None:
        model = load_dynamics_model()
    if data is None:
        data = create_data(model)
    if q is None:
        q = pin.neutral(model)
    if v is None:
        v = np.zeros(model.nv)

    _check_q_shape(model, q, "compute_nle")
    _check_v_shape(model, v, "compute_nle")

    pin.nonLinearEffects(model, data, q, v)
    return data.nle.copy()


# --------------------------------------------------------------------------- #
# Compute all terms in a single call
# --------------------------------------------------------------------------- #

def compute_all_terms(
    model: Optional[pin.Model] = None,
    q: Optional[np.ndarray] = None,
    v: Optional[np.ndarray] = None,
    data: Optional[pin.Data] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute mass matrix, Coriolis matrix, and gravity vector in a single call.

    This is the most efficient way to obtain (M, C, g) simultaneously, reusing
    many intermediate results. Typically 3-5x faster than calling three
    individual functions sequentially.

    Args:
        model: Dynamics model. If None, loaded automatically.
        q:     Joint position vector, shape=(nq,). If None, uses zero configuration.
        v:     Joint velocity vector, shape=(nv,). If None, uses zero velocity.
        data:  Pinocchio data object. If None, created automatically.

    Returns:
        Tuple (M, C, g):

        - **M** — shape=(nv, nv), mass matrix
        - **C** — shape=(nv, nv), Coriolis matrix
        - **g** — shape=(nv,), gravity term vector

    Example:
        .. code-block:: python

            from reBotArm_control_py.dynamics import compute_all_terms

            q = robot.get_joint_positions()
            v = robot.get_joint_velocities()

            M, C, g = compute_all_terms(q=q, v=v)

            # Full inverse dynamics equation: M·q̈ + C·v + g = τ
            tau = M @ qddot_desired + C @ v + g
    """
    if model is None:
        model = load_dynamics_model()
    if data is None:
        data = create_data(model)
    if q is None:
        q = pin.neutral(model)
    if v is None:
        v = np.zeros(model.nv)

    _check_q_shape(model, q, "compute_all_terms")
    _check_v_shape(model, v, "compute_all_terms")

    pin.computeAllTerms(model, data, q, v)
    return data.M.copy(), data.C.copy(), data.g.copy()


# --------------------------------------------------------------------------- #
# Internal utilities
# --------------------------------------------------------------------------- #

def _check_q_shape(model: pin.Model, q: np.ndarray, func_name: str) -> None:
    if q.shape != (model.nq,):
        raise ValueError(
            f"{func_name}: q must have shape ({model.nq},), got {q.shape}"
        )


def _check_v_shape(model: pin.Model, v: np.ndarray, func_name: str) -> None:
    if v.shape != (model.nv,):
        raise ValueError(
            f"{func_name}: v must have shape ({model.nv},), got {v.shape}"
        )
