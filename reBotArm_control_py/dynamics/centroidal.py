"""Centroidal dynamics module.

Provides computation interfaces for centroidal quantities including center-of-mass
position, CoM velocity, and centroidal momentum.

Centroidal momentum describes the most compact representation of the robot's
overall motion (translation + rotation):

\\[
    \\begin{bmatrix} \\mathbf{h}_{lin} \\\\ \\mathbf{h}_{ang} \\end{bmatrix}
    =
    \\begin{bmatrix} m \\dot{c} \\\\ I_c \\omega + c \\times m \\dot{c} \\end{bmatrix}
    = A_c(q, \\dot{q}) \\dot{q}
\\]

where \\(A_c(q, \\dot{q})\\) is the Centroidal Momentum Matrix.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pinocchio as pin

from .robot_model import load_dynamics_model, create_data
from .inertia import _check_q_shape, _check_v_shape


# --------------------------------------------------------------------------- #
# Center of Mass
# --------------------------------------------------------------------------- #

def compute_center_of_mass(
    model: Optional[pin.Model] = None,
    q: Optional[np.ndarray] = None,
    center_zero: bool = False,
    data: Optional[pin.Data] = None,
) -> np.ndarray:
    """Compute the center-of-mass position in the base frame (world frame).

    Args:
        model:       Dynamics model. If None, loaded automatically.
        q:           Joint position vector, shape=(nq,). If None, uses zero configuration.
        center_zero: If True, return position relative to the base frame origin.
                     If False, return global absolute coordinates.
        data:        Pinocchio data object. If None, created automatically.

    Returns:
        CoM position vector of shape (3,) in meters.
    """
    if model is None:
        model = load_dynamics_model()
    if data is None:
        data = create_data(model)
    if q is None:
        q = pin.neutral(model)

    _check_q_shape(model, q, "compute_center_of_mass")

    if center_zero:
        pin.centerOfMass(model, data, q, False)
    else:
        pin.centerOfMass(model, data, q)

    return data.com[0].copy()


def compute_com_velocity(
    model: Optional[pin.Model] = None,
    q: Optional[np.ndarray] = None,
    v: Optional[np.ndarray] = None,
    data: Optional[pin.Data] = None,
) -> np.ndarray:
    """Compute the center-of-mass velocity.

    \\[
        \\dot{c} = \\frac{\\partial com(q)}{\\partial q} \\dot{q}
    \\]

    Args:
        model: Dynamics model. If None, loaded automatically.
        q:     Joint position vector, shape=(nq,). If None, uses zero configuration.
        v:     Joint velocity vector, shape=(nv,). If None, uses zero velocity.
        data:  Pinocchio data object. If None, created automatically.

    Returns:
        CoM velocity vector of shape (3,) in m/s.
    """
    if model is None:
        model = load_dynamics_model()
    if data is None:
        data = create_data(model)
    if q is None:
        q = pin.neutral(model)
    if v is None:
        v = np.zeros(model.nv)

    _check_q_shape(model, q, "compute_com_velocity")
    _check_v_shape(model, v, "compute_com_velocity")

    pin.computeCentroidalVelocities(model, data, q, v)
    return data.vcom[0].copy()


# --------------------------------------------------------------------------- #
# Centroidal Momentum
# --------------------------------------------------------------------------- #

def compute_centroidal_momentum(
    model: Optional[pin.Model] = None,
    q: Optional[np.ndarray] = None,
    v: Optional[np.ndarray] = None,
    data: Optional[pin.Data] = None,
) -> np.ndarray:
    """Compute the centroidal momentum vector (linear momentum + angular momentum).

    \\[
        h = \\begin{bmatrix} h_{lin} \\\\ h_{ang} \\end{bmatrix}
          = \\begin{bmatrix} m \\dot{c} \\\\ A_c(q, \\dot{q}) \\dot{q} \\end{bmatrix}
    \\]

    Args:
        model: Dynamics model. If None, loaded automatically.
        q:     Joint position vector, shape=(nq,). If None, uses zero configuration.
        v:     Joint velocity vector, shape=(nv,). If None, uses zero velocity.
        data:  Pinocchio data object. If None, created automatically.

    Returns:
        Momentum vector of shape (6,):
        - First 3 components are linear momentum \\(h_{lin} = m \\dot{c}\\) (units: kg·m/s)
        - Last 3 components are angular momentum \\(h_{ang}\\) (units: kg·m²/s)
    """
    if model is None:
        model = load_dynamics_model()
    if data is None:
        data = create_data(model)
    if q is None:
        q = pin.neutral(model)
    if v is None:
        v = np.zeros(model.nv)

    _check_q_shape(model, q, "compute_centroidal_momentum")
    _check_v_shape(model, v, "compute_centroidal_momentum")

    pin.ccrba(model, data, q, v)
    return data.hg.vector.copy()


# --------------------------------------------------------------------------- #
# Centroidal Momentum Matrix
# --------------------------------------------------------------------------- #

def compute_centroidal_matrix(
    model: Optional[pin.Model] = None,
    q: Optional[np.ndarray] = None,
    v: Optional[np.ndarray] = None,
    data: Optional[pin.Data] = None,
) -> np.ndarray:
    """Compute the Centroidal Momentum Matrix \\(A_c(q, \\dot{q})\\).

    \\[
        h = A_c(q, \\dot{q}) \\dot{q}
    \\]

    \\(A_c\\) is a 6×nv matrix that maps joint velocities to centroidal momentum.
    It is split into two parts:

    - \\(A_c = \\begin{bmatrix} A_{lin} \\\\ A_{ang} \\end{bmatrix}\\)
    - \\(A_{lin} = m J_{com}(q)\\) (linear momentum part)
    - \\(A_{ang}\\) (angular momentum part)

    Args:
        model: Dynamics model. If None, loaded automatically.
        q:     Joint position vector, shape=(nq,). If None, uses zero configuration.
        v:     Joint velocity vector, shape=(nv,). If None, uses zero velocity.
        data:  Pinocchio data object. If None, created automatically.

    Returns:
        Centroidal Momentum Matrix \\(A_c\\) of shape (6, nv).
    """
    if model is None:
        model = load_dynamics_model()
    if data is None:
        data = create_data(model)
    if q is None:
        q = pin.neutral(model)
    if v is None:
        v = np.zeros(model.nv)

    _check_q_shape(model, q, "compute_centroidal_matrix")
    _check_v_shape(model, v, "compute_centroidal_matrix")

    pin.ccrba(model, data, q, v)
    return data.Ag.copy()
