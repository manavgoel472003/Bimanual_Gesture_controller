"""Mechanical energy computation module.

Provides interfaces for computing the robot's kinetic energy, potential energy,
and total mechanical energy.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pinocchio as pin

from .robot_model import load_dynamics_model, create_data
from .inertia import _check_q_shape, _check_v_shape


def compute_kinetic_energy(
    model: Optional[pin.Model] = None,
    q: Optional[np.ndarray] = None,
    v: Optional[np.ndarray] = None,
    data: Optional[pin.Data] = None,
) -> float:
    """Compute the kinetic energy of the robot at the current configuration.

    \\[
        T(q, \\dot{q}) = \\frac{1}{2} \\dot{q}^T M(q) \\dot{q}
    \\]

    Args:
        model: Dynamics model. If None, loaded automatically.
        q:     Joint position vector, shape=(nq,). If None, uses zero configuration.
        v:     Joint velocity vector, shape=(nv,). If None, uses zero velocity.
        data:  Pinocchio data object. If None, created automatically.

    Returns:
        Kinetic energy (scalar) in joules (J).
    """
    if model is None:
        model = load_dynamics_model()
    if data is None:
        data = create_data(model)
    if q is None:
        q = pin.neutral(model)
    if v is None:
        v = np.zeros(model.nv)

    _check_q_shape(model, q, "compute_kinetic_energy")
    _check_v_shape(model, v, "compute_kinetic_energy")

    pin.computeKineticEnergy(model, data, q, v)
    return float(data.kinetic_energy)


def compute_potential_energy(
    model: Optional[pin.Model] = None,
    q: Optional[np.ndarray] = None,
    data: Optional[pin.Data] = None,
) -> float:
    """Compute the potential energy of the robot at the current configuration.

    \\[
        U(q) = - \\sum_i m_i \\mathbf{g}^T \\mathbf{p}_i(q)
    \\]

    where \\(\\mathbf{p}_i(q)\\) is the position of the i-th link's center of mass
    along the gravity direction. The zero potential energy reference is defined
    at the CoM height when all joints are at the zero configuration.

    Args:
        model: Dynamics model. If None, loaded automatically.
        q:     Joint position vector, shape=(nq,). If None, uses zero configuration.
        data:  Pinocchio data object. If None, created automatically.

    Returns:
        Potential energy (scalar) in joules (J).
        Lower along the gravity direction means smaller potential energy.
    """
    if model is None:
        model = load_dynamics_model()
    if data is None:
        data = create_data(model)
    if q is None:
        q = pin.neutral(model)

    _check_q_shape(model, q, "compute_potential_energy")

    pin.computePotentialEnergy(model, data, q)
    return float(data.potential_energy)


def compute_total_energy(
    model: Optional[pin.Model] = None,
    q: Optional[np.ndarray] = None,
    v: Optional[np.ndarray] = None,
    data: Optional[pin.Data] = None,
) -> float:
    """Compute the total mechanical energy of the robot at the current configuration.

    \\[
        E = T + U = \\frac{1}{2} \\dot{q}^T M(q) \\dot{q} + U(q)
    \\]

    Args:
        model: Dynamics model. If None, loaded automatically.
        q:     Joint position vector, shape=(nq,). If None, uses zero configuration.
        v:     Joint velocity vector, shape=(nv,). If None, uses zero velocity.
        data:  Pinocchio data object. If None, created automatically.

    Returns:
        Total mechanical energy (scalar) in joules (J).
    """
    T = compute_kinetic_energy(model, q, v, data)
    U = compute_potential_energy(model, q, data)
    return T + U
