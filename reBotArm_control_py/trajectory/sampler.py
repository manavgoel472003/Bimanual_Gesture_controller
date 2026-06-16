"""reBot-DevArm trajectory sampling module.

Provides SE(3) geodesic interpolation, discrete sampling with three time profiles,
and outputs Cartesian trajectory points.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import List

import numpy as np
import pinocchio as pin


class TrajProfile(enum.Enum):
    LINEAR = "linear"
    MIN_JERK = "min_jerk"
    TRAPEZOID = "trapezoid"


@dataclass
class TrajPlanParams:
    dt: float = 0.02
    profile: TrajProfile = TrajProfile.MIN_JERK
    accel_ratio: float = 0.25


@dataclass
class CartesianPoint:
    time: float
    pose: pin.SE3


@dataclass
class CartesianTrajectory:
    points_: List[CartesianPoint] = field(default_factory=list)

    def add_point(self, t: float, pose: pin.SE3) -> None:
        self.points_.append(CartesianPoint(t, pose))

    def duration(self) -> float:
        return self.points_[-1].time if self.points_ else 0.0

    def points(self) -> List[CartesianPoint]:
        return self.points_


@dataclass
class CartesianTrajectoryResult:
    trajectory: CartesianTrajectory
    n_points: int


def _apply_profile(t: float, profile: TrajProfile, accel_ratio: float) -> float:
    """Map normalized time t∈[0,1] through the time profile to s∈[0,1]."""
    t = max(0.0, min(1.0, t))
    if profile == TrajProfile.LINEAR:
        return t
    if profile == TrajProfile.MIN_JERK:
        t2 = t * t
        t3 = t2 * t
        t4 = t3 * t
        t5 = t4 * t
        return 10.0 * t3 - 15.0 * t4 + 6.0 * t5
    if profile == TrajProfile.TRAPEZOID:
        ta = max(0.01, min(0.49, accel_ratio))
        vm = 2.0 / (1.0 - ta)
        if t <= ta:
            return 0.5 * vm / ta * t * t
        if t <= 1.0 - ta:
            return 0.5 * vm * ta + vm * (t - ta)
        dt = 1.0 - t
        return 1.0 - 0.5 * vm / ta * dt * dt
    return t


def _se3_interpolate(a, b, s) -> pin.SE3:
    """SE(3) geodesic interpolation: s∈[0,1] from a to b. Accepts SE3 objects or (4,4) ndarrays."""
    if isinstance(a, np.ndarray):
        a = pin.SE3(a)
    if isinstance(b, np.ndarray):
        b = pin.SE3(b)
    return a * pin.exp6(pin.log6(a.inverse() * b) * s)


def plan_cartesian_geodesic_trajectory(
    start_pose: pin.SE3,
    end_pose: pin.SE3,
    duration: float,
    params: TrajPlanParams | None = None,
) -> CartesianTrajectoryResult:
    """Sample a SE(3) geodesic path.

    Args:
        start_pose: Starting pose.
        end_pose:   Ending pose.
        duration:   Total duration (seconds), must be > 0.
        params:     Sampling parameters (default :class:`TrajPlanParams`).

    Returns:
        :class:`CartesianTrajectoryResult`.
    """
    if duration <= 0.0:
        raise ValueError("duration must be > 0")
    if params is None:
        params = TrajPlanParams()

    traj = CartesianTrajectory()
    n = max(2, int(np.ceil(duration / params.dt)) + 1)
    dt = duration / (n - 1)

    for i in range(n):
        t = i * dt
        s = _apply_profile(t / duration, params.profile, params.accel_ratio)
        traj.add_point(t, _se3_interpolate(start_pose, end_pose, s))

    return CartesianTrajectoryResult(trajectory=traj, n_points=n)
