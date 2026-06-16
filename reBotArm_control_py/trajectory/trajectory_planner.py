"""reBot-DevArm unified trajectory planning entry point.

Combines the sampler and CLIK tracker to provide joint-space trajectory
planning and statistics interfaces.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import pinocchio as pin

from .clik_tracker import (
    IKParams,
    JointTrajectoryPoint,
    track_trajectory,
)
from .sampler import (
    TrajProfile,
    TrajPlanParams,
    CartesianTrajectory,
    CartesianTrajectoryResult,
    plan_cartesian_geodesic_trajectory,
)


@dataclass
class TrajStats:
    """Trajectory statistics."""
    total_points: int = 0
    success_count: int = 0
    success_rate: float = 0.0
    max_ik_error: float = 0.0
    avg_ik_error: float = 0.0


def plan_joint_space_trajectory(
    model: pin.Model,
    end_frame_id: int,
    q_start: np.ndarray,
    q_end: np.ndarray,
    duration: float,
    params: TrajPlanParams | None = None,
    ik_params: IKParams | None = None,
    null_gain: float = 0.0,
    start_pose: pin.SE3 | None = None,
    end_pose: pin.SE3 | None = None,
) -> List[JointTrajectoryPoint]:
    """Joint-space trajectory planning (Cartesian geodesic + CLIK tracking).

    Args:
        model:          Pinocchio model.
        end_frame_id:   End-effector frame ID.
        q_start:        Start joint configuration (nq,).
        q_end:          End joint configuration (nq,).
        duration:       Total duration (seconds).
        params:         Trajectory sampling parameters.
        ik_params:      CLIK tracking parameters.
        null_gain:      Null-space gain (joint limit avoidance).
        start_pose:     Pre-computed start pose (optional).
        end_pose:       Pre-computed end pose (optional).

    Returns:
        List of joint trajectory points.
    """
    from reBotArm_control_py.kinematics import compute_fk

    if duration <= 0.0:
        raise ValueError("duration must be > 0")
    if params is None:
        params = TrajPlanParams()
    if ik_params is None:
        ik_params = IKParams()

    T_start = start_pose if start_pose is not None else compute_fk(model, q_start)[2]
    T_end = end_pose if end_pose is not None else compute_fk(model, q_end)[2]

    cart_result = plan_cartesian_geodesic_trajectory(T_start, T_end, duration, params)
    return track_trajectory(
        model, end_frame_id, cart_result.trajectory, q_start, ik_params, null_gain
    )


def compute_traj_stats(
    model: pin.Model,
    end_frame_id: int,
    jt: List[JointTrajectoryPoint],
    T_start: pin.SE3,
    T_end: pin.SE3,
    duration: float,
    params: TrajPlanParams | None = None,
) -> TrajStats:
    """Compute joint trajectory tracking error statistics.

    Args:
        model:          Pinocchio model.
        end_frame_id:   End-effector frame ID.
        jt:            Joint trajectory returned by :func:`plan_joint_space_trajectory`.
        T_start:       Desired start pose.
        T_end:         Desired end pose.
        duration:      Trajectory duration.
        params:        Trajectory parameters.

    Returns:
        :class:`TrajStats` containing success rate, maximum and average tracking error.
    """
    from reBotArm_control_py.kinematics import compute_fk

    if params is None:
        params = TrajPlanParams()

    stats = TrajStats(total_points=len(jt))
    ref_result = plan_cartesian_geodesic_trajectory(T_start, T_end, duration, params)
    ref_pts = ref_result.trajectory.points()

    sum_err = 0.0
    for i, pt in enumerate(jt):
        if i >= len(ref_pts):
            break
        if pt.ik_success:
            stats.success_count += 1
        _, _, oMf_h = compute_fk(model, pt.q)
        err_vec = pin.log6(pin.SE3(oMf_h).inverse() * ref_pts[i].pose).vector
        err_norm = float(np.linalg.norm(err_vec))
        stats.max_ik_error = max(stats.max_ik_error, err_norm)
        sum_err += err_norm

    if stats.total_points > 0:
        stats.success_rate = stats.success_count / stats.total_points
        stats.avg_ik_error = sum_err / stats.total_points
    return stats
