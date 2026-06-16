"""reBot-DevArm CLIK tracking module.

Closed-loop inverse kinematics (CLIK) based on Damped Least Squares (DLS)
for tracking Cartesian trajectories, with null-space projection for joint
limit avoidance. Fully aligned with trackTrajectory() in the C++
trajectory_planner_geodesic.cpp.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import pinocchio as pin


@dataclass
class IKParams:
    """CLIK tracking parameters"""
    max_iter: int = 200
    tolerance: float = 1e-4
    damping: float = 1e-6
    step_size: float = 0.8


@dataclass
class JointTrajectoryPoint:
    """A single sample point in a joint trajectory."""
    time: float
    q: np.ndarray
    ik_success: bool


def _joint_limit_grad(model: pin.Model, q: np.ndarray) -> np.ndarray:
    """Joint limit gradient (for null-space projection)."""
    lo = np.array([float(x) for x in model.lowerPositionLimit])
    hi = np.array([float(x) for x in model.upperPositionLimit])
    valid = np.isfinite(lo) & np.isfinite(hi)
    dl = q - lo
    dh = hi - q
    mask = valid & (dl > 1e-6) & (dh > 1e-6)
    g = np.zeros(model.nv)
    g[mask] = (dh[mask] - dl[mask]) / (dl[mask] * dh[mask])
    return g


def _clamp_config(model: pin.Model, q: np.ndarray) -> np.ndarray:
    """Clamp joint configuration to the model's allowed range.

    If a joint limit is NaN (uncalibrated), the default value 0 (safe midpoint) is used
    to prevent NaN from propagating through integrate/FK and causing CLIK to diverge.
    """
    lo = np.array([float(x) if np.isfinite(x) else 0.0 for x in model.lowerPositionLimit])
    hi = np.array([float(x) if np.isfinite(x) else 0.0 for x in model.upperPositionLimit])
    qc = q.copy()
    # NaN positions remain NaN (no clamping; handled in the next iteration)
    valid = np.isfinite(q) & (lo <= hi)
    qc[valid] = np.clip(q[valid], lo[valid], hi[valid])
    return qc


def track_trajectory(
    model: pin.Model,
    end_frame_id: int,
    traj,  # CartesianTrajectory — avoid circular import
    q_init: np.ndarray,
    ik_params: IKParams | None = None,
    null_gain: float = 0.0,
) -> List[JointTrajectoryPoint]:
    """Track a Cartesian trajectory using CLIK (DLS pseudo-inverse + null-space projection).

    Fully consistent with trackTrajectory() in C++ trajectory_planner_geodesic.cpp:
      - computeJointJacobians -> log6 error -> DLS pseudo-inverse -> null-space projection
      - Uses adaptive damping λ = damping * max(1.0, ||err|| * 10) (Levenberg-Marquardt style)
      - LDLT decomposition to solve (JJᵀ + λI)dq = err

    Args:
        model:          Pinocchio robot model.
        end_frame_id:   End-effector frame ID.
        traj:           Cartesian trajectory (from :func:`sampler.plan_cartesian_geodesic_trajectory`).
        q_init:         Initial joint configuration (nq,).
        ik_params:      IK parameters (default :class:`IKParams`).
        null_gain:      Null-space joint limit gradient gain; set to 0 to disable.

    Returns:
        List of joint trajectory points, each containing time, joint angles, and IK convergence flag.
    """
    if ik_params is None:
        ik_params = IKParams()

    q = q_init.astype(float).copy()
    data = model.createData()
    J = np.zeros((6, model.nv))
    err = np.zeros(6)
    result: List[JointTrajectoryPoint] = []

    for pt in traj.points():
        converged = False
        for _ in range(ik_params.max_iter):
            pin.computeJointJacobians(model, data, q)
            pin.updateFramePlacements(model, data)

            oMf = data.oMf[end_frame_id]
            err = pin.log6(oMf.inverse() * pt.pose).vector

            if np.linalg.norm(err) < ik_params.tolerance:
                converged = True
                break

            J = pin.getFrameJacobian(
                model, data, end_frame_id, pin.ReferenceFrame.LOCAL
            )
            err_norm = np.linalg.norm(err)
            lam = ik_params.damping * max(1.0, err_norm * 10.0)
            JJT = J @ J.T
            JJT[np.diag_indices_from(JJT)] += lam
            dq = ik_params.step_size * J.T @ np.linalg.solve(JJT, err)

            if null_gain > 0.0:
                g = _joint_limit_grad(model, q)
                dq += null_gain * (g - J.T @ np.linalg.solve(JJT, J @ g))

            q = _clamp_config(model, pin.integrate(model, q, dq))

        result.append(JointTrajectoryPoint(pt.time, q.copy(), converged))

    return result
