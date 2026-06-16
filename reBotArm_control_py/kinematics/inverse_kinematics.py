"""reBot-DevArm inverse kinematics module.

Closed-loop inverse kinematics (CLIK) based on damped least squares,
strictly aligned with the C++ implementation: Jacobian computation,
adaptive damping, and backtracking line search.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pinocchio as pin

from .forward_kinematics import compute_fk


# ─── Parameter and result data structures ─────────────────────────────────────

@dataclass
class IKParams:
    """IK solver parameters"""
    max_iter: int = 1000
    tolerance: float = 1e-4    # convergence threshold ||err||
    step_size: float = 0.5    # scaling factor for each update step
    damping: float = 1e-6      # Tikhonov regularization coefficient λ


@dataclass
class IKResult:
    """IK solver result"""
    q: np.ndarray
    success: bool
    error: float       # final ||err||
    iterations: int


# Alias, consistent with the naming in the C++ header
IKSolverParams = IKParams


# ─── Utility functions ────────────────────────────────────────────────────────

def pos_rot_to_se3(
    pos: np.ndarray,
    rot: Optional[np.ndarray] = None,
    roll: float = 0.0,
    pitch: float = 0.0,
    yaw: float = 0.0,
) -> pin.SE3:
    """Build a Pinocchio SE3 pose from position and rotation.

    Args:
        pos:    (3,) position [x, y, z] in meters.
        rot:    (3, 3) rotation matrix. If provided, rpy parameters are ignored.
        roll:  Rotation about the X axis (radians), used only when rot=None.
        pitch: Rotation about the Y axis (radians), used only when rot=None.
        yaw:   Rotation about the Z axis (radians), used only when rot=None.

    Returns:
        pin.SE3 target end-effector pose.
    """
    if rot is None:
        rot = pin.rpy.rpyToMatrix(roll, pitch, yaw)
    return pin.SE3(rot, pos)


def _clamp_config(model: pin.Model, q: np.ndarray) -> np.ndarray:
    """Clamp q to within joint limits.

    NaN limits default to 0 to prevent NaN propagation after integrate.
    """
    lo = np.array([
        float(x) if np.isfinite(x) else 0.0 for x in model.lowerPositionLimit
    ])
    hi = np.array([
        float(x) if np.isfinite(x) else 0.0 for x in model.upperPositionLimit
    ])
    clamped = np.maximum(q, lo)
    clamped = np.minimum(clamped, hi)
    return clamped


def _compute_error(
    model: pin.Model,
    data: pin.Data,
    end_frame_id: int,
    q: np.ndarray,
    target: pin.SE3,
) -> tuple[float, np.ndarray]:
    """Compute the 6-dimensional error twist between the current and target end-effector poses.

    Returns:
        (err_norm, err_vector)
    """
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    T_cur = data.oMf[end_frame_id]
    err = pin.log6(T_cur.inverse() * target).vector
    return float(np.linalg.norm(err)), err


# ─── Core solver ──────────────────────────────────────────────────────────────

def solve_ik(
    model: pin.Model,
    data: pin.Data,
    end_frame_id: int,
    target: pin.SE3,
    q_init: np.ndarray,
    params: Optional[IKParams] = None,
) -> IKResult:
    """Damped least squares CLIK solver.

      - LOCAL frame Jacobian
      - Adaptive damping: lam = params.damping * max(1.0, prev_err * 10.0)
      - Backtracking line search (up to 4 halvings)

    Args:
        model:        Pinocchio robot model.
        data:         Pinocchio data cache (must be created externally and passed in).
        end_frame_id: End-effector frame index.
        target:       Target SE3 pose.
        q_init:       Initial joint configuration; dimension must be model.nq.
        params:       IK parameters, default IKParams{}.

    Returns:
        IKResult where q is the solved joint configuration.
    """
    if params is None:
        params = IKParams()

    q = q_init.copy()
    prev_err, err = _compute_error(model, data, end_frame_id, q, target)

    for iteration in range(params.max_iter):
        if prev_err < params.tolerance:
            return IKResult(q=q, success=True, error=prev_err, iterations=iteration)

        # LOCAL frame body Jacobian
        pin.computeJointJacobians(model, data, q)
        J = pin.getFrameJacobian(model, data, end_frame_id, pin.LOCAL)

        # Adaptive damping: larger error → smaller damping (Levenberg-Marquardt style)
        lam = params.damping * max(1.0, prev_err * 10.0)

        # Damped least squares: dq = step_size * J^T * (J J^T + λI)^{-1} * err
        JJT = J @ J.T
        JJT[np.arange(JJT.shape[0]), np.arange(JJT.shape[1])] += lam
        dq = params.step_size * J.T @ np.linalg.solve(JJT, err)

        # Backtracking line search: if new error does not decrease, halve step; up to 4 halvings
        alpha = 1.0
        for _ in range(4):
            q_new = _clamp_config(model, pin.integrate(model, q, alpha * dq))
            new_err, err_new = _compute_error(model, data, end_frame_id, q_new, target)
            if new_err < prev_err:
                q = q_new
                err = err_new
                prev_err = new_err
                break
            alpha *= 0.5
        else:
            # All line search steps failed, keep current configuration and continue iterating
            pass

    return IKResult(q=q, success=False, error=prev_err, iterations=params.max_iter)


def solve_ik_with_retry(
    model: pin.Model,
    data: pin.Data,
    end_frame_id: int,
    target: pin.SE3,
    q_seed: np.ndarray,
    params: Optional[IKParams] = None,
    max_retries: int = 8,
) -> IKResult:
    """IK solver with random restarts.

      - First solves with q_seed
      - If that fails, randomly samples up to max_retries times within joint limits
      - Returns the result with the smallest error

    Args:
        model:        Pinocchio robot model.
        data:         Pinocchio data cache.
        end_frame_id: End-effector frame index.
        target:       Target SE3 pose.
        q_seed:       Seed joint configuration (updated to the best solution found).
        params:       IK parameters.
        max_retries:  Number of random restart attempts.

    Returns:
        IKResult.
    """
    if params is None:
        params = IKParams()

    best = solve_ik(model, data, end_frame_id, target, q_seed, params)
    if best.success:
        q_seed[:] = best.q
        return best

    lo = model.lowerPositionLimit
    hi = model.upperPositionLimit
    nq = model.nq

    for _ in range(max_retries):
        q_rand = np.zeros(nq)
        for j in range(nq):
            l = lo[j] if np.isfinite(lo[j]) else -math.pi
            h = hi[j] if np.isfinite(hi[j]) else math.pi
            q_rand[j] = random.uniform(l, h)
        r = solve_ik(model, data, end_frame_id, target, q_rand, params)
        if r.error < best.error:
            best = r
        if best.success:
            break

    q_seed[:] = best.q
    return best


# ─── Convenience functions ────────────────────────────────────────────────────

def compute_ik(
    q_init: np.ndarray | None,
    target_pos: np.ndarray,
    target_rot: Optional[np.ndarray] = None,
    *,
    roll: float = 0.0,
    pitch: float = 0.0,
    yaw: float = 0.0,
    frame_name: str = "gripper_tcp",
    params: Optional[IKParams] = None,
) -> IKResult:
    """Compute IK using the default model (convenience function).

    Args:
        q_init:      Initial joint configuration. Pass ``None`` to use the zero configuration.
        target_pos:  Target position (3,) in meters.
        target_rot:  Target rotation matrix (3, 3), optional.
        roll:        Roll of ZYX Euler angles, used only when rot=None.
        pitch:       Pitch of ZYX Euler angles.
        yaw:         Yaw of ZYX Euler angles.
        frame_name:  End-effector frame name, assumed to be ``gripper_tcp``.
        params:      IK parameters.

    Returns:
        IKResult.
    """
    from .robot_model import load_robot_model, get_end_effector_frame_id

    model = load_robot_model()
    data = model.createData()
    frame_id = get_end_effector_frame_id(model)
    target = pos_rot_to_se3(target_pos, target_rot, roll, pitch, yaw)

    if q_init is None:
        q_init = pin.neutral(model)

    return solve_ik(model, data, frame_id, target, q_init, params)
