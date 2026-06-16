"""reBot-DevArm trajectory planning package.

Provides SE(3) geodesic trajectory sampling and CLIK joint-space tracking.
"""

from .sampler import (
    TrajProfile,
    TrajPlanParams,
    CartesianPoint,
    CartesianTrajectory,
    CartesianTrajectoryResult,
    plan_cartesian_geodesic_trajectory,
)
from .clik_tracker import (
    IKParams,
    JointTrajectoryPoint,
    track_trajectory,
)
from .trajectory_planner import (
    TrajStats,
    plan_joint_space_trajectory,
    compute_traj_stats,
)

__all__ = [
    # sampler
    "TrajProfile",
    "TrajPlanParams",
    "CartesianPoint",
    "CartesianTrajectory",
    "CartesianTrajectoryResult",
    "plan_cartesian_geodesic_trajectory",
    # CLIK tracker
    "CLIKParams",
    "IKParams",     # backward compatibility alias
    "JointTrajectoryPoint",
    "track_trajectory",
    # planner
    "TrajStats",
    "plan_joint_space_trajectory",
    "compute_traj_stats",
]
