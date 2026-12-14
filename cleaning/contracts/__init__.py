"""Data contracts shared by both papers.

Nothing here computes geometry, cost, ranking or order: these modules only
declare what the representation promises and what the decision layer may
consume.
"""

from .candidate_task_set import CandidateTaskSet, CoverageConstraint
from .cleaning_task import CleaningTaskRegion
from .enums import ExecutionRole, MotionDirection, PrimitiveType
from .geometry_validity import GeometryValidity
from .motion_plan import MotionPlan
from .motion_unit import MotionUnit
from .planning_domain import MergeOption, PlanningDomain, TargetDomain
from .pose import Pose, poses_from_polylines

__all__ = [
    "CandidateTaskSet",
    "CleaningTaskRegion",
    "CoverageConstraint",
    "ExecutionRole",
    "GeometryValidity",
    "MotionDirection",
    "MergeOption",
    "MotionPlan",
    "MotionUnit",
    "PlanningDomain",
    "Pose",
    "PrimitiveType",
    "TargetDomain",
    "poses_from_polylines",
]
