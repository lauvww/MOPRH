from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from .cleaning_task import CleaningTaskRegion
from .enums import ExecutionRole
from .planning_domain import PlanningDomain


@dataclass
class CoverageConstraint:
    """How much of a target's own mask the selected units must cover.

    ``required_geometry`` is the target mask with its own crop origin; coverage
    is always measured in image coordinates through that origin, never by
    comparing raw arrays.
    """

    constraint_id: str
    target_id: str
    minimum_fraction: float = 1.0
    required_geometry: Any = None
    description: str = ""

    def __post_init__(self) -> None:
        if not 0.0 <= float(self.minimum_fraction) <= 1.0:
            raise ValueError("coverage minimum_fraction must be in [0, 1]")


@dataclass
class CandidateTaskSet:
    """The only data interface between the two papers.

    It carries targets, complete plans, and the coverage requirement per
    target. It carries no cost, no score, no order and no winner: those are
    the decision layer's output, not the representation's.
    """

    schema_version: str
    task_id: str
    coordinate_frame: str
    tool_profile: Dict[str, Any]
    targets: List[CleaningTaskRegion]
    coverage_constraints: List[CoverageConstraint] = field(default_factory=list)
    coordinate_unit: str = "px"
    metadata: Dict[str, Any] = field(default_factory=dict)
    #: The decision layer's typed parameter domain (pure data, required).
    planning_domain: Optional[PlanningDomain] = None

    def __post_init__(self) -> None:
        if not self.schema_version or not self.task_id or not self.coordinate_frame:
            raise ValueError("schema_version, task_id, and coordinate_frame are required")
        if self.coordinate_unit not in {"px", "mm", "m"}:
            raise ValueError("coordinate_unit must be one of px, mm, m")

        target_ids = [target.target_id for target in self.targets]
        if len(target_ids) != len(set(target_ids)):
            raise ValueError("target_id values must be unique")

        plan_ids = [plan.plan_id for target in self.targets for plan in target.motion_plans]
        if len(plan_ids) != len(set(plan_ids)):
            raise ValueError("plan_id values must be globally unique")
        unit_ids = [unit.unit_id for target in self.targets for unit in target.motion_units]
        if len(unit_ids) != len(set(unit_ids)):
            raise ValueError("unit_id values must be globally unique")

        target_id_set = set(target_ids)
        for target in self.targets:
            for plan in target.motion_plans:
                if plan.target_id != target.target_id:
                    raise ValueError(
                        f"plan {plan.plan_id!r} belongs to target {plan.target_id!r}, "
                        f"not {target.target_id!r}"
                    )
            # Mutual exclusion is a group property: one group, one target, and
            # nothing required hiding inside it.
            groups: Dict[str, List[str]] = {}
            for plan in target.motion_plans:
                if plan.alternative_group_id:
                    groups.setdefault(str(plan.alternative_group_id), []).append(plan.plan_id)
            for group_id, members in groups.items():
                roles = {
                    plan.execution_role
                    for plan in target.motion_plans
                    if plan.alternative_group_id == group_id
                }
                if roles != {ExecutionRole.ALTERNATIVE.value}:
                    raise ValueError(
                        f"alternative group {group_id!r} may only contain alternative plans, got {sorted(roles)}"
                    )
                if len(members) < 2:
                    raise ValueError(
                        f"alternative group {group_id!r} has a single plan {members}; "
                        "a group with nothing to choose between is a required plan"
                    )

        if self.planning_domain is not None:
            domain_ids = set(self.planning_domain.targets)
            missing = sorted(target_id_set - domain_ids)
            if missing:
                raise ValueError(
                    f"planning_domain is missing targets declared in the task set: {missing}"
                )
            for merge in self.planning_domain.merges:
                unknown = sorted(set(merge.target_ids) - domain_ids)
                if unknown:
                    raise ValueError(
                        f"merge {merge.merge_id!r} refers to unknown targets: {unknown}"
                    )
        if any(constraint.target_id not in target_id_set for constraint in self.coverage_constraints):
            raise ValueError("every coverage constraint must refer to a known target_id")
        constraint_ids = [constraint.constraint_id for constraint in self.coverage_constraints]
        if len(constraint_ids) != len(set(constraint_ids)):
            raise ValueError("coverage constraint IDs must be unique")

    def validate_ids(self) -> None:
        """Explicit validation hook for callers constructing from loose data."""

        self.__post_init__()

    def units(self) -> List:
        return [unit for target in self.targets for unit in target.motion_units]

    def plans(self) -> List:
        return [plan for target in self.targets for plan in target.motion_plans]
