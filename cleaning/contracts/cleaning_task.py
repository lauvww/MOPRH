from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from .motion_plan import MotionPlan
from .motion_unit import MotionUnit


@dataclass
class CleaningTaskRegion:
    """One cleaning target and every complete plan the representation offers.

    The region owns plans, and plans own units: a unit has no meaning outside
    the plan that executes it, so there is exactly one place the units live.
    """

    target_id: str
    region_geometry: Any
    topology_features: Dict[str, Any] = field(default_factory=dict)
    coverage_requirement: Dict[str, Any] = field(default_factory=dict)
    motion_plans: List[MotionPlan] = field(default_factory=list)

    @property
    def motion_units(self) -> List[MotionUnit]:
        """Every unit of every plan, in declared plan order."""

        return [unit for plan in self.motion_plans for unit in plan.motion_units]

    @property
    def plan_ids(self) -> List[str]:
        return [plan.plan_id for plan in self.motion_plans]
