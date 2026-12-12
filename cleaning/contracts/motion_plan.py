from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .enums import ExecutionRole, PrimitiveType
from .geometry_validity import GeometryValidity
from .motion_unit import MotionUnit


@dataclass
class MotionPlan:
    """One complete way of organising coverage for a target.

    Three levels of constraint, and they are deliberately distinct:

    * **inside a plan** every motion unit is required -- the plan *is* the
      set of passes, so choosing the plan means executing all of them;
    * **between plans** the plans of one ``alternative_group_id`` are
      mutually exclusive -- exactly one is chosen per group;
    * **inside a plan's geometry slot** the direction variants that share a
      ``geometry_unit_id`` are mutually exclusive -- exactly one variant runs.

    A ``required`` plan is not a member of an alternative group: it is
    executed unconditionally, and its units still follow the variant rule.
    """

    plan_id: str
    target_id: str
    primitive_type: str
    motion_units: List[MotionUnit] = field(default_factory=list)
    execution_role: str = ExecutionRole.ALTERNATIVE.value
    alternative_group_id: Optional[str] = None
    coverage_geometry: Any = None
    geometry_validity: GeometryValidity = field(default_factory=GeometryValidity)
    raw_descriptors: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.plan_id = str(self.plan_id)
        self.target_id = str(self.target_id)
        if not self.plan_id or not self.target_id:
            raise ValueError("plan_id and target_id must be non-empty")
        if self.execution_role not in {item.value for item in ExecutionRole}:
            raise ValueError(f"unknown execution_role: {self.execution_role!r}")
        if self.execution_role == ExecutionRole.ALTERNATIVE.value and not self.alternative_group_id:
            raise ValueError("alternative motion plans require alternative_group_id")
        unit_ids = [unit.unit_id for unit in self.motion_units]
        if len(unit_ids) != len(set(unit_ids)):
            raise ValueError(f"plan {self.plan_id!r} contains duplicate unit_id values")
        for unit in self.motion_units:
            if unit.plan_id != self.plan_id:
                raise ValueError(
                    f"unit {unit.unit_id!r} declares plan {unit.plan_id!r} inside plan {self.plan_id!r}"
                )
            if unit.target_id != self.target_id:
                raise ValueError(
                    f"unit {unit.unit_id!r} target {unit.target_id!r} differs from plan target {self.target_id!r}"
                )
            if unit.execution_role != ExecutionRole.REQUIRED.value:
                raise ValueError(
                    f"unit {unit.unit_id!r} must be required inside its plan; "
                    f"alternation belongs to the plan, got {unit.execution_role!r}"
                )
        slots: Dict[str, List[MotionUnit]] = {}
        for unit in self.motion_units:
            slots.setdefault(unit.geometry_unit_id, []).append(unit)
        for geometry_id, members in slots.items():
            variant_ids = [unit.variant_id for unit in members]
            if len(variant_ids) != len(set(variant_ids)):
                raise ValueError(
                    f"variant_id values must be unique inside geometry_unit_id {geometry_id!r} "
                    f"of plan {self.plan_id!r}"
                )

    @property
    def primitive_family(self) -> str:
        value = str(self.primitive_type)
        if value in {PrimitiveType.BRANCH.value, "branch_sweep"}:
            return PrimitiveType.BRANCH.value
        if value in {PrimitiveType.CONTOUR.value, "contour_follow"}:
            return PrimitiveType.CONTOUR.value
        if value in {PrimitiveType.AREA.value, "area_sweep"}:
            return PrimitiveType.AREA.value
        return value

    @property
    def unit_ids(self) -> tuple:
        return tuple(unit.unit_id for unit in self.motion_units)

    @property
    def geometry_unit_ids(self) -> tuple:
        """Distinct physical passes; each needs exactly one variant selected."""

        return tuple(dict.fromkeys(unit.geometry_unit_id for unit in self.motion_units))
