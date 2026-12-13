from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from .enums import ExecutionRole, MotionDirection, PrimitiveType
from .geometry_validity import GeometryValidity
from .pose import Pose


@dataclass
class MotionUnit:
    """One executable leg of a plan, in image pixels.

    A unit is a *required piece* of its plan: selecting the plan means
    executing every unit in it. Direction variants of the same piece share a
    ``geometry_unit_id`` and differ only in ``variant_id``, so exactly one of
    them is executed -- never both.

    ``plan_id`` ties the unit to the plan that owns it; ``geometry_unit_id``
    identifies the physical pass independently of the direction it runs in.
    """

    unit_id: str
    target_id: str
    plan_id: str
    primitive_type: str
    geometry: Dict[str, Any]
    entry_pose: Optional[Pose]
    exit_pose: Optional[Pose]
    motion_direction: str = MotionDirection.FORWARD.value
    coverage_geometry: Any = None
    raw_descriptors: Dict[str, Any] = field(default_factory=dict)
    geometry_validity: GeometryValidity = field(default_factory=GeometryValidity)
    execution_role: str = ExecutionRole.REQUIRED.value
    alternative_group_id: Optional[str] = None
    variant_id: str = "forward"
    geometry_unit_id: Optional[str] = None

    def __post_init__(self) -> None:
        self.unit_id = str(self.unit_id)
        self.target_id = str(self.target_id)
        self.plan_id = str(self.plan_id)
        if not self.unit_id or not self.target_id or not self.plan_id:
            raise ValueError("unit_id, target_id and plan_id must be non-empty")
        if self.execution_role not in {item.value for item in ExecutionRole}:
            raise ValueError(f"unknown execution_role: {self.execution_role!r}")
        if self.motion_direction not in {item.value for item in MotionDirection}:
            raise ValueError(f"unknown motion_direction: {self.motion_direction!r}")
        if not self.variant_id:
            raise ValueError("variant_id must be non-empty")
        if self.geometry_unit_id is None:
            self.geometry_unit_id = self.unit_id
        self.geometry_unit_id = str(self.geometry_unit_id)
        if self.entry_pose is not None and not isinstance(self.entry_pose, Pose):
            raise ValueError("entry_pose must be a Pose or None")
        if self.exit_pose is not None and not isinstance(self.exit_pose, Pose):
            raise ValueError("exit_pose must be a Pose or None")

    @property
    def fragment_key(self) -> tuple:
        return (
            self.plan_id,
            str(self.raw_descriptors.get("pass_id", "")),
            int(self.raw_descriptors.get("fragment_index", 0)),
            self.motion_direction,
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
