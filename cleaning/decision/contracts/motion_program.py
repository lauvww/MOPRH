"""Program contracts: one organisation proposal over original targets.

``ComponentSpec`` is one component of a program (a decomposition part or a
merged-region primitive) with its own primitive and full parameter record.
``MotionProgram`` is the complete organisation: which original targets it
consumes, which components it contains, and every mandatory slot it implies
(one slot per ``(plan_id, geometry_unit_id)``).  A single target may be consumed
by a multi-primitive program (e.g. contour + interior area); several targets may
be consumed by one merged program.  This is a pure data record: no geometry is
instantiated and no cost is computed here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class ComponentSpec:
    """One component (part) of a program: its region, primitive and parameters."""

    component_id: str
    organization: str
    target_ids: Tuple[str, ...]
    primitive: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    decomposition: str = ""
    part_id: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "component_id", str(self.component_id))
        object.__setattr__(self, "organization", str(self.organization))
        object.__setattr__(self, "target_ids", tuple(str(t) for t in self.target_ids))
        object.__setattr__(self, "primitive", str(self.primitive))
        object.__setattr__(self, "parameters", dict(self.parameters))
        object.__setattr__(self, "decomposition", str(self.decomposition))
        object.__setattr__(self, "part_id", str(self.part_id))

    @property
    def scope_key(self) -> str:
        """Stable scope id: original target, or one decomposition part."""

        base = str(self.target_ids[0]) if self.target_ids else ""
        if self.decomposition and self.part_id:
            return f"{base}:decomp:{self.decomposition}:{self.part_id}"
        if self.decomposition:
            return f"{base}:decomp:{self.decomposition}"
        return base

    def as_dict(self) -> Dict[str, Any]:
        return {
            "component_id": self.component_id,
            "organization": self.organization,
            "target_ids": list(self.target_ids),
            "primitive": self.primitive,
            "parameters": dict(self.parameters),
            "decomposition": self.decomposition,
            "part_id": self.part_id,
        }


@dataclass(frozen=True)
class ProgramSpec:
    """The pure-data description of one organisation proposal."""

    program_id: str
    organization: str
    source_target_ids: Tuple[str, ...]
    decomposition: Optional[str] = None
    components: Tuple[ComponentSpec, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "program_id", str(self.program_id))
        object.__setattr__(self, "organization", str(self.organization))
        object.__setattr__(self, "source_target_ids", tuple(str(t) for t in self.source_target_ids))
        object.__setattr__(
            self,
            "components",
            tuple(
                item if isinstance(item, ComponentSpec) else ComponentSpec(**item)
                for item in self.components
            ),
        )

    def as_dict(self) -> Dict[str, Any]:
        return {
            "program_id": self.program_id,
            "organization": self.organization,
            "source_target_ids": list(self.source_target_ids),
            "decomposition": self.decomposition,
            "components": [component.as_dict() for component in self.components],
        }


@dataclass
class ComponentGeometry:
    """One instantiated component: real plan + record that rebuilds it."""

    component_id: str
    target_ids: Tuple[str, ...]
    primitive: str
    parameters: Dict[str, Any]
    plan: Any
    region_mask: Any
    region_origin: Tuple[int, int]
    branch_paths: Tuple[Any, ...] = ()
    coverage_px: int = 0

    def as_reference(self) -> Dict[str, Any]:
        return {
            "component_id": str(self.component_id),
            "source_target_ids": [str(item) for item in self.target_ids],
            "organization": str(self.parameters.get("organization", "whole")),
            "primitive": str(self.primitive),
            "parameters": dict(self.parameters),
            "decomposition": str(self.parameters.get("decomposition", "")),
            "part_id": str(self.parameters.get("part_id", "")),
        }


@dataclass
class ProgramGeometry:
    """A fully instantiated program: every component plan and mandatory slots."""

    program_id: str
    organization: str
    source_target_ids: Tuple[str, ...]
    decomposition: str
    components: Tuple[ComponentGeometry, ...]
    tool_profile: Dict[str, Any]
    coverage_mask: Dict[str, Any]

    @property
    def plan_ids(self) -> Tuple[str, ...]:
        return tuple(component.plan.plan_id for component in self.components)

    @property
    def components_by_id(self) -> Dict[str, ComponentGeometry]:
        return {component.component_id: component for component in self.components}

    def slots(self) -> List[Tuple[str, str]]:
        """Every mandatory slot ``(plan_id, geometry_unit_id)`` of this program."""

        return [
            (component.plan.plan_id, geometry_id)
            for component in self.components
            for geometry_id in component.plan.geometry_unit_ids
        ]

    def as_reference(self) -> Dict[str, Any]:
        return {
            "program_id": str(self.program_id),
            "organization": str(self.organization),
            "source_target_ids": [str(t) for t in self.source_target_ids],
            "decomposition": str(self.decomposition),
            "components": [component.as_reference() for component in self.components],
            "tool_profile": dict(self.tool_profile),
        }


#: Public contract name for one organisation proposal.
MotionProgram = ProgramSpec
