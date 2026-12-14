"""Per-rollout planning state for the single joint motion policy.

Every rollout gets its own ``PlanningContext``.  Nothing here is shared between
rollouts: target ownership, draft organisation, committed programs, executed
slots, current pose, coverage and accumulated cost all live on the context and
advance through ``action_executor.apply_action`` only.

The context also exposes the *business* legality rule used by the action mask:
it delegates every predicate to :mod:`cleaning.decision.constraint_manager`
(the single implementation), never re-deriving ownership or coverage rules in
the generator, mask or validator.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..contracts.geometry import coverage_geometry, coverage_mask, coverage_origin
from ..contracts.pose import Pose, continues_motion_pass


@dataclass
class DraftComponent:
    """One component of the draft organisation awaiting primitive/parameters."""

    component_id: str
    organization: str
    target_id: str
    target_ids: Tuple[str, ...]
    decomposition: str = ""
    part_id: str = ""
    primitive: str = ""
    parameters: Optional[Dict[str, Any]] = None
    #: chosen tight coverage record (None until parameters picked)
    coverage: Optional[Dict[str, Any]] = None
    #: fixed primitive option set (contour_residual's first component)
    fixed_primitive: str = ""
    #: derived region override ``(mask, origin)`` once known (residual component)
    region_override: Optional[Tuple[np.ndarray, Tuple[int, int]]] = None
    #: component id this component waits for before it can be parametrised
    waits_for: str = ""
    #: merge organisation identity, for merged components
    merge_id: str = ""

    @property
    def scope_key(self) -> str:
        if self.organization == "merge":
            return str(self.merge_id or f"merge:{'+'.join(self.target_ids)}")
        if self.decomposition and self.part_id:
            return f"{self.target_id}:decomp:{self.decomposition}:{self.part_id}"
        return str(self.target_id)

    @property
    def waiting(self) -> bool:
        return bool(self.waits_for) and self.region_override is None

    @property
    def complete(self) -> bool:
        return bool(self.primitive) and self.parameters is not None


@dataclass
class DraftOrganization:
    """An organisation selected but not yet fully parameterised."""

    organization: str
    target_ids: Tuple[str, ...]
    decomposition: str = ""
    merge_id: str = ""
    components: List[DraftComponent] = field(default_factory=list)

    def pending(self) -> Optional[DraftComponent]:
        for component in self.components:
            if not component.complete and not component.waiting:
                return component
        return None

    @property
    def complete(self) -> bool:
        return (
            bool(self.components)
            and all(item.complete for item in self.components)
            and not any(item.waiting for item in self.components)
        )

    def program_id(self) -> str:
        if self.organization == "merge":
            return f"merge:{self.merge_id}"
        target = self.target_ids[0]
        if self.organization == "decomposition":
            return f"{target}:decomp:{self.decomposition}"
        return f"{target}:whole"


@dataclass
class SlotState:
    """One mandatory geometry slot: its plan, source targets and variants."""

    slot_id: str
    plan_id: str
    geometry_unit_id: str
    program_id: str
    target_ids: Tuple[str, ...]
    variants: Dict[str, Any] = field(default_factory=dict)
    executed_variant: Optional[str] = None

    @property
    def executed(self) -> bool:
        return self.executed_variant is not None

    def variant_node(self, variant_id: str):
        return self.variants[str(variant_id)]


def slot_identifier(plan_id: str, geometry_unit_id: str) -> str:
    return f"{plan_id}|{geometry_unit_id}"


@dataclass
class PlanningContext:
    """Independent state of one rollout."""

    domain: Any
    problem: Any
    cost_model: Any
    tool_profile: Any
    initial_pose: Optional[Pose] = None
    seed: int = 0

    owned_targets: Dict[str, str] = field(default_factory=dict)
    draft: Optional[DraftOrganization] = None
    programs: Dict[str, Any] = field(default_factory=dict)
    slots: Dict[str, SlotState] = field(default_factory=dict)
    slot_order: List[str] = field(default_factory=list)
    executed_unit_ids: List[str] = field(default_factory=list)
    executed_actions: List[Dict[str, Any]] = field(default_factory=list)
    current_pose: Optional[Pose] = None
    current_fragment_key: Optional[Tuple[Any, ...]] = None
    current_unit_id: Optional[str] = None
    current_node: Optional[Any] = None
    cost_s: float = 0.0
    log_probability: float = 0.0
    #: target_id -> requirement view (mask, origin, minimum_fraction)
    requirements: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    #: deterministic geometry probe cache (read-only, per problem)
    probe: Any = None
    #: lazily maintained coverage union per target (invalidated on execution)
    _union_cache: Dict[str, np.ndarray] = field(default_factory=dict, repr=False)
    _union_dirty: Dict[str, bool] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.requirements == {} and self.problem is not None:
            for item in getattr(self.problem, "coverage_constraints", ()):
                geometry = item.get("required_geometry")
                target_id = str(item.get("target_id", ""))
                if isinstance(geometry, dict) and "mask" in geometry:
                    self.requirements[target_id] = {
                        "constraint_id": str(item.get("constraint_id", target_id)),
                        "target_id": target_id,
                        "minimum_fraction": float(item.get("minimum_fraction", 1.0)),
                        "mask": np.asarray(geometry["mask"], dtype=bool),
                        "origin_xy": tuple(int(v) for v in coverage_origin(geometry)),
                    }

    # -- ownership / completion ---------------------------------------------

    def unowned_targets(self) -> List[str]:
        return [
            target_id
            for target_id in self.domain.target_ids()
            if target_id not in self.owned_targets
        ]

    def all_targets_owned(self) -> bool:
        return len(self.owned_targets) == len(self.domain.targets)

    def pending_slots(self) -> List[SlotState]:
        return [self.slots[slot] for slot in self.slot_order if not self.slots[slot].executed]

    def executed_slots(self) -> List[SlotState]:
        return [self.slots[slot] for slot in self.slot_order if self.slots[slot].executed]

    def unexecuted_units(self) -> List[Any]:
        """Every generated, unexecuted slot variant as a DecisionNode-like record."""

        nodes = []
        for slot in self.pending_slots():
            for variant_id in sorted(slot.variants):
                nodes.append(slot.variants[variant_id])
        return nodes

    def all_generated_nodes(self) -> List[Any]:
        nodes = []
        for slot_id in self.slot_order:
            slot = self.slots[slot_id]
            for variant_id in sorted(slot.variants):
                nodes.append(slot.variants[variant_id])
        return nodes

    def is_complete(self) -> bool:
        return (
            self.draft is None
            and self.all_targets_owned()
            and not self.pending_slots()
        )

    def executed_nodes(self) -> Dict[str, Any]:
        nodes: Dict[str, Any] = {}
        for slot in self.executed_slots():
            nodes[slot.variants[slot.executed_variant].unit_id] = slot.variants[
                slot.executed_variant
            ]
        return nodes

    # -- coverage bookkeeping -----------------------------------------------

    def covered_union_for(self, target_id: str, extra_records: Sequence[Dict[str, Any]] = ()) -> np.ndarray:
        requirement = self.requirements.get(str(target_id))
        if requirement is None:
            return np.zeros((0, 0), dtype=bool)
        reference = requirement["mask"]
        reference_origin = requirement["origin_xy"]
        cached = None
        if not extra_records:
            cached = self._union_cache.get(str(target_id))
            if cached is not None and not self._union_dirty.get(str(target_id), True):
                return cached
        union = np.zeros(reference.shape, dtype=bool)
        if cached is not None:
            # reuse the executed-footprint union when only extra records add
            union = cached
        records: List[Dict[str, Any]] = list(extra_records)
        if cached is None:
            for slot in self.executed_slots():
                variant_id = slot.executed_variant
                node = slot.variants[variant_id]
                geometry = getattr(node, "coverage_geometry", None)
                if isinstance(geometry, dict) and "mask" in geometry:
                    records.append(geometry)
        for record in records:
            mask = coverage_mask(record)
            origin = coverage_origin(record)
            dx = origin[0] - reference_origin[0]
            dy = origin[1] - reference_origin[1]
            y1, y2 = max(0, dy), min(reference.shape[0], dy + mask.shape[0])
            x1, x2 = max(0, dx), min(reference.shape[1], dx + mask.shape[1])
            if y2 > y1 and x2 > x1:
                union[y1:y2, x1:x2] |= mask[
                    y1 - dy : y1 - dy + (y2 - y1), x1 - dx : x1 - dx + (x2 - x1)
                ]
        if cached is None and not extra_records:
            self._union_cache[str(target_id)] = union
            self._union_dirty[str(target_id)] = False
        return union

    def coverage_fraction(self, target_id: str, extra_records: Sequence[Dict[str, Any]] = ()) -> float:
        requirement = self.requirements.get(str(target_id))
        if requirement is None:
            return 1.0
        required = int(requirement["mask"].sum())
        if required <= 0:
            return 0.0
        union = self.covered_union_for(target_id, extra_records)
        return float(np.logical_and(union, requirement["mask"]).sum()) / float(required)

    def pending_program_coverage(self) -> List[Dict[str, Any]]:
        """Tight coverage records that a completed draft would contribute."""

        if self.draft is None or not self.draft.complete:
            return []
        return [component.coverage for component in self.draft.components if component.coverage]

    def invalidate_coverage_cache(self) -> None:
        self._union_cache.clear()
        self._union_dirty.clear()

    # -- configuration snapshot ---------------------------------------------

    def remaining_work_fraction(self) -> float:
        total = len(self.slots)
        if total == 0:
            return 0.0
        return float(len(self.pending_slots())) / float(total)

    def accumulated_cost_quantile(self, reference_cost: float) -> float:
        if reference_cost <= 0.0:
            return 0.0
        return float(min(2.0, self.cost_s / reference_cost))


def draft_from_organization(context, organization: str, payload: Dict[str, Any]) -> DraftOrganization:
    """Build the pure-data draft for one legal organisation action."""

    if organization == "whole":
        target_id = str(payload["target_id"])
        return DraftOrganization(
            organization="whole",
            target_ids=(target_id,),
            components=[
                DraftComponent(
                    component_id=f"{target_id}:whole",
                    organization="whole",
                    target_id=target_id,
                    target_ids=(target_id,),
                )
            ],
        )
    if organization == "decomposition":
        target_id = str(payload["target_id"])
        decomposition_id = str(payload["decomposition_id"])
        parts = context.domain.decomposition_parts(target_id, decomposition_id)
        components: List[DraftComponent] = []
        contour_id = ""
        for part in parts:
            part_id = str(part["part_id"])
            fixed = str(part.get("primitive", ""))
            dynamic = bool(part.get("dynamic", False))
            component = DraftComponent(
                component_id=f"{target_id}:decomp:{decomposition_id}:{part_id}",
                organization="decomposition",
                target_id=target_id,
                target_ids=(target_id,),
                decomposition=decomposition_id,
                part_id=part_id,
                fixed_primitive=fixed if fixed in ("contour", "area", "branch") else "",
                waits_for=contour_id if dynamic else "",
            )
            if part_id == "contour":
                contour_id = component.component_id
            components.append(component)
        return DraftOrganization(
            organization="decomposition",
            target_ids=(target_id,),
            decomposition=decomposition_id,
            components=components,
        )
    if organization == "merge":
        merge_id = str(payload["merge_id"])
        merge = next(item for item in context.domain.merges if item.merge_id == merge_id)
        target_ids = tuple(merge.target_ids)
        return DraftOrganization(
            organization="merge",
            target_ids=target_ids,
            merge_id=merge_id,
            components=[
                DraftComponent(
                    component_id=f"{merge.merge_id}:whole",
                    organization="merge",
                    target_id=target_ids[0],
                    target_ids=target_ids,
                    merge_id=merge.merge_id,
                )
            ],
        )
    raise ValueError(f"unknown organization {organization!r}")
