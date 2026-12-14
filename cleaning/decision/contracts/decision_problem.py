from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ...contracts.pose import Pose


@dataclass
class PlanGroup:
    """Mutually exclusive plans for one target: exactly ``select_count`` wins.

    This is the discrete structure the old "three candidates per target"
    formulation lost: a group of plans is a choice, while the units *inside*
    a plan are all mandatory.
    """

    group_id: str
    target_id: str
    plan_ids: List[str]
    select_count: int = 1

    def __post_init__(self) -> None:
        self.group_id = str(self.group_id)
        self.target_id = str(self.target_id)
        self.plan_ids = [str(plan_id) for plan_id in self.plan_ids]
        if not self.group_id or not self.target_id:
            raise ValueError("group_id and target_id must be non-empty")
        if len(self.plan_ids) != len(set(self.plan_ids)):
            raise ValueError(f"plan group {self.group_id!r} lists a plan twice")
        if int(self.select_count) < 1:
            raise ValueError(f"plan group {self.group_id!r} must select at least one plan")
        if int(self.select_count) > len(self.plan_ids):
            raise ValueError(
                f"plan group {self.group_id!r} selects {self.select_count} of {len(self.plan_ids)} plans"
            )

    @property
    def select_count_value(self) -> int:
        return int(self.select_count)


@dataclass
class DecisionNode:
    """One selectable motion unit, with its plan and geometry slot attached."""

    unit_id: str
    target_id: str
    plan_id: str
    primitive_type: str
    geometry: Dict[str, Any]
    entry_pose: Optional[Pose]
    exit_pose: Optional[Pose]
    execution_role: str
    alternative_group_id: Optional[str]
    variant_id: str
    geometry_unit_id: str
    coverage_geometry: Any
    internal_cost_s: float
    geometry_valid: bool
    target_coverage_fraction: float = 0.0
    plan_selectable: bool = True
    pass_id: str = ""
    fragment_index: int = 0
    motion_direction: str = "forward"
    #: Declared sweep length and in-pass turn count. They are facts the unit
    #: already carries in ``raw_descriptors``; the decision layer keeps them as
    #: explicit fields so feature construction never has to guess a key.
    sweep_length_px: float = 0.0
    local_turn_count: int = 0
    invalid_reasons: List[str] = field(default_factory=list)
    #: Program that generated this unit (stable identity, not a list index).
    program_id: str = ""
    #: Source targets the program consumes (a merged program lists all of them).
    source_target_ids: Tuple[str, ...] = ()
    #: Original targets whose coverage requirement this unit's footprint fulfils.
    #: Empty means "only ``target_id``".
    coverage_target_ids: Tuple[str, ...] = ()

    @property
    def slot_id(self) -> str:
        return f"{self.plan_id}|{self.geometry_unit_id}"

    @property
    def primitive_family(self) -> str:
        value = str(self.primitive_type)
        if value in ("branch", "branch_sweep"):
            return "branch"
        if value in ("contour", "contour_follow"):
            return "contour"
        if value in ("area", "area_sweep"):
            return "area"
        return value

    @property
    def slot(self) -> tuple:
        """The direction-variant slot this node competes in."""

        return (self.plan_id, self.geometry_unit_id)

    @property
    def fragment_key(self) -> tuple:
        return (self.plan_id, self.pass_id, self.fragment_index, self.motion_direction)


@dataclass
class DecisionProblem:
    """Joint plan-selection / variant-selection / open-route problem.

    It is deliberately *not* a plain GTSP:

    * ``plan_groups`` require exactly one complete plan per group;
    * selecting a plan forces every node whose ``plan_id`` belongs to it;
    * inside a selected plan each geometry slot selects exactly one variant;
    * coverage is a hard constraint per target;
    * the route is an open path, so the first node pays ``initial_cost_s``.
    """

    task_id: str
    nodes: List[DecisionNode]
    plan_groups: List[PlanGroup]
    transition_cost_s: np.ndarray
    transition_feasible: np.ndarray
    initial_pose: Optional[Pose] = None
    initial_cost_s: Optional[np.ndarray] = None
    coverage_constraints: List[dict] = field(default_factory=list)
    coordinate_frame: str = "image_pixels"
    coordinate_unit: str = "px"
    metadata: Dict[str, Any] = field(default_factory=dict)
    #: The declaration's pure-data parameter domain (static input).
    planning_domain: Any = None
    #: Static ordered target geometry graph for the RRNCO global encoder.
    skill_graph: Any = None
    #: The single execution-cost model this problem is priced with.
    cost_model: Any = None

    def __post_init__(self) -> None:
        ids = [node.unit_id for node in self.nodes]
        if len(ids) != len(set(ids)):
            raise ValueError("DecisionProblem unit_id values must be unique")
        n = len(self.nodes)
        self.transition_cost_s = np.asarray(self.transition_cost_s, dtype=np.float64)
        self.transition_feasible = np.asarray(self.transition_feasible, dtype=bool)
        if self.transition_cost_s.shape != (n, n) or self.transition_feasible.shape != (n, n):
            raise ValueError("transition arrays must have shape (node_count, node_count)")
        if np.any(~np.isfinite(self.transition_cost_s)) or np.any(self.transition_cost_s < 0):
            raise ValueError("transition costs must be finite and non-negative")
        if self.initial_cost_s is not None:
            self.initial_cost_s = np.asarray(self.initial_cost_s, dtype=np.float64)
            if self.initial_cost_s.shape != (n,):
                raise ValueError("initial_cost_s must have one value per node")
            if np.any(~np.isfinite(self.initial_cost_s)) or np.any(self.initial_cost_s < 0):
                raise ValueError("initial costs must be finite and non-negative")
        if not self.plan_groups and self.nodes:
            raise ValueError("a decision problem needs at least one plan group")

        plan_ids = {node.plan_id for node in self.nodes}
        grouped: Dict[str, str] = {}
        for group in self.plan_groups:
            for plan_id in group.plan_ids:
                if plan_id in grouped:
                    raise ValueError(
                        f"plan {plan_id!r} appears in two groups: {grouped[plan_id]!r} and {group.group_id!r}"
                    )
                grouped[plan_id] = group.group_id
        unknown = sorted(plan_ids - set(grouped))
        if unknown:
            raise ValueError(f"plans without a plan group: {unknown}")
        stale = sorted(set(grouped) - plan_ids)
        if stale:
            raise ValueError(f"plan groups refer to unknown plans: {stale}")

        # Every plan must be fully enumerable from the nodes: completeness is
        # what makes "selecting a plan executes all of it" a checkable fact.
        node_plans = {node.plan_id for node in self.nodes}
        for group in self.plan_groups:
            for plan_id in group.plan_ids:
                if plan_id not in node_plans:
                    raise ValueError(f"plan {plan_id!r} has no decision nodes")

    @property
    def unit_ids(self) -> tuple:
        return tuple(node.unit_id for node in self.nodes)

    @property
    def index_of(self) -> Dict[str, int]:
        return {node.unit_id: index for index, node in enumerate(self.nodes)}

    def nodes_of_plan(self, plan_id: str) -> List[DecisionNode]:
        return [node for node in self.nodes if node.plan_id == plan_id]
