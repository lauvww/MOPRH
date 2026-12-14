from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class DecisionResult:
    """What the decision model chose: plans, variants, geometry and one route.

    ``selected_plan_ids`` is the plan choice, ``selected_unit_ids`` the full
    unit set implied by it, ``selected_variant_ids`` the direction choice per
    executed unit. The three are kept separate so a validator can check each
    constraint level independently instead of trusting one flattening.

    The geometry block (``selected_primitive_types``, ``geometry_parameters``,
    ``selected_decompositions``, ``merged_target_groups``, ``motion_directions``,
    ``generated_geometry_reference``) records *which* geometry was decided, not
    just which unit was picked. It has one hard requirement: together with
    ``geometry_parameters`` it must let
    ``cleaning.primitives.parametric.rebuild_from_reference`` regenerate the
    exact ``path_polylines`` the decision was priced on, point for point. That is
    what makes a decision reproducible rather than merely describable, and it is
    tested by rebuilding and comparing vertices.

    ``action_sequence_audit`` is the ordered record of every action taken, each
    with its kind and payload. It is an audit trail, never an input to a
    decision: nothing in the pipeline reads it back to decide anything.
    """

    task_id: str
    selected_plan_ids: List[str]
    selected_unit_ids: List[str]
    selected_variant_ids: Dict[str, str]
    execution_order: List[str]
    coverage_status: Dict[str, dict] = field(default_factory=dict)
    cost_breakdown: Dict[str, float] = field(default_factory=dict)
    legal: Optional[bool] = None
    failure_reasons: List[str] = field(default_factory=list)
    model_id: str = ""
    metadata: Dict[str, object] = field(default_factory=dict)

    # -- parametric geometry block (all defaulted: existing constructors work) --
    #: unit_id -> primitive family ("area" / "contour" / "branch")
    selected_primitive_types: Dict[str, str] = field(default_factory=dict)
    #: target_id -> the parameter record that generated the geometry
    geometry_parameters: Dict[str, dict] = field(default_factory=dict)
    #: target_id -> effective decomposition mode ("whole", "split_by_*")
    selected_decompositions: Dict[str, str] = field(default_factory=dict)
    #: groups of target_id values swept by one merged plan
    merged_target_groups: List[List[str]] = field(default_factory=list)
    #: unit_id (and geometry_unit_id) -> "forward" / "reverse"
    motion_directions: Dict[str, str] = field(default_factory=dict)
    #: target_id -> the full geometry record a rebuild needs
    generated_geometry_reference: Dict[str, dict] = field(default_factory=dict)
    #: ordered record of the actions taken
    action_sequence_audit: List[dict] = field(default_factory=list)
    #: program_id -> MotionProgram (the organisation decided for its sources)
    motion_programs: List[Any] = field(default_factory=list)
    #: program_id -> ProgramGeometry (the real instantiated plans)
    generated_plans: Dict[str, Any] = field(default_factory=dict)
    #: stable slot ids in the order they were executed (one per mandatory slot)
    executed_slots: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.selected_plan_ids = [str(plan_id) for plan_id in self.selected_plan_ids]
        if len(self.selected_plan_ids) != len(set(self.selected_plan_ids)):
            raise ValueError("selected_plan_ids must be unique")
        if len(self.selected_unit_ids) != len(set(self.selected_unit_ids)):
            raise ValueError("selected_unit_ids must be unique")
        if len(self.execution_order) != len(set(self.execution_order)):
            raise ValueError("execution_order must not repeat a unit")
        self.selected_primitive_types = {
            str(unit_id): str(family)
            for unit_id, family in dict(self.selected_primitive_types).items()
        }
        self.geometry_parameters = {
            str(target_id): dict(parameters)
            for target_id, parameters in dict(self.geometry_parameters).items()
        }
        self.selected_decompositions = {
            str(target_id): str(mode)
            for target_id, mode in dict(self.selected_decompositions).items()
        }
        self.merged_target_groups = [
            [str(target_id) for target_id in group]
            for group in self.merged_target_groups
        ]
        self.motion_directions = {
            str(unit_id): str(direction)
            for unit_id, direction in dict(self.motion_directions).items()
        }
        self.generated_geometry_reference = {
            str(program_id): dict(reference)
            for program_id, reference in dict(self.generated_geometry_reference).items()
        }
        self.action_sequence_audit = [dict(item) for item in self.action_sequence_audit]
        self.motion_programs = list(self.motion_programs)
        self.generated_plans = dict(self.generated_plans)
        self.executed_slots = [str(item) for item in self.executed_slots]

    @property
    def is_parametric(self) -> bool:
        """Whether this decision generated its geometry rather than selecting it."""

        return bool(self.generated_geometry_reference)

    def geometry_summary(self) -> Dict[str, Any]:
        """A compact, JSON-safe description of the geometry decisions."""

        return {
            "parametric": self.is_parametric,
            "programs": sorted(self.generated_plans),
            "primitive_types": dict(sorted(self.selected_primitive_types.items())),
            "decompositions": dict(sorted(self.selected_decompositions.items())),
            "merged_groups": [list(group) for group in self.merged_target_groups],
            "directions": dict(sorted(self.motion_directions.items())),
            "actions": len(self.action_sequence_audit),
        }
