"""One problem's parametric geometry, instantiated once and reused.

A ``GeometryBundle`` is the object the decoder consumes when a decision is allowed
to generate geometry. It holds

* ``task_set`` -- the ``CandidateTaskSet`` whose plans are the instantiated
  geometries (this is what makes the geometry record liftable);
* ``problem`` -- the ``DecisionProblem`` built from that task set, whose nodes are
  the units of those plans;
* ``plans`` -- the instantiated ``MotionPlan`` objects, in the order they were
  built, so the audit can name them;
* ``options`` -- the enumerated per-target discrete options and the refusals;
* ``choices`` -- the geometry committed for each target (family, axis index, start
  side, travel direction, decomposition, merge group);
* ``state`` -- a ``JointState`` describing the situation the bundle is *for*, used
  for the static feature block.

Why a single object rather than parameters threaded through every call: the
geometry, the problem built from it and the action options must be consistent with
each other. Handing them around separately is how a decoder ends up pricing a plan
that no longer exists in the problem it is decoding. The bundle is constructed by
one function and never mutated afterwards.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .constraint_manager import JointState, initial_state
from .contracts.decision_problem import DecisionProblem
from ..primitives.parametric import ParametricTaskSet, PlanRequest
from ..primitives.parametric.task_set import build_parametric_task_set
from ..primitives.parametric import ToolProfile
from .action_space.action_generator import GeometryChoice, GeometryOptions
from .action_space.geometry_options import TargetGeometry, build_geometry_options


@dataclass(frozen=True)
class GeometryBundle:
    """Instantiated parametric geometry plus its decision view."""

    task_set: Any
    problem: DecisionProblem
    plans: Tuple[Any, ...]
    options: GeometryOptions
    choices: Dict[str, GeometryChoice]
    state: JointState
    masks_by_target: Dict[str, np.ndarray] = field(default_factory=dict)
    origins: Dict[str, Tuple[int, int]] = field(default_factory=dict)
    refusals: Tuple[Dict[str, Any], ...] = ()
    axis_step_deg: float = 30.0

    def area_by_target(self) -> Dict[str, float]:
        return {
            str(target_id): float(np.asarray(mask, dtype=bool).sum())
            for target_id, mask in self.masks_by_target.items()
        }

    def plan_ids(self) -> Tuple[str, ...]:
        return tuple(plan.plan_id for plan in self.plans)

    def references(self) -> Dict[str, Dict[str, Any]]:
        """target_id -> the geometry record that rebuilds its plan."""

        result: Dict[str, Dict[str, Any]] = {}
        for plan in self.plans:
            reference = plan.raw_descriptors.get("parametric_geometry_reference")
            if reference:
                result.setdefault(str(plan.target_id), dict(reference))
        return result

    def as_dict(self) -> Dict[str, Any]:
        return {
            "targets": sorted(self.masks_by_target),
            "plans": list(self.plan_ids()),
            "options": self.options.as_dict(),
            "choices": {
                target: choice.as_dict() for target, choice in sorted(self.choices.items())
            },
            "refusals": [dict(item) for item in self.refusals],
            "axis_step_deg": float(self.axis_step_deg),
        }


def build_geometry_bundle(
    *,
    task_id: str,
    masks_by_target: Dict[str, np.ndarray],
    requests_by_target: Dict[str, Sequence[PlanRequest]],
    tool_profile: ToolProfile,
    origins: Optional[Dict[str, Tuple[int, int]]] = None,
    branch_paths: Optional[Dict[str, Sequence[Sequence[Sequence[int]]]]] = None,
    allowed_region: Optional[np.ndarray] = None,
    choices: Optional[Dict[str, GeometryChoice]] = None,
    merge_groups: Optional[Sequence[Sequence[str]]] = None,
    axis_step_deg: float = 30.0,
    include_decomposition_options: bool = True,
    cost_model=None,
    problem_builder=None,
    tool_calibration: Optional[Dict[str, Any]] = None,
) -> GeometryBundle:
    """Instantiate the geometry, enumerate its options, and build the problem."""

    from .problem_builder import build_decision_problem

    origins = dict(origins or {})
    # The physical calibration is declared once by the caller and carried into the
    # contract verbatim: the encoder reads real millimetre positions, so it needs
    # the deployment scale, not a number re-derived from a radius.
    projected_tool_profile = dict(tool_calibration or {})
    if not projected_tool_profile.get("deployment_mm_per_px"):
        raise ValueError(
            "a geometry bundle needs the tool calibration's deployment_mm_per_px; "
            "the encoder places nodes in real millimetres and will not invent a scale"
        )
    parametric: ParametricTaskSet = build_parametric_task_set(
        task_id=task_id,
        masks_by_target=masks_by_target,
        requests_by_target=requests_by_target,
        tool_profile=tool_profile,
        origins=origins,
        branch_paths=branch_paths,
        allowed_region=allowed_region,
        declared_profile=dict(projected_tool_profile or {}),
    )
    if cost_model is None:
        from .cost_model import load_execution_cost_model

        profile = dict(parametric.task_set.tool_profile)
        cost_model = load_execution_cost_model(
            float(profile.get("deployment_mm_per_px", 0.0))
        )
    builder = problem_builder or build_decision_problem
    problem = builder(parametric.task_set, cost_model)
    plans = tuple(
        plan
        for target in parametric.task_set.targets
        for plan in target.motion_plans
    )
    targets = [
        TargetGeometry(
            target_id=str(target_id),
            region_mask=np.asarray(mask, dtype=bool),
            origin_xy=tuple(int(v) for v in origins.get(target_id, (0, 0))),
            branch_paths=tuple(
                tuple(tuple(int(value) for value in point) for point in path)
                for path in (branch_paths or {}).get(target_id, ())
            ),
        )
        for target_id, mask in sorted(masks_by_target.items())
    ]
    families = ["area", "contour", "branch"]
    if include_decomposition_options:
        families.append("decomposition")
    options = build_geometry_options(
        targets,
        tool_profile,
        allowed_region=allowed_region,
        include_families=tuple(families),
        merge_groups=merge_groups,
        axis_step_deg=float(axis_step_deg),
    )
    resolved_choices = dict(choices or {})
    if not resolved_choices:
        resolved_choices = _default_choices(parametric.task_set, options)
    structure_state = initial_state(
        _structure_for(problem)
    )
    return GeometryBundle(
        task_set=parametric.task_set,
        problem=problem,
        plans=plans,
        options=options,
        choices=resolved_choices,
        state=structure_state,
        masks_by_target={
            str(key): np.asarray(value, dtype=bool)
            for key, value in masks_by_target.items()
        },
        origins={str(key): tuple(int(v) for v in value) for key, value in origins.items()},
        refusals=tuple(parametric.refusals),
        axis_step_deg=float(axis_step_deg),
    )


def _structure_for(problem):
    from .constraint_manager import build_plan_structure

    return build_plan_structure(problem)


def _default_choices(task_set, options: GeometryOptions) -> Dict[str, GeometryChoice]:
    """The choice each target's *first instantiated plan* corresponds to.

    Reading the choice off the plan that exists (rather than inventing one) keeps
    the feature block and the problem consistent by construction: the geometry the
    decoder sees described is the geometry whose units it is choosing between.
    """

    choices: Dict[str, GeometryChoice] = {}
    for target in task_set.targets:
        for plan in target.motion_plans:
            reference = plan.raw_descriptors.get("parametric_geometry_reference")
            if not reference:
                continue
            family = str(reference.get("family", ""))
            parameters = dict(reference.get("parameters", {}))
            records = options.records(str(target.target_id), family)
            option_index = 0
            for index, record in enumerate(records):
                if dict(record.get("parameters", {})) == parameters:
                    option_index = index
                    break
            axis_index = -1
            for index, record in enumerate(options.records(str(target.target_id), "area")):
                if dict(record.get("parameters", {})) == dict(
                    parameters.get("area", parameters)
                ):
                    axis_index = index
                    break
            choices.setdefault(
                str(target.target_id),
                GeometryChoice(
                    target_id=str(target.target_id),
                    family=family,
                    option_index=int(option_index),
                    orientation_index=max(0, axis_index),
                    start_side=str(parameters.get("start_side", "")),
                    travel_direction=str(parameters.get("travel_direction", "")),
                    decomposition_index=int(option_index) if family == "decomposition" else -1,
                    merge_group=tuple(
                        str(item)
                        for item in dict(parameters.get("merge", {})).get("merge_group", [])
                    ),
                ),
            )
    return choices
