"""Build a ``CandidateTaskSet`` whose plans are parametric geometries.

This is the seam where paper one's parametric generators meet paper two's
decision problem, and it goes through the contract that already exists:
``CandidateTaskSet`` is built from ``MotionPlan`` objects, and
``build_decision_problem`` consumes it. Nothing in the decision layer is asked to
know what an axis index is, and nothing here asks the decision layer what it
prefers.

Two guarantees this module is responsible for:

* **the parameter record survives into the contract**. Every parametric plan
  carries ``raw_descriptors["parametric_geometry_reference"]`` -- family,
  parameter record, tool profile, and (for merges) the measured feasibility. That
  descriptor is what ``describe_geometry`` lifts into
  ``DecisionResult.generated_geometry_reference``, so a finished decision can be
  rebuilt without re-deciding anything.
* **grouping is explicit**. For each target, all of its geometry options form one
  alternative group (``target_id:geometry``), so a decision picks exactly one.
  A merge group forms *one* plan in a group of its own, whose constituents are
  then excluded -- the merge-versus-separate exclusivity that
  ``constraint_manager.check_merge_exclusivity`` judges.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ...contracts.candidate_task_set import CandidateTaskSet, CoverageConstraint
from ...contracts.cleaning_task import CleaningTaskRegion
from ...contracts.enums import ExecutionRole
from ...contracts.geometry import coverage_area, coverage_geometry
from ...contracts.motion_plan import MotionPlan
from .assembler import (
    instantiate_area_plan,
    instantiate_branch_plan,
    instantiate_contour_plan,
    instantiate_decomposed_plan,
    instantiate_merged_plan,
)
from .parameters import (
    AreaGeometryParameters,
    BranchTraversalParameters,
    ContourGeometryParameters,
    DecompositionParameters,
    MergeParameters,
    ParametricGeometryError,
    PlanKey,
    ToolProfile,
    parameters_from_dict,
)

AREA = "area"
CONTOUR = "contour"
BRANCH = "branch"
DECOMPOSITION = "decomposition"
MERGE = "merge"


@dataclass(frozen=True)
class PlanRequest:
    """One requested instantiation: a family plus its parameter record.

    Parameters are plain dictionaries (``as_dict`` output) so a request can be
    written to JSON, compared, and recorded as an action payload. They are turned
    back into typed parameter objects by :func:`resolve_request`.
    """

    target_id: str
    family: str
    parameters: Dict[str, Any]
    plan_id: str = ""
    merge_group: Tuple[str, ...] = ()

    def as_dict(self) -> Dict[str, Any]:
        return {
            "target_id": str(self.target_id),
            "family": str(self.family),
            "parameters": dict(self.parameters),
            "plan_id": str(self.plan_id),
            "merge_group": list(self.merge_group),
        }


def resolve_request(
    request: PlanRequest, tool_profile: ToolProfile
) -> Dict[str, Any]:
    """Turn a request into the typed arguments of its instantiator.

    A refused instantiation raises :class:`ParametricGeometryError` from the
    generator; the caller records it. Nothing here substitutes defaults.
    """

    family = str(request.family)
    parameters = dict(request.parameters)
    if family == AREA:
        return {"params": parameters_from_dict({"kind": "area", **parameters})}
    if family == CONTOUR:
        return {"params": parameters_from_dict({"kind": "contour", **parameters})}
    if family == BRANCH:
        return {"params": parameters_from_dict({"kind": "branch", **parameters})}
    if family == DECOMPOSITION:
        return {
            "params": parameters_from_dict(
                {"kind": "decomposition", **parameters["decomposition"]}
            ),
            "area_params": parameters_from_dict(
                {"kind": "area", **parameters["area"]}
            ),
        }
    if family == MERGE:
        return {
            "params": parameters_from_dict({"kind": "merge", **parameters["merge"]}),
            "area_params": parameters_from_dict(
                {"kind": "area", **parameters["area"]}
            ),
        }
    raise ParametricGeometryError(f"unknown plan request family {family!r}")


def instantiate_request(
    request: PlanRequest,
    tool_profile: ToolProfile,
    *,
    region_mask: Optional[np.ndarray] = None,
    masks_by_target: Optional[Dict[str, np.ndarray]] = None,
    branch_paths: Optional[Sequence[Sequence[Sequence[int]]]] = None,
    allowed_region: Optional[np.ndarray] = None,
    origin_xy: Tuple[int, int] = (0, 0),
    alternative_group_id: Optional[str] = None,
    execution_role: str = ExecutionRole.ALTERNATIVE.value,
) -> MotionPlan:
    """Instantiate one request into a ``MotionPlan``."""

    resolved = resolve_request(request, tool_profile)
    # A caller-declared plan id wins; otherwise the plan id is derived from the
    # parameter record, so two requests for the same target and family get
    # distinct ids deterministically instead of colliding on a shared constant.
    plan_id = str(request.plan_id or "")
    key = PlanKey(
        target_id=str(request.target_id),
        plan_id=plan_id,
        alternative_group_id=alternative_group_id,
        origin_xy=tuple(origin_xy),
        execution_role=execution_role,
    )
    if request.family == AREA:
        return instantiate_area_plan(
            region_mask, resolved["params"], tool_profile, plan_key=key
        )
    if request.family == CONTOUR:
        return instantiate_contour_plan(
            region_mask, resolved["params"], tool_profile, plan_key=key
        )
    if request.family == BRANCH:
        if branch_paths is None:
            raise ParametricGeometryError(
                "a branch plan needs the kernel's branch_paths; none were supplied"
            )
        return instantiate_branch_plan(
            region_mask,
            resolved["params"],
            tool_profile,
            branch_paths=branch_paths,
            plan_key=key,
        )
    if request.family == DECOMPOSITION:
        return instantiate_decomposed_plan(
            region_mask,
            resolved["params"],
            resolved["area_params"],
            tool_profile,
            plan_key=key,
        ).plan
    if request.family == MERGE:
        if masks_by_target is None:
            raise ParametricGeometryError(
                "a merged plan needs the per-target masks; none were supplied"
            )
        return instantiate_merged_plan(
            masks_by_target,
            resolved["params"],
            resolved["area_params"],
            tool_profile,
            plan_key=key,
            allowed_region=allowed_region,
        ).plan
    raise ParametricGeometryError(f"unknown plan request family {request.family!r}")


@dataclass
class ParametricTaskSet:
    """The contract plus the per-target masks and refusals behind it."""

    task_set: CandidateTaskSet
    masks_by_target: Dict[str, np.ndarray]
    origins: Dict[str, Tuple[int, int]]
    refusals: List[Dict[str, Any]] = field(default_factory=list)

    def geometry_parameters(self) -> Dict[str, Dict[str, Any]]:
        """target_id -> the parameter record of the plan that was built."""

        result: Dict[str, Dict[str, Any]] = {}
        for target in self.task_set.targets:
            for plan in target.motion_plans:
                reference = plan.raw_descriptors.get("parametric_geometry_reference")
                if reference:
                    result.setdefault(str(target.target_id), dict(reference["parameters"]))
        return result

    def geometry_references(self) -> Dict[str, Dict[str, Any]]:
        """target_id -> the full reference a rebuild needs."""

        result: Dict[str, Dict[str, Any]] = {}
        for target in self.task_set.targets:
            for plan in target.motion_plans:
                reference = plan.raw_descriptors.get("parametric_geometry_reference")
                if reference:
                    result.setdefault(str(target.target_id), dict(reference))
        return result


def build_parametric_task_set(
    *,
    task_id: str,
    masks_by_target: Dict[str, np.ndarray],
    requests_by_target: Dict[str, Sequence[PlanRequest]],
    tool_profile: ToolProfile,
    origins: Optional[Dict[str, Tuple[int, int]]] = None,
    branch_paths: Optional[Dict[str, Sequence[Sequence[Sequence[int]]]]] = None,
    allowed_region: Optional[np.ndarray] = None,
    minimum_fraction: float = 1.0,
    coordinate_frame: str = "image_pixels",
    declared_profile: Optional[Dict[str, Any]] = None,
) -> ParametricTaskSet:
    """Instantiate every request, group the plans, and build the contract.

    A request that the geometry refuses is *not* silently dropped: it is recorded
    in ``refusals`` with the generator's reason. If every request for a target
    fails, that target is absent from the contract -- which is the honest answer,
    because a target with no instantiable geometry has no plan.
    """

    if not masks_by_target:
        raise ValueError("a parametric task set needs at least one target mask")
    origins = dict(origins or {})
    plans_by_target: Dict[str, List[MotionPlan]] = {}
    refusals: List[Dict[str, Any]] = []
    merge_groups: List[Tuple[str, ...]] = []
    for target_id in sorted(masks_by_target):
        region = np.asarray(masks_by_target[target_id], dtype=bool)
        if not region.any():
            raise ValueError(f"target {target_id!r} has an empty mask")
        origin = tuple(int(value) for value in origins.get(target_id, (0, 0)))
        group_id = f"{target_id}:geometry"
        built: List[MotionPlan] = []
        for request in requests_by_target.get(target_id, ()):
            if request.family == MERGE:
                merge_groups.append(tuple(request.merge_group))
            try:
                plan = instantiate_request(
                    request,
                    tool_profile,
                    region_mask=region,
                    masks_by_target=masks_by_target,
                    branch_paths=(branch_paths or {}).get(target_id),
                    allowed_region=allowed_region,
                    origin_xy=origin,
                    alternative_group_id=group_id,
                )
            except ParametricGeometryError as exc:
                refusals.append({**request.as_dict(), "reason": str(exc)})
                continue
            built.append(plan)
        if built:
            plans_by_target[target_id] = built

    targets: List[CleaningTaskRegion] = []
    constraints: List[CoverageConstraint] = []
    for target_id, plans in plans_by_target.items():
        region = np.asarray(masks_by_target[target_id], dtype=bool)
        origin = tuple(int(value) for value in origins.get(target_id, (0, 0)))
        if len(plans) == 1:
            # A single plan is not a choice: promote it to required so the
            # contract never claims a decision that does not exist.
            only = plans[0]
            plans = [
                MotionPlan(
                    plan_id=only.plan_id,
                    target_id=only.target_id,
                    primitive_type=only.primitive_type,
                    motion_units=only.motion_units,
                    execution_role=ExecutionRole.REQUIRED.value,
                    alternative_group_id=None,
                    coverage_geometry=only.coverage_geometry,
                    geometry_validity=only.geometry_validity,
                    raw_descriptors=only.raw_descriptors,
                )
            ]
        for plan in plans:
            plan.raw_descriptors["plan_coverage_pixels"] = int(
                coverage_area(plan.coverage_geometry)
            )
            plan.raw_descriptors["target_coverage_fraction"] = float(
                coverage_area(plan.coverage_geometry) / max(1, int(region.sum()))
            )
        targets.append(
            CleaningTaskRegion(
                target_id=str(target_id),
                region_geometry=coverage_geometry(region, origin),
                motion_plans=plans,
            )
        )
        best = max(
            float(plan.raw_descriptors.get("target_coverage_fraction", 0.0))
            for plan in plans
        )
        constraints.append(
            CoverageConstraint(
                constraint_id=f"coverage:{target_id}",
                target_id=str(target_id),
                minimum_fraction=float(min(float(minimum_fraction), best)),
                required_geometry={
                    "mask": region.copy(),
                    "origin_xy": [int(origin[0]), int(origin[1])],
                },
                description=(
                    "Cover this target to the fraction the best instantiated plan "
                    "reaches; the shortfall is a geometry limit, not a tradable decision."
                ),
            )
        )

    task_set = CandidateTaskSet(
        schema_version="candidate-task-set/2.1",
        task_id=str(task_id),
        coordinate_frame=str(coordinate_frame),
        coordinate_unit="px",
        tool_profile=tool_profile.as_dict() | {
            "effective_coverage_diameter_px": 2.0 * float(tool_profile.radius_px),
            "route_spacing_px": float(tool_profile.spacing_px),
        }
        | (
            # The contract's own tool profile is the authority on physical scale;
            # it is carried through so the encoder reads the declared calibration
            # rather than a number re-derived from the radius.
            {
                key: value
                for key, value in dict(declared_profile).items()
                if key not in tool_profile.as_dict()
            }
            if declared_profile
            else {}
        ),
        targets=targets,
        coverage_constraints=constraints,
        metadata={
            "generator": "parametric_geometry",
            "target_count": len(targets),
            "plan_count": sum(len(target.motion_plans) for target in targets),
            "merge_groups": [list(group) for group in merge_groups],
            "refusals": len(refusals),
        },
    )
    return ParametricTaskSet(
        task_set=task_set,
        masks_by_target={str(key): np.asarray(value, dtype=bool) for key, value in masks_by_target.items()},
        origins={str(key): tuple(int(v) for v in value) for key, value in origins.items()},
        refusals=refusals,
    )


def geometry_fields_from_plans(
    task_set: CandidateTaskSet,
    selected_plan_ids: Iterable[str],
    selected_unit_ids: Iterable[str],
) -> Dict[str, Any]:
    """The ``DecisionResult`` geometry fields implied by a selection.

    Everything here is read off the plans and units that were actually selected;
    nothing is re-derived. That is what keeps the geometry record and the
    executed units describing the same object.

    The geometry dictionaries are keyed by **plan_id**, not by target_id. One plan
    is one geometry, and a target may declare several geometries (that is the
    alternative group); keying by target would let two plans of the same target
    overwrite each other's record, and a rebuilt geometry would then describe a
    plan that was not the one priced.
    """

    selected_plans = set(str(plan_id) for plan_id in selected_plan_ids)
    selected_units = set(str(unit_id) for unit_id in selected_unit_ids)
    primitive_types: Dict[str, str] = {}
    geometry_parameters: Dict[str, Dict[str, Any]] = {}
    decompositions: Dict[str, str] = {}
    references: Dict[str, Dict[str, Any]] = {}
    directions: Dict[str, str] = {}
    merged: List[List[str]] = []
    for target in task_set.targets:
        for plan in target.motion_plans:
            if plan.plan_id not in selected_plans:
                continue
            reference = plan.raw_descriptors.get("parametric_geometry_reference")
            if reference:
                references[str(plan.plan_id)] = dict(reference)
                parameters = dict(reference.get("parameters", {}))
                geometry_parameters[str(plan.plan_id)] = parameters
                mode = str(parameters.get("effective_mode", "whole"))
                if "decomposition" in parameters:
                    decompositions[str(plan.plan_id)] = str(
                        dict(parameters["decomposition"]).get("mode", mode)
                    )
                if "merge" in parameters:
                    group = [
                        str(item)
                        for item in dict(parameters["merge"]).get("merge_group", [])
                    ]
                    if group and group not in merged:
                        merged.append(group)
            for unit in plan.motion_units:
                if unit.unit_id in selected_units:
                    primitive_types[unit.unit_id] = str(unit.primitive_family)
                    directions[unit.unit_id] = str(unit.motion_direction)
    return {
        "selected_primitive_types": primitive_types,
        "geometry_parameters": geometry_parameters,
        "selected_decompositions": decompositions,
        "merged_target_groups": merged,
        "motion_directions": directions,
        "generated_geometry_reference": references,
    }
