"""Assemble parametric geometry records into ``MotionPlan`` objects.

Three jobs, and only these three:

* **instantiate** one parameter record into a ``MotionPlan`` (the public
  ``instantiate_area_plan`` / ``instantiate_contour_plan`` /
  ``instantiate_branch_plan`` entry points);
* **enumerate** the discrete options that are feasible on a given region, so a
  decision layer can act on indices instead of coordinates;
* **compose** a decomposed plan: sweep each part, then declare the
  concatenation of the parts' pass programs as one plan, because "organise this
  target in four parts" is one complete way of covering the target, not four
  competing plans.

Plan construction itself is delegated to
``cleaning.primitives.motion_plan_builder.build_plan_from_candidate``, the same
function the frozen kernel's candidate pool goes through. Units, direction
variants, descriptors, validity and coverage therefore have exactly one
implementation for both paths.

Every instantiation is recorded in the plan's own descriptors under
``parametric_geometry_reference`` -- the family, the parameter record and the
tool profile -- which is what lets a ``DecisionResult`` rebuild the geometry
later and prove the rebuilt polylines are identical.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from utils.candidates import TrajectoryCandidate, _candidate_from_path

from ...contracts.enums import ExecutionRole
from ...contracts.motion_plan import MotionPlan
from .branch import (
    branch_parameter_candidates,
    default_branch_parameters,
    instantiate_branch_plan as _branch_candidate,
)
from .contour import (
    contour_parameter_candidates,
    default_contour_parameters,
    instantiate_contour_plan as _contour_candidate,
)
from .decomposition import decompose_region, parts_cover_region
from .area import (
    default_area_parameters,
    discrete_axis_candidates,
    instantiate_area_plan as _area_candidate,
    resolve_layout_for_region,
)
from .merge import MergeFeasibility, check_merge_feasibility, merged_region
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
from ..motion_plan_builder import build_plan_from_candidate

_AREA = "area"
_CONTOUR = "contour"
_BRANCH = "branch"
_DECOMPOSITION = "decomposition"
_MERGE = "merge"


@dataclass(frozen=True)
class GeometryOption:
    """One declared, measured geometry option for one target.

    ``feasible=False`` is a recorded measurement, not a missing entry: the
    action space can then say "this option exists and fails, for this reason",
    which is what makes a refusal auditable.
    """

    target_id: str
    family: str
    parameters: Dict[str, Any]
    plan_id: str
    feasible: bool
    reason: str = ""
    achieved_sweep_px: float = 0.0
    achieved_transfer_px: float = 0.0
    achieved_turns: int = 0
    achieved_coverage_px: int = 0
    decomposition_mode: str = "whole"
    part_index: int = -1

    def as_dict(self) -> Dict[str, Any]:
        return {
            "target_id": str(self.target_id),
            "family": str(self.family),
            "parameters": dict(self.parameters),
            "plan_id": str(self.plan_id),
            "feasible": bool(self.feasible),
            "reason": str(self.reason),
            "achieved_sweep_px": float(self.achieved_sweep_px),
            "achieved_transfer_px": float(self.achieved_transfer_px),
            "achieved_turns": int(self.achieved_turns),
            "achieved_coverage_px": int(self.achieved_coverage_px),
            "decomposition_mode": str(self.decomposition_mode),
            "part_index": int(self.part_index),
        }


@dataclass
class InstantiatedPlan:
    """A plan plus the record that rebuilds it."""

    plan: MotionPlan
    family: str
    parameters: Dict[str, Any]
    option: GeometryOption
    parts: List[np.ndarray] = field(default_factory=list)
    merge: Optional[MergeFeasibility] = None


def _reference(
    family: str,
    parameters: Dict[str, Any],
    tool_profile: ToolProfile,
    *,
    target_id: str = "",
    parts: Sequence[np.ndarray] = (),
    merge: Optional[MergeFeasibility] = None,
) -> Dict[str, Any]:
    """The exact record ``generated_geometry_reference`` carries.

    ``target_id`` is recorded in the reference itself so a record keyed by
    ``plan_id`` stays self-describing: rebuilding needs the plan's region mask, and
    looking that up through the plan would require the plan, which is precisely
    what the record is meant to reconstruct.
    """

    record: Dict[str, Any] = {
        "family": str(family),
        "target_id": str(target_id),
        "parameters": dict(parameters),
        "tool_profile": tool_profile.as_dict(),
    }
    if parts:
        record["parts"] = [
            {"shape": [int(part.shape[0]), int(part.shape[1])], "area_px": int(part.sum())}
            for part in parts
        ]
    if merge is not None:
        record["merge"] = merge.as_dict()
    return record


def _parameter_digest(parameters: Dict[str, Any]) -> str:
    """A short, stable digest of a parameter record.

    Plan ids are derived from it so two instantiations of the same family for the
    same target get distinct ids *deterministically*: the id is a function of what
    the geometry is, never of the order the generator happened to be called in. A
    counter would have made ids depend on call order, which would make a decoded
    decision unreproducible from its own record.
    """

    encoded = json.dumps(parameters, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha1(encoded).hexdigest()[:10]


def _key(
    plan_key: Optional[PlanKey],
    family: str,
    parameters: Optional[Dict[str, Any]] = None,
    *,
    suffix: str = "",
) -> PlanKey:
    """The plan identity an instantiation is written under."""

    base = PlanKey() if plan_key is None else plan_key
    if base.plan_id:
        plan_id = base.plan_id
    else:
        plan_id = f"{base.target_id}:parametric:{family}:{_parameter_digest(parameters or {})}"
    if suffix:
        plan_id = f"{plan_id}:{suffix}"
    return PlanKey(
        target_id=base.target_id,
        plan_id=plan_id,
        alternative_group_id=base.alternative_group_id,
        origin_xy=base.origin_xy,
        execution_role=base.execution_role,
    )


def _role(key: PlanKey) -> str:
    return str(key.execution_role or ExecutionRole.REQUIRED.value)


def instantiate_area_plan(
    region_mask: np.ndarray,
    params: AreaGeometryParameters,
    tool_profile: ToolProfile,
    *,
    plan_key: Optional[PlanKey] = None,
) -> MotionPlan:
    """One area-sweep ``MotionPlan`` for one declared parameter record."""

    key = _key(plan_key, _AREA, params.as_dict())
    candidate = _area_candidate(region_mask, params, tool_profile)
    return build_plan_from_candidate(
        candidate,
        target_id=key.target_id,
        plan_id=key.plan_id,
        region_mask=np.asarray(region_mask, dtype=bool),
        origin=key.origin_xy,
        radius_px=float(tool_profile.radius_px),
        turn_threshold_deg=float(tool_profile.turn_threshold_deg),
        alternative_group_id=key.alternative_group_id,
        execution_role=_role(key),
        candidate_reference=_reference(_AREA, params.as_dict(), tool_profile, target_id=key.target_id),
    )


def instantiate_contour_plan(
    region_mask: np.ndarray,
    params: ContourGeometryParameters,
    tool_profile: ToolProfile,
    *,
    plan_key: Optional[PlanKey] = None,
) -> MotionPlan:
    """One contour-follow ``MotionPlan`` for one declared parameter record."""

    key = _key(plan_key, _CONTOUR, params.as_dict())
    candidate = _contour_candidate(region_mask, params, tool_profile)
    return build_plan_from_candidate(
        candidate,
        target_id=key.target_id,
        plan_id=key.plan_id,
        region_mask=np.asarray(region_mask, dtype=bool),
        origin=key.origin_xy,
        radius_px=float(tool_profile.radius_px),
        turn_threshold_deg=float(tool_profile.turn_threshold_deg),
        alternative_group_id=key.alternative_group_id,
        execution_role=_role(key),
        candidate_reference=_reference(_CONTOUR, params.as_dict(), tool_profile, target_id=key.target_id),
    )


def instantiate_branch_plan(
    region_mask: np.ndarray,
    params: BranchTraversalParameters,
    tool_profile: ToolProfile,
    *,
    branch_paths: Sequence[Sequence[Sequence[int]]],
    plan_key: Optional[PlanKey] = None,
) -> MotionPlan:
    """One skeleton-traversal ``MotionPlan`` for one declared parameter record."""

    key = _key(plan_key, _BRANCH, params.as_dict())
    candidate = _branch_candidate(
        region_mask, params, tool_profile, branch_paths=branch_paths
    )
    return build_plan_from_candidate(
        candidate,
        target_id=key.target_id,
        plan_id=key.plan_id,
        region_mask=np.asarray(region_mask, dtype=bool),
        origin=key.origin_xy,
        radius_px=float(tool_profile.radius_px),
        turn_threshold_deg=float(tool_profile.turn_threshold_deg),
        alternative_group_id=key.alternative_group_id,
        execution_role=_role(key),
        candidate_reference=_reference(_BRANCH, params.as_dict(), tool_profile, target_id=key.target_id),
    )


def _compose_candidate(
    candidates: Sequence[TrajectoryCandidate],
    region_mask: np.ndarray,
    tool_profile: ToolProfile,
    *,
    pattern: str,
    primitive: Dict[str, Any],
) -> TrajectoryCandidate:
    """Concatenate several pass programs into one composite program.

    Each input program keeps its own polylines; the straight move from one
    program's last point to the next one's first point is a transfer the
    accounting already prices. No connector polyline is inserted, because
    inserting one would turn travel into contact.
    """

    polylines: List[List[List[int]]] = []
    anchor = None
    for candidate in candidates:
        for line in candidate.path_polylines:
            if line:
                polylines.append([[int(p[0]), int(p[1])] for p in line])
                if anchor is None:
                    anchor = [int(line[0][0]), int(line[0][1])]
    if not polylines or anchor is None:
        raise ParametricGeometryError("composite program has no passes")
    composed = _candidate_from_path(
        np.asarray(region_mask, dtype=bool),
        candidate_type=str(primitive.get("primitive_type", "area_sweep")),
        pattern=pattern,
        anchor_points=[anchor],
        path_polylines=polylines,
        primitive=primitive,
        radius_px=float(tool_profile.radius_px),
        spacing_px=float(tool_profile.spacing_px),
    )
    if composed is None:
        raise ParametricGeometryError("composite program produced no coverage")
    return composed


def instantiate_decomposed_plan(
    region_mask: np.ndarray,
    params: DecompositionParameters,
    area_params: AreaGeometryParameters,
    tool_profile: ToolProfile,
    *,
    plan_key: Optional[PlanKey] = None,
) -> InstantiatedPlan:
    """Sweep each part, then declare their concatenation as one plan.

    The parts partition the region exactly, so the composite plan's coverage is
    a superset of the union of the parts' own coverage and therefore covers the
    region at least as well as the same area parameters applied whole.
    """

    region = np.asarray(region_mask, dtype=bool)
    parts, effective = decompose_region(region, params, tool_profile)
    complete, difference = parts_cover_region(parts, region)
    if not complete:
        raise ParametricGeometryError(
            f"decomposition {params.mode!r} left {difference} region pixels unassigned; "
            "refusing to declare a lossy partition"
        )
    # Each part gets the layout *intent* re-resolved for its own geometry: a
    # part's long axis is not the region's long axis, so the record's axis key
    # cannot be applied verbatim. Start side, travel direction and strip order
    # do carry over unchanged.
    programs = [
        _area_candidate(
            part,
            resolve_layout_for_region(area_params, part, tool_profile),
            tool_profile,
        )
        for part in parts
    ]
    parameters = {
        "kind": "decomposition",
        "decomposition": params.as_dict(),
        "area": area_params.as_dict(),
        "effective_mode": effective,
        "part_count": len(parts),
    }
    key = _key(plan_key, _DECOMPOSITION, parameters)
    # The composite program keeps the first part's pattern. The part count and
    # the effective mode live in the geometry *record*, not in the primitive:
    # the primitive's globalisation contract only accepts known scalar keys,
    # and adding vocabulary there would mean the frozen exporter has to learn a
    # second dialect for composed programs.
    primitive = dict(programs[0].primitive)
    composed = _compose_candidate(
        programs,
        region,
        tool_profile,
        pattern=str(primitive.get("pattern", "lawnmower")),
        primitive=primitive,
    )
    reference = _reference(
        _DECOMPOSITION, parameters, tool_profile, target_id=key.target_id, parts=parts
    )
    plan = build_plan_from_candidate(
        composed,
        target_id=key.target_id,
        plan_id=key.plan_id,
        region_mask=region,
        origin=key.origin_xy,
        radius_px=float(tool_profile.radius_px),
        turn_threshold_deg=float(tool_profile.turn_threshold_deg),
        alternative_group_id=key.alternative_group_id,
        execution_role=_role(key),
        candidate_reference=reference,
    )
    option = GeometryOption(
        target_id=key.target_id,
        family=_DECOMPOSITION,
        parameters=dict(parameters),
        plan_id=plan.plan_id,
        feasible=True,
        achieved_sweep_px=float(composed.sweep_length_px),
        achieved_transfer_px=float(composed.transfer_length_px),
        achieved_turns=int(composed.turn_count),
        achieved_coverage_px=int(np.asarray(composed.coverage_mask, dtype=bool).sum()),
        decomposition_mode=effective,
    )
    return InstantiatedPlan(
        plan=plan, family=_DECOMPOSITION, parameters=parameters, option=option, parts=parts
    )


def instantiate_merged_plan(
    masks_by_target: Dict[str, np.ndarray],
    params: MergeParameters,
    area_params: AreaGeometryParameters,
    tool_profile: ToolProfile,
    *,
    plan_key: Optional[PlanKey] = None,
    origins: Optional[Dict[str, Tuple[int, int]]] = None,
    allowed_region: Optional[np.ndarray] = None,
) -> InstantiatedPlan:
    """One sweep across the targets of ``params.merge_group``.

    Source crops are aligned through their origins before the gap is measured or
    the union is taken.  The requirement is the exact union of the source masks
    (no morphological bridge); the adjacency gate requires the whole group's
    adjacency graph to be connected.
    """

    from .merge import aligned_group_masks

    feasibility = check_merge_feasibility(
        masks_by_target,
        params,
        tool_profile,
        origins=origins,
        allowed_region=allowed_region,
    )
    if not feasibility.feasible:
        raise ParametricGeometryError(
            f"merge {list(params.merge_group)} is infeasible: {feasibility.reason}"
        )
    aligned, shared_origin = aligned_group_masks(
        masks_by_target, origins, list(params.merge_group)
    )
    combined = np.zeros_like(aligned[0], dtype=bool)
    for mask in aligned:
        combined |= mask
    # The shared crop origin matches the first key's declared origin only when
    # the group shares a crop; keep the exact first-crop origin for the plan key.
    key_base = (
        PlanKey() if plan_key is None else plan_key
    )
    origin_xy = tuple(int(v) for v in key_base.origin_xy)
    if origin_xy == (0, 0):
        origin_xy = shared_origin
    key = _key(
        PlanKey(
            target_id=key_base.target_id,
            plan_id=key_base.plan_id,
            alternative_group_id=key_base.alternative_group_id,
            origin_xy=origin_xy,
            execution_role=key_base.execution_role,
        ),
        _MERGE,
        {"merge": params.as_dict(), "area": area_params.as_dict()},
    )
    parameters = {
        "kind": "merge",
        "merge": params.as_dict(),
        "area": area_params.as_dict(),
    }
    candidate = _area_candidate(
        combined, resolve_layout_for_region(area_params, combined, tool_profile), tool_profile
    )
    reference = _reference(
        _MERGE,
        parameters,
        tool_profile,
        target_id=key.target_id,
        merge=feasibility,
    )
    reference["items"] = [
        {
            "source_target_id": str(name),
            "mask_shape": [int(mask.shape[0]), int(mask.shape[1])],
            "origin_xy": [int(v) for v in shared_origin[:2]],
        }
        for name, mask in zip(params.merge_group, aligned)
    ]
    plan = build_plan_from_candidate(
        candidate,
        target_id=key.target_id,
        plan_id=key.plan_id,
        region_mask=combined,
        origin=shared_origin,
        radius_px=float(tool_profile.radius_px),
        turn_threshold_deg=float(tool_profile.turn_threshold_deg),
        alternative_group_id=key.alternative_group_id,
        execution_role=_role(key),
        candidate_reference=reference,
    )
    option = GeometryOption(
        target_id=key.target_id,
        family=_MERGE,
        parameters=dict(parameters),
        plan_id=plan.plan_id,
        feasible=True,
        achieved_sweep_px=float(candidate.sweep_length_px),
        achieved_transfer_px=float(candidate.transfer_length_px),
        achieved_turns=int(candidate.turn_count),
        achieved_coverage_px=int(np.asarray(candidate.coverage_mask, dtype=bool).sum()),
    )
    return InstantiatedPlan(
        plan=plan, family=_MERGE, parameters=parameters, option=option, merge=feasibility
    )


def _attempt(builder, *args, **kwargs) -> Tuple[Optional[MotionPlan], str]:
    """Run one instantiation, turning a refusal into a recorded reason."""

    try:
        return builder(*args, **kwargs), ""
    except ParametricGeometryError as exc:
        return None, str(exc)


def enumerate_area_options(
    region_mask: np.ndarray,
    tool_profile: ToolProfile,
    plan_key: PlanKey,
    *,
    step_deg: float = 30.0,
    include_layout_variants: bool = True,
) -> Tuple[List[InstantiatedPlan], List[GeometryOption]]:
    """Every feasible area option on this region, plus the refused ones.

    Layout variants (start side, travel direction, strip order) are only
    enumerated for the PCA long axis: the axis sweep is already six options, and
    multiplying all six by every layout would make the action space larger
    without adding a distinguishable decision. The layout variants are what
    make "same mask, different organisation" observable, which is the property
    the task requires evidence for.
    """

    plans: List[InstantiatedPlan] = []
    records: List[GeometryOption] = []
    base = dict(plan_key.as_dict())
    axes = discrete_axis_candidates(region_mask, tool_profile, step_deg=step_deg)
    if not axes:
        return plans, records
    default = default_area_parameters(region_mask, tool_profile)
    for index, axis in enumerate(axes):
        if not axis.feasible:
            records.append(
                GeometryOption(
                    target_id=base["target_id"],
                    family=_AREA,
                    parameters=AreaGeometryParameters(
                        sweep_axis_deg=axis.angle_deg, sweep_axis_key=axis.key
                    ).as_dict(),
                    plan_id=f"{base['plan_id']}:axis:{index}",
                    feasible=False,
                    reason=axis.reason,
                )
            )
            continue
        variants: List[AreaGeometryParameters] = [
            AreaGeometryParameters(
                sweep_axis_deg=axis.angle_deg,
                start_side="low",
                travel_direction="forward",
                strip_order="serpentine",
                sweep_axis_key=axis.key,
            )
        ]
        if include_layout_variants and axis.key == "pca_long":
            for start_side in ("low", "high"):
                for travel in ("forward", "reverse"):
                    for order in ("serpentine", "boustrophedon", "longest_first"):
                        variant = AreaGeometryParameters(
                            sweep_axis_deg=axis.angle_deg,
                            start_side=start_side,
                            travel_direction=travel,
                            strip_order=order,
                            sweep_axis_key=axis.key,
                        )
                        if variant.as_dict() not in [item.as_dict() for item in variants]:
                            variants.append(variant)
        for variant_index, variant in enumerate(variants):
            plan_id = (
                f"{base['plan_id']}:axis:{index}"
                if variant_index == 0
                else f"{base['plan_id']}:axis:{index}:layout:{variant_index}"
            )
            key = PlanKey(
                target_id=base["target_id"],
                plan_id=plan_id,
                alternative_group_id=base["alternative_group_id"],
                origin_xy=tuple(base["origin_xy"]),
                execution_role=base["execution_role"],
            )
            plan, reason = _attempt(
                instantiate_area_plan, region_mask, variant, tool_profile, plan_key=key
            )
            option = GeometryOption(
                target_id=base["target_id"],
                family=_AREA,
                parameters=variant.as_dict(),
                plan_id=plan_id,
                feasible=plan is not None,
                reason=reason,
                achieved_sweep_px=0.0 if plan is None else float(
                    plan.raw_descriptors.get("sweep_length_px", 0.0)
                ),
                achieved_transfer_px=0.0 if plan is None else float(
                    plan.raw_descriptors.get("transfer_length_px", 0.0)
                ),
                achieved_turns=0 if plan is None else int(
                    plan.raw_descriptors.get("turn_count", 0)
                ),
                achieved_coverage_px=0 if plan is None else int(
                    plan.coverage_geometry["mask"].sum()
                ),
            )
            records.append(option)
            if plan is not None:
                plans.append(
                    InstantiatedPlan(
                        plan=plan,
                        family=_AREA,
                        parameters=variant.as_dict(),
                        option=option,
                    )
                )
    return plans, records


def enumerate_contour_options(
    region_mask: np.ndarray, tool_profile: ToolProfile, plan_key: PlanKey
) -> Tuple[List[InstantiatedPlan], List[GeometryOption]]:
    """Every feasible contour option on this region, plus the refused ones."""

    plans: List[InstantiatedPlan] = []
    records: List[GeometryOption] = []
    base = dict(plan_key.as_dict())
    options = contour_parameter_candidates(region_mask)
    if not options:
        records.append(
            GeometryOption(
                target_id=base["target_id"],
                family=_CONTOUR,
                parameters=default_contour_parameters().as_dict(),
                plan_id=f"{base['plan_id']}:contour",
                feasible=False,
                reason="the region declares no loop with at least three vertices",
            )
        )
        return plans, records
    for index, variant in enumerate(options):
        plan_id = f"{base['plan_id']}:contour:{index}"
        key = PlanKey(
            target_id=base["target_id"],
            plan_id=plan_id,
            alternative_group_id=base["alternative_group_id"],
            origin_xy=tuple(base["origin_xy"]),
            execution_role=base["execution_role"],
        )
        plan, reason = _attempt(
            instantiate_contour_plan, region_mask, variant, tool_profile, plan_key=key
        )
        option = GeometryOption(
            target_id=base["target_id"],
            family=_CONTOUR,
            parameters=variant.as_dict(),
            plan_id=plan_id,
            feasible=plan is not None,
            reason=reason,
            achieved_sweep_px=0.0 if plan is None else float(
                plan.raw_descriptors.get("sweep_length_px", 0.0)
            ),
            achieved_transfer_px=0.0 if plan is None else float(
                plan.raw_descriptors.get("transfer_length_px", 0.0)
            ),
            achieved_turns=0 if plan is None else int(
                plan.raw_descriptors.get("turn_count", 0)
            ),
            achieved_coverage_px=0 if plan is None else int(
                plan.coverage_geometry["mask"].sum()
            ),
        )
        records.append(option)
        if plan is not None:
            plans.append(
                InstantiatedPlan(
                    plan=plan,
                    family=_CONTOUR,
                    parameters=variant.as_dict(),
                    option=option,
                )
            )
    return plans, records


def enumerate_branch_options(
    region_mask: np.ndarray,
    tool_profile: ToolProfile,
    plan_key: PlanKey,
    *,
    branch_paths: Sequence[Sequence[Sequence[int]]],
) -> Tuple[List[InstantiatedPlan], List[GeometryOption]]:
    """Every feasible skeleton-traversal option, plus the refused ones."""

    plans: List[InstantiatedPlan] = []
    records: List[GeometryOption] = []
    base = dict(plan_key.as_dict())
    options = branch_parameter_candidates(branch_paths)
    if not options:
        records.append(
            GeometryOption(
                target_id=base["target_id"],
                family=_BRANCH,
                parameters=default_branch_parameters().as_dict(),
                plan_id=f"{base['plan_id']}:branch",
                feasible=False,
                reason="the kernel declared no skeleton branch program",
            )
        )
        return plans, records
    for index, variant in enumerate(options):
        plan_id = f"{base['plan_id']}:branch:{index}"
        key = PlanKey(
            target_id=base["target_id"],
            plan_id=plan_id,
            alternative_group_id=base["alternative_group_id"],
            origin_xy=tuple(base["origin_xy"]),
            execution_role=base["execution_role"],
        )
        plan, reason = _attempt(
            instantiate_branch_plan,
            region_mask,
            variant,
            tool_profile,
            branch_paths=branch_paths,
            plan_key=key,
        )
        option = GeometryOption(
            target_id=base["target_id"],
            family=_BRANCH,
            parameters=variant.as_dict(),
            plan_id=plan_id,
            feasible=plan is not None,
            reason=reason,
            achieved_sweep_px=0.0 if plan is None else float(
                plan.raw_descriptors.get("sweep_length_px", 0.0)
            ),
            achieved_transfer_px=0.0 if plan is None else float(
                plan.raw_descriptors.get("transfer_length_px", 0.0)
            ),
            achieved_turns=0 if plan is None else int(
                plan.raw_descriptors.get("turn_count", 0)
            ),
            achieved_coverage_px=0 if plan is None else int(
                plan.coverage_geometry["mask"].sum()
            ),
        )
        records.append(option)
        if plan is not None:
            plans.append(
                InstantiatedPlan(
                    plan=plan,
                    family=_BRANCH,
                    parameters=variant.as_dict(),
                    option=option,
                )
            )
    return plans, records


def enumerate_decomposition_options(
    region_mask: np.ndarray,
    tool_profile: ToolProfile,
    plan_key: PlanKey,
    *,
    modes: Iterable[str] = ("split_by_constriction", "split_by_concavity"),
    max_parts: int = 4,
    min_part_area_px: int = 200,
) -> Tuple[List[InstantiatedPlan], List[GeometryOption]]:
    """Every feasible decomposition, plus the ones the geometry refused."""

    plans: List[InstantiatedPlan] = []
    records: List[GeometryOption] = []
    base = dict(plan_key.as_dict())
    area_params = default_area_parameters(region_mask, tool_profile)
    for mode in modes:
        params = DecompositionParameters(
            mode=str(mode),
            max_parts=int(max_parts),
            min_part_area_px=int(min_part_area_px),
        )
        plan_id = f"{base['plan_id']}:decomp:{mode}"
        key = PlanKey(
            target_id=base["target_id"],
            plan_id=plan_id,
            alternative_group_id=base["alternative_group_id"],
            origin_xy=tuple(base["origin_xy"]),
            execution_role=base["execution_role"],
        )
        try:
            instantiated = instantiate_decomposed_plan(
                region_mask, params, area_params, tool_profile, plan_key=key
            )
        except ParametricGeometryError as exc:
            records.append(
                GeometryOption(
                    target_id=base["target_id"],
                    family=_DECOMPOSITION,
                    parameters=params.as_dict(),
                    plan_id=plan_id,
                    feasible=False,
                    reason=str(exc),
                )
            )
            continue
        records.append(instantiated.option)
        plans.append(instantiated)
    return plans, records


def enumerate_merge_options(
    masks_by_target: Dict[str, np.ndarray],
    tool_profile: ToolProfile,
    plan_key: PlanKey,
    *,
    groups: Iterable[Sequence[str]],
    allowed_region: Optional[np.ndarray] = None,
) -> Tuple[List[InstantiatedPlan], List[GeometryOption]]:
    """Every feasible merge group, plus the refused ones with measured reasons."""

    plans: List[InstantiatedPlan] = []
    records: List[GeometryOption] = []
    base = dict(plan_key.as_dict())
    if not masks_by_target:
        return plans, records
    reference_mask = next(iter(masks_by_target.values()))
    area_params = default_area_parameters(np.asarray(reference_mask, dtype=bool), tool_profile)
    for group in groups:
        params = MergeParameters(merge_group=tuple(group))
        plan_id = f"{base['plan_id']}:merge:{'+'.join(params.merge_group)}"
        key = PlanKey(
            target_id=base["target_id"],
            plan_id=plan_id,
            alternative_group_id=base["alternative_group_id"],
            origin_xy=tuple(base["origin_xy"]),
            execution_role=base["execution_role"],
        )
        try:
            instantiated = instantiate_merged_plan(
                masks_by_target,
                params,
                area_params,
                tool_profile,
                plan_key=key,
                allowed_region=allowed_region,
            )
        except ParametricGeometryError as exc:
            records.append(
                GeometryOption(
                    target_id=base["target_id"],
                    family=_MERGE,
                    parameters=params.as_dict(),
                    plan_id=plan_id,
                    feasible=False,
                    reason=str(exc),
                )
            )
            continue
        records.append(instantiated.option)
        plans.append(instantiated)
    return plans, records


def rebuild_from_reference(
    reference: Dict[str, Any],
    region_mask: np.ndarray,
    *,
    plan_key: Optional[PlanKey] = None,
    branch_paths: Optional[Sequence[Sequence[Sequence[int]]]] = None,
    masks_by_target: Optional[Dict[str, np.ndarray]] = None,
    allowed_region: Optional[np.ndarray] = None,
) -> MotionPlan:
    """Rebuild the plan a ``generated_geometry_reference`` describes.

    This is the function that makes "the reference is sufficient" a testable
    claim rather than a promise: it reads only the record (family, parameter
    dictionaries, tool profile) plus the region mask, and re-runs the same
    instantiation. Any drift in the generator shows up as a polylines mismatch.
    """

    family = str(reference.get("family", ""))
    parameters = dict(reference.get("parameters", {}))
    tool_profile = (
        ToolProfile.from_dict(reference["tool_profile"])
        if "tool_profile" in reference
        else None
    )
    if tool_profile is None:
        raise ParametricGeometryError(
            "the geometry reference carries no tool_profile; rebuilding would need "
            "the calibration the geometry was generated against"
        )
    key = plan_key
    if family == _AREA:
        params = parameters_from_dict({"kind": "area", **parameters})
        return instantiate_area_plan(region_mask, params, tool_profile, plan_key=key)
    if family == _CONTOUR:
        params = parameters_from_dict({"kind": "contour", **parameters})
        return instantiate_contour_plan(region_mask, params, tool_profile, plan_key=key)
    if family == _BRANCH:
        if branch_paths is None:
            raise ParametricGeometryError(
                "rebuilding a branch plan needs the kernel's branch_paths"
            )
        params = parameters_from_dict({"kind": "branch", **parameters})
        return instantiate_branch_plan(
            region_mask, params, tool_profile, branch_paths=branch_paths, plan_key=key
        )
    if family == _DECOMPOSITION:
        decomposition = parameters_from_dict({"kind": "decomposition", **parameters["decomposition"]})
        area = parameters_from_dict({"kind": "area", **parameters["area"]})
        return instantiate_decomposed_plan(
            region_mask, decomposition, area, tool_profile, plan_key=key
        ).plan
    if family == _MERGE:
        if masks_by_target is None:
            raise ParametricGeometryError(
                "rebuilding a merged plan needs the per-target masks"
            )
        merge = parameters_from_dict({"kind": "merge", **parameters["merge"]})
        area = parameters_from_dict({"kind": "area", **parameters["area"]})
        origins = None
        if isinstance(reference.get("items"), list):
            origins = {}
            for item in reference["items"]:
                target = str(item.get("source_target_id", ""))
                origin = item.get("origin_xy", [0, 0])
                if target:
                    origins[target] = (int(origin[0]), int(origin[1]))
        return instantiate_merged_plan(
            masks_by_target,
            merge,
            area,
            tool_profile,
            plan_key=key,
            origins=origins,
            allowed_region=allowed_region,
        ).plan
    raise ParametricGeometryError(f"unknown parametric geometry family {family!r}")
