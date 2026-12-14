"""Deterministic geometry service for one program component.

``instantiate_component`` turns one ``(target/part, primitive, parameter record)``
into a real ``MotionPlan`` (units, direction variants, footprints, poses) by
calling the existing area / contour / branch generators.  It never picks a
best option, never costs, never orders.

``instantiate_program`` builds a whole ``ProgramGeometry`` from the records the
decision layer sampled.  ``rebuild_program`` does the same from a persisted
program reference, so a decision can be reproduced point for point.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from utils.workspace import coverage_for_route_segments

from ...contracts.enums import ExecutionRole
from cleaning.contracts.geometry import coverage_geometry
from ...contracts.motion_plan import MotionPlan
from ...contracts.motion_unit import MotionUnit
from ...contracts.pose import poses_from_polylines
from ..geometry_validator import validate_unit_geometry
from ..motion_plan_builder import build_plan_from_candidate
from ...decision.contracts.motion_program import ComponentGeometry
from .assembler import (
    instantiate_area_plan as _area_candidate,
    instantiate_branch_plan as _branch_candidate,
    instantiate_contour_plan as _contour_candidate,
)
from .merge import aligned_group_masks
from .parameters import (
    AreaGeometryParameters,
    BranchTraversalParameters,
    ContourGeometryParameters,
    ParametricGeometryError,
    PlanKey,
    ToolProfile,
    parameters_from_dict,
)


AREA = "area"
CONTOUR = "contour"
BRANCH = "branch"

_PRIMITIVE_CLASS = {
    AREA: "area_sweep",
    CONTOUR: "contour_follow",
    BRANCH: "branch_sweep",
}


def _origin(value) -> Tuple[int, int]:
    return (int(value[0]), int(value[1]))


def instantiate_component(
    *,
    plan_id: str,
    target_id: str,
    primitive: str,
    parameters: Dict[str, Any],
    region_mask: np.ndarray,
    origin: Tuple[int, int],
    tool_profile: ToolProfile,
    branch_paths: Optional[Sequence[Sequence[Sequence[int]]]] = None,
    masks_by_target: Optional[Dict[str, np.ndarray]] = None,
    origins_by_target: Optional[Dict[str, Tuple[int, int]]] = None,
    alternative_group_id: Optional[str] = None,
    execution_role: str = ExecutionRole.REQUIRED.value,
) -> ComponentGeometry:
    """Instantiate one primitive record into a ``MotionPlan``."""

    family = str(primitive)
    record = dict(parameters)
    key = PlanKey(
        target_id=str(target_id),
        plan_id=str(plan_id),
        alternative_group_id=alternative_group_id,
        origin_xy=_origin(origin),
        execution_role=str(execution_role),
    )
    mask = np.asarray(region_mask, dtype=bool)
    if family == AREA:
        params = parameters_from_dict({"kind": "area", **record})
        plan = _area_candidate(mask, params, tool_profile, plan_key=key)
    elif family == CONTOUR:
        params = parameters_from_dict({"kind": "contour", **record})
        plan = _contour_candidate(mask, params, tool_profile, plan_key=key)
    elif family == BRANCH:
        params = parameters_from_dict({"kind": "branch", **record})
        if not branch_paths:
            raise ParametricGeometryError(
                "a branch component needs the kernel's branch_paths; none were supplied"
            )
        plan = _branch_candidate(
            mask, params, tool_profile, branch_paths=branch_paths, plan_key=key
        )
    else:
        raise ParametricGeometryError(f"unknown primitive {family!r}")
    return ComponentGeometry(
        component_id=str(plan_id),
        target_ids=(str(target_id),),
        primitive=family,
        parameters=record,
        plan=plan,
        region_mask=mask,
        region_origin=_origin(origin),
        branch_paths=tuple(tuple(tuple(int(v) for v in p) for p in path) for path in (branch_paths or ())),
        coverage_px=int(np.asarray(plan.coverage_geometry["mask"], dtype=bool).sum()),
    )


def _assert_declared_component(domain, component) -> None:
    """Refuse an undeclared parameter record for an original-target scope.

    Merge regions, the contour residual and split parts are derived scopes and
    are exempt; the original target's whole-region and contour components must
    use records declared in ``domain.targets[target_id].primitives``.
    """

    if component.organization == "merge":
        return
    if component.decomposition == "contour_residual" and component.part_id == "residual":
        return
    target_id = str(component.target_ids[0]) if component.target_ids else ""
    target = getattr(domain, "targets", {}).get(target_id)
    if target is None:
        return
    if component.decomposition == "contour_residual" and component.part_id == "contour":
        family = "contour"
    elif component.decomposition and component.part_id:
        # Split parts are derived regions; only the primitive family is bound
        # to the declaration.
        if component.primitive not in target.primitives:
            raise ParametricGeometryError(
                f"primitive {component.primitive!r} is not declared for target {target_id!r}"
            )
        return
    else:
        family = str(component.primitive)
    metadata_keys = (
        "organization",
        "source_target_ids",
        "decomposition",
        "part_id",
        "scope_key",
    )
    candidate_parameters = {
        key: value
        for key, value in dict(component.parameters).items()
        if key not in metadata_keys
    }
    declared = target.primitives.get(family, ())
    if not any(dict(record) == candidate_parameters for record in declared):
        raise ParametricGeometryError(
            f"parameter record for primitive {family!r} is not declared in "
            f"planning_domain.targets[{target_id!r}].primitives"
        )


def remainder_after_coverage(
    region_mask: np.ndarray,
    origin: Tuple[int, int],
    coverage_record: Optional[Dict[str, Any]],
) -> Optional[Tuple[np.ndarray, Tuple[int, int]]]:
    """Tight crop of region pixels not touched by one tight coverage record."""

    if coverage_record is None or "mask" not in coverage_record:
        return None
    region = np.asarray(region_mask, dtype=bool)
    footprint = np.asarray(coverage_record["mask"], dtype=bool)
    fx, fy = _origin(coverage_record.get("origin_xy", origin))
    ox, oy = _origin(origin)
    dx, dy = fx - ox, fy - oy
    covered = np.zeros_like(region)
    height, width = region.shape
    y1, y2 = max(0, dy), min(height, dy + footprint.shape[0])
    x1, x2 = max(0, dx), min(width, dx + footprint.shape[1])
    if y2 > y1 and x2 > x1:
        covered[y1:y2, x1:x2] = footprint[
            y1 - dy : y1 - dy + (y2 - y1), x1 - dx : x1 - dx + (x2 - x1)
        ]
    remainder = np.logical_and(region, np.logical_not(covered))
    if not remainder.any():
        return None
    ys, xs = np.nonzero(remainder)
    y0, y1b = int(ys.min()), int(ys.max()) + 1
    x0, x1b = int(xs.min()), int(xs.max()) + 1
    return (
        np.ascontiguousarray(remainder[y0:y1b, x0:x1b]),
        (ox + x0, oy + y0),
    )


def subtract_contour_footprint(
    region_mask: np.ndarray,
    origin: Tuple[int, int],
    contour_plan: MotionPlan,
    *,
    tool_profile: ToolProfile,
) -> Optional[Tuple[np.ndarray, np.ndarray, Tuple[int, int]]]:
    """Remainder of ``region_mask`` after the contour's real tool footprint.

    Returns ``(remainder_mask, remainder_origin)`` in the input crop's frame,
    or ``None`` when the contour already covers the whole region.  This is the
    complement of a contour + remaining-interior combination: the remainder is
    what contour pixels did not reach, never a re-sweep of the full region.
    """

    region = np.asarray(region_mask, dtype=bool)
    geometry = contour_plan.coverage_geometry
    if not isinstance(geometry, dict) or "mask" not in geometry:
        raise ParametricGeometryError("contour plan carries no coverage geometry")
    footprint_local = np.asarray(geometry["mask"], dtype=bool)
    fx, fy = _origin(geometry.get("origin_xy", origin))
    ox, oy = _origin(origin)
    dx, dy = fx - ox, fy - oy
    covered = np.zeros_like(region)
    height, width = region.shape
    y1, y2 = max(0, dy), min(height, dy + footprint_local.shape[0])
    x1, x2 = max(0, dx), min(width, dx + footprint_local.shape[1])
    if y2 > y1 and x2 > x1:
        covered[y1:y2, x1:x2] = footprint_local[
            y1 - dy : y1 - dy + (y2 - y1), x1 - dx : x1 - dx + (x2 - x1)
        ]
    remainder = np.logical_and(region, np.logical_not(covered))
    if not remainder.any():
        return None
    # Keep the remaining demand in a tight crop so the geometry service does not
    # sweep empty pixels.  The requirement itself is still the original mask.
    ys, xs = np.nonzero(remainder)
    y0, y1b = int(ys.min()), int(ys.max()) + 1
    x0, x1b = int(xs.min()), int(xs.max()) + 1
    cropped = np.ascontiguousarray(remainder[y0:y1b, x0:x1b])
    return cropped, remainder, (ox + x0, oy + y0)


def instantiate_program(
    spec,
    domain,
    tool_profile: ToolProfile,
) -> "ProgramGeometry":
    """Instantiate a whole ``MotionProgram`` specification against its domain.

    ``spec`` is a pure-data program specification: organization + components,
    each with a primitive and a full parameter record.  Every component is
    instantiated for real; parts of a decomposition keep their own primitive and
    parameters, so mixed area/branch/contour programs are first-class.
    """

    components: List[ComponentGeometry] = []
    origin_map = domain.origin_map()
    derived: Dict[Tuple[str, str], Optional[Tuple[np.ndarray, Tuple[int, int]]]] = {}
    for component in spec.components:
        target_ids = tuple(str(item) for item in component.target_ids)
        if component.organization == "merge":
            masks, shared_origin = _merge_inputs(domain, target_ids)
            component_origin = shared_origin
            component_mask = masks
            primary_target = target_ids[0]
        elif component.decomposition == "contour_residual" and component.part_id == "residual":
            key = (str(component.target_ids[0]), str(component.decomposition))
            residual = derived.get(key)
            if residual is None:
                raise ParametricGeometryError(
                    "contour_residual residual component needs the contour component's derived region"
                )
            component_mask, component_origin = residual
            primary_target = str(component.target_ids[0])
        elif component.decomposition == "contour_residual" and component.part_id == "contour":
            component_mask = domain.region_mask(str(component.target_ids[0]))
            component_origin = origin_map.get(str(component.target_ids[0]), (0, 0))
            primary_target = str(component.target_ids[0])
        elif component.decomposition and component.part_id:
            region = domain.region_for(
                str(component.target_ids[0]), component.decomposition, component.part_id
            )
            component_mask = np.asarray(region["mask"], dtype=bool)
            component_origin = tuple(int(v) for v in region["origin_xy"])
            primary_target = str(component.target_ids[0])
        else:
            component_mask = domain.region_mask(str(component.target_ids[0]))
            component_origin = origin_map.get(str(component.target_ids[0]), (0, 0))
            primary_target = str(component.target_ids[0])
        branch_paths = domain.branch_paths(primary_target) if not component.part_id else ()
        _assert_declared_component(domain, component)
        plan_id = f"{spec.program_id}:{component.component_id}"
        plan = instantiate_component(
            plan_id=plan_id,
            target_id=primary_target,
            primitive=component.primitive,
            parameters=dict(component.parameters),
            region_mask=component_mask,
            origin=component_origin,
            tool_profile=tool_profile,
            branch_paths=branch_paths,
            alternative_group_id=f"{spec.program_id}:{component.component_id}:dir",
            execution_role=ExecutionRole.REQUIRED.value,
        )
        if component.decomposition == "contour_residual" and component.part_id == "contour":
            key = (primary_target, str(component.decomposition))
            contour_tight, contour_origin = tight_coverage(plan.plan.coverage_geometry)
            region_record = domain.region_for(primary_target)
            derived[key] = remainder_after_coverage(
                np.asarray(region_record["mask"], dtype=bool),
                tuple(region_record["origin_xy"]),
                coverage_geometry(contour_tight, contour_origin),
            )
        components.append(
            ComponentGeometry(
                component_id=str(component.component_id),
                target_ids=target_ids,
                primitive=str(component.primitive),
                parameters={
                    **dict(component.parameters),
                    "organization": str(component.organization),
                    "source_target_ids": list(target_ids),
                    "decomposition": str(component.decomposition),
                    "part_id": str(component.part_id),
                    "scope_key": str(component.scope_key),
                },
                plan=plan.plan,
                region_mask=component_mask,
                region_origin=component_origin,
                branch_paths=tuple(branch_paths),
                coverage_px=plan.coverage_px,
            )
        )
    from ...decision.contracts.motion_program import ProgramGeometry

    return ProgramGeometry(
        program_id=str(spec.program_id),
        organization=str(spec.organization),
        source_target_ids=tuple(str(item) for item in spec.source_target_ids),
        decomposition=str(spec.decomposition or ""),
        components=tuple(components),
        tool_profile=tool_profile.as_dict(),
        coverage_mask=_program_union_mask(components),
    )


def _merge_inputs(domain, target_ids: Sequence[str]) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Aligned union crop of a merge group (real source masks, origin aware)."""

    masks = {str(tid): domain.region_mask(str(tid)) for tid in target_ids}
    origins = domain.origin_map()
    aligned, origin = aligned_group_masks(masks, origins, list(target_ids))
    union = np.zeros_like(aligned[0], dtype=bool)
    for mask in aligned:
        union |= mask
    return union, origin


def tight_coverage(geometry: Dict[str, Any]) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Crop one coverage record to its own non-zero bounding box."""

    mask = np.asarray(geometry["mask"], dtype=bool)
    ox, oy = _origin(geometry.get("origin_xy", (0, 0)))
    if not mask.any():
        return np.zeros((0, 0), dtype=bool), (ox, oy)
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    return np.ascontiguousarray(mask[y0:y1, x0:x1]), (ox + x0, oy + y0)


def union_coverages(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Union of several tight/full coverage records in one common frame."""

    boxes = []
    for record in records:
        mask = np.asarray(record["mask"], dtype=bool)
        if not mask.any():
            continue
        ox, oy = _origin(record.get("origin_xy", (0, 0)))
        boxes.append((ox, oy, ox + mask.shape[1], oy + mask.shape[0], record))
    if not boxes:
        first = records[0] if records else coverage_geometry(np.zeros((0, 0), dtype=bool), (0, 0))
        return coverage_geometry(np.zeros((0, 0), dtype=bool), _origin(first.get("origin_xy", (0, 0))))
    x1 = min(box[0] for box in boxes)
    y1 = min(box[1] for box in boxes)
    x2 = max(box[2] for box in boxes)
    y2 = max(box[3] for box in boxes)
    union = np.zeros((y2 - y1, x2 - x1), dtype=bool)
    for ox, oy, _ex, _ey, record in boxes:
        mask = np.asarray(record["mask"], dtype=bool)
        dx, dy = ox - x1, oy - y1
        union[dy : dy + mask.shape[0], dx : dx + mask.shape[1]] |= mask
    return coverage_geometry(union, (x1, y1))


def _coverage_reaches_requirement(
    union: Dict[str, Any],
    requirement_mask: np.ndarray,
    requirement_origin: Tuple[int, int],
) -> bool:
    """Whether an origin-carrying coverage union covers every requirement px."""

    required = np.asarray(requirement_mask, dtype=bool)
    total = int(required.sum())
    if total <= 0:
        return True
    union_mask = np.asarray(union["mask"], dtype=bool)
    if not union_mask.any():
        return False
    ux, uy = _origin(union.get("origin_xy", (0, 0)))
    rx, ry = _origin(requirement_origin)
    # Project the union crop into the requirement frame.
    covered = np.zeros(required.shape, dtype=bool)
    dx = ux - rx
    dy = uy - ry
    y1, y2 = max(0, dy), min(required.shape[0], dy + union_mask.shape[0])
    x1, x2 = max(0, dx), min(required.shape[1], dx + union_mask.shape[1])
    if y2 > y1 and x2 > x1:
        covered[y1:y2, x1:x2] = union_mask[
            y1 - dy : y1 - dy + (y2 - y1), x1 - dx : x1 - dx + (x2 - x1)
        ]
    return int(np.logical_and(covered, required).sum()) >= total


def _program_union_mask(components: Sequence[ComponentGeometry]) -> Dict[str, Any]:
    """Union footprint of every component in one common frame."""

    if not components:
        return coverage_geometry(np.zeros((0, 0), dtype=bool), (0, 0))
    return union_coverages([component.plan.coverage_geometry for component in components])


_SHARED_PROBES: Dict[str, "GeometryProbeCache"] = {}


def shared_probe_cache(domain, tool_profile: ToolProfile) -> "GeometryProbeCache":
    """Process-level read-only geometry probe cache keyed by domain content."""

    digest = hashlib.sha1()
    for target_id in sorted(getattr(domain, "targets", {})):
        mask = domain.target_masks.get(target_id)
        if mask is not None:
            digest.update(target_id.encode("utf-8"))
            digest.update(str(tuple(mask.shape)).encode("ascii"))
            digest.update(np.ascontiguousarray(mask, dtype=np.uint8).tobytes())
        target = domain.targets[target_id]
        digest.update(
            json.dumps(
                {
                    "origin": list(target.origin_xy),
                    "branch": [list(map(list, path)) for path in target.branch_paths],
                    "primitives": target.primitives,
                    "decompositions": target.decompositions,
                },
                sort_keys=True,
                default=str,
            ).encode("utf-8")
        )
    digest.update(json.dumps(tool_profile.as_dict(), sort_keys=True).encode("utf-8"))
    key = digest.hexdigest()
    cached = _SHARED_PROBES.get(key)
    if cached is not None:
        return cached
    probe = GeometryProbeCache(domain, tool_profile)
    if len(_SHARED_PROBES) >= 8:
        _SHARED_PROBES.pop(next(iter(_SHARED_PROBES)))
    _SHARED_PROBES[key] = probe
    return probe


class GeometryProbeCache:
    """Read-only cache of deterministic geometry facts per component scope.

    Keyed by ``(scope_key, primitive, canonical parameters)`` and, whenever a
    region override is supplied, by the complete region identity
    ``(scope_key, shape, origin, mask digest, tool profile)``.  The cache is
    per problem (never shared across rollouts' decisions): it caches only what
    the deterministic generators produce from a declared region/params, never
    ownership, directions or order.

    Original-target scopes (the whole target and its declared decomposition
    parts) obey ``domain.targets[target_id].primitives``: the service exposes
    only the records the planning domain actually declared.  Derived scopes
    (merge aligned regions, the contour residual, split parts) are enumerated
    by their own deterministic rules and never pretend to be an original
    declaration.
    """

    def __init__(self, domain, tool_profile: ToolProfile) -> None:
        self.domain = domain
        self.tool_profile = tool_profile
        self._tool_key = json.dumps(
            tool_profile.as_dict(), sort_keys=True, separators=(",", ":")
        )
        self._components: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        self._upper: Dict[Tuple[Any, ...], Optional[Dict[str, Any]]] = {}
        self._records: Dict[Tuple[Any, ...], Dict[str, List[Dict[str, Any]]]] = {}

    def _region_identity(
        self, prefix: str, mask: np.ndarray, origin: Tuple[int, int]
    ) -> Tuple[Any, ...]:
        array = np.ascontiguousarray(np.asarray(mask, dtype=bool))
        digest = hashlib.sha256(array.tobytes()).hexdigest()
        return (
            str(prefix),
            tuple(int(v) for v in array.shape),
            (int(origin[0]), int(origin[1])),
            digest,
            self._tool_key,
        )

    def _target_declared(self, target_id: str) -> Dict[str, List[Dict[str, Any]]]:
        target = self.domain.targets.get(str(target_id))
        if target is None:
            return {}
        return {
            str(family): [dict(record) for record in (records or ())]
            for family, records in target.primitives.items()
        }

    def _is_original_scope(
        self,
        scope_key: str,
        target_id: str,
        decomposition: str,
        part_id: str,
        region_override,
    ) -> bool:
        if region_override is not None:
            return False
        if str(scope_key).startswith("merge:"):
            return False
        if decomposition == "contour_residual" and part_id == "residual":
            return False
        if decomposition == "contour_residual" and part_id == "contour":
            return True
        if decomposition and part_id:
            # Split parts are derived regions: they obey the declared primitive
            # families of their original target but are re-enumerated on the part.
            return False
        return str(target_id) in self.domain.targets

    @staticmethod
    def _param_key(primitive: str, parameters: Dict[str, Any]) -> str:
        import json

        return json.dumps(
            {"primitive": str(primitive), "parameters": parameters},
            sort_keys=True,
            default=str,
        )

    def _scope_inputs(self, scope_key: str, target_ids: Tuple[str, ...], decomposition="", part_id=""):
        if str(scope_key).startswith("merge:"):
            region = self.domain.merge_inputs(str(scope_key))
            return region["mask"], tuple(region["origin_xy"]), (), tuple(target_ids)
        if decomposition == "contour_residual" and part_id == "contour":
            target = self.domain.targets[str(target_ids[0])]
            return self.domain.region_mask(str(target_ids[0])), tuple(target.origin_xy), (), tuple(target_ids)
        if decomposition and part_id:
            region = self.domain.region_for(str(target_ids[0]), decomposition, part_id)
            return np.asarray(region["mask"], dtype=bool), tuple(region["origin_xy"]), (), tuple(target_ids)
        target_id = str(target_ids[0])
        target = self.domain.targets[target_id]
        return (
            self.domain.region_mask(target_id),
            tuple(target.origin_xy),
            self.domain.branch_paths(target_id),
            tuple(target_ids),
        )

    def probe(
        self,
        scope_key: str,
        target_id: str,
        primitive: str,
        parameters: Dict[str, Any],
        *,
        target_ids: Tuple[str, ...] = (),
        decomposition: str = "",
        part_id: str = "",
        region_override: Optional[Tuple[np.ndarray, Tuple[int, int]]] = None,
    ) -> Dict[str, Any]:
        """Instantiate once (probe id) and return feasibility + tight coverage."""

        override_identity: Optional[Tuple[Any, ...]] = None
        if region_override is not None:
            override_identity = self._region_identity(
                scope_key, region_override[0], tuple(region_override[1])
            )
            key = (
                override_identity,
                str(primitive),
                self._param_key(primitive, parameters),
            )
        else:
            key = (
                str(scope_key),
                str(decomposition),
                str(part_id),
                str(primitive),
                self._param_key(primitive, parameters),
            )
        cached = self._components.get(key)
        if cached is not None:
            return cached
        if region_override is not None:
            mask, origin = region_override[0], tuple(region_override[1])
            branch_paths: Tuple[Any, ...] = ()
            source_ids = tuple(target_ids or (target_id,))
        else:
            mask, origin, branch_paths, source_ids = self._scope_inputs(
                scope_key, tuple(target_ids or (target_id,)), decomposition, part_id
            )
        # Original-target scopes accept only parameters the planning domain
        # declared; anything else is an explicit refusal, never a silent plan.
        if self._is_original_scope(
            scope_key, target_id, decomposition, part_id, region_override
        ):
            metadata_keys = (
                "organization",
                "source_target_ids",
                "decomposition",
                "part_id",
                "scope_key",
            )
            candidate_parameters = {
                key: value for key, value in dict(parameters).items() if key not in metadata_keys
            }
            declared_family = self._target_declared(str(target_id)).get(str(primitive), ())
            if not any(dict(record) == candidate_parameters for record in declared_family):
                result = {
                    "feasible": False,
                    "reason": (
                        f"parameter record for primitive {primitive!r} is not declared "
                        f"in planning_domain.targets[{target_id!r}].primitives"
                    ),
                    "coverage": None,
                    "coverage_px": 0,
                    "plan": None,
                    "parameters": dict(parameters),
                    "primitive": str(primitive),
                    "scope_key": str(scope_key),
                    "target_id": str(target_id),
                }
                self._components[key] = result
                return result
        probe_plan_id = (
            f"probe:{scope_key}:{primitive}:"
            f"{hashlib.sha1(self._param_key(primitive, parameters).encode()).hexdigest()[:8]}"
        )
        try:
            component = instantiate_component(
                plan_id=probe_plan_id,
                target_id=str(target_id),
                primitive=str(primitive),
                parameters=dict(parameters),
                region_mask=mask,
                origin=origin,
                tool_profile=self.tool_profile,
                branch_paths=branch_paths,
            )
            tight_mask, tight_origin = tight_coverage(component.plan.coverage_geometry)
            result = {
                "feasible": True,
                "reason": "",
                "coverage": coverage_geometry(tight_mask, tight_origin),
                "coverage_px": int(component.coverage_px),
                "plan": component.plan,
                "parameters": dict(parameters),
                "primitive": str(primitive),
                "scope_key": str(scope_key),
                "target_id": str(target_id),
            }
        except ParametricGeometryError as exc:
            result = {
                "feasible": False,
                "reason": str(exc),
                "coverage": None,
                "coverage_px": 0,
                "plan": None,
                "parameters": dict(parameters),
                "primitive": str(primitive),
                "scope_key": str(scope_key),
                "target_id": str(target_id),
            }
        self._components[key] = result
        return result

    def iter_feasible_records(
        self,
        scope_key: str,
        target_id: str,
        *,
        target_ids: Tuple[str, ...] = (),
        decomposition: str = "",
        part_id: str = "",
        region_override: Optional[Tuple[np.ndarray, Tuple[int, int]]] = None,
        primitive: Optional[str] = None,
    ):
        """Yield feasible ``(primitive, parameters, probe)`` lazily, in order."""

        records = self.parameter_records(
            scope_key,
            target_id,
            target_ids=target_ids,
            decomposition=decomposition,
            part_id=part_id,
            region_override=region_override,
        )
        families = [primitive] if primitive else sorted(records)
        for family in families:
            for parameters in records.get(family, ()):
                probe = self.probe(
                    scope_key,
                    target_id,
                    family,
                    dict(parameters),
                    target_ids=target_ids,
                    decomposition=decomposition,
                    part_id=part_id,
                    region_override=region_override,
                )
                if probe["feasible"]:
                    yield family, dict(parameters), probe

    def scope_coverage_upper_bound(
        self,
        scope_key: str,
        target_id: str,
        *,
        target_ids: Tuple[str, ...] = (),
        decomposition: str = "",
        part_id: str = "",
        region_override: Optional[Tuple[np.ndarray, Tuple[int, int]]] = None,
        requirement_mask: Optional[np.ndarray] = None,
        requirement_origin: Optional[Tuple[int, int]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Union of probed feasible parameter coverages for one scope.

        Used only as an optimistic upper bound while a component is pending and
        stops probing as soon as the requirement is reached (or all records have
        been tried).  It is never treated as an achievable choice itself.

        The requirement comparison is origin-aligned: the union coverage keeps
        its own crop origin and is projected into the requirement's frame
        before the covered pixel count is compared with the requirement mask.
        """

        region_identity: Tuple[Any, ...] = ()
        if region_override is not None:
            region_identity = self._region_identity(
                scope_key, region_override[0], tuple(region_override[1])
            )
        requirement_identity: Tuple[Any, ...] = ()
        if requirement_mask is not None:
            required = np.ascontiguousarray(
                np.asarray(requirement_mask, dtype=bool)
            )
            origin = (0, 0) if requirement_origin is None else tuple(
                int(v) for v in requirement_origin
            )
            requirement_identity = (
                tuple(int(v) for v in required.shape),
                (int(origin[0]), int(origin[1])),
                hashlib.sha256(required.tobytes()).hexdigest(),
            )
            requirement_mask = required
        key = (
            str(scope_key),
            str(target_id),
            str(decomposition),
            str(part_id),
            region_identity,
            requirement_identity,
            "upper",
        )
        if key in self._upper:
            return self._upper[key]
        coverages = []
        for family, parameters, probe in self.iter_feasible_records(
            scope_key,
            target_id,
            target_ids=target_ids,
            decomposition=decomposition,
            part_id=part_id,
            region_override=region_override,
        ):
            if probe["coverage"] is not None:
                coverages.append(probe["coverage"])
                if requirement_mask is not None:
                    union = union_coverages(coverages)
                    reached = _coverage_reaches_requirement(
                        union,
                        requirement_mask,
                        (0, 0) if requirement_origin is None else requirement_origin,
                    )
                    if reached:
                        break
        result = union_coverages(coverages) if coverages else None
        self._upper[key] = result
        return result

    def parameter_records(
        self,
        scope_key: str,
        target_id: str,
        *,
        target_ids: Tuple[str, ...] = (),
        decomposition: str = "",
        part_id: str = "",
        region_override: Optional[Tuple[np.ndarray, Tuple[int, int]]] = None,
        primitives: Optional[Sequence[str]] = None,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Feasible parameter records for one scope, grouped by primitive.

        The original target (whole target and declared decomposition parts)
        consumes ``planning_domain.targets[target_id].primitives`` verbatim.
        Derived scopes (merge aligned regions, contour residual, split parts)
        enumerate their own deterministic records on their derived region and
        are marked as derived by their scope key.
        """

        cache_key: Tuple[Any, ...] = (
            str(scope_key),
            str(target_id),
            str(decomposition),
            str(part_id),
            self._tool_key,
        )
        if region_override is not None:
            cache_key = (
                *cache_key,
                self._region_identity(
                    scope_key, region_override[0], tuple(region_override[1])
                ),
            )
        wanted_filter = None if primitives is None else tuple(str(p) for p in primitives)
        if wanted_filter is not None:
            cache_key = (*cache_key, wanted_filter)
        cached = self._records.get(cache_key)
        if cached is not None:
            return {key: [dict(item) for item in value] for key, value in cached.items()}

        if region_override is not None:
            mask, origin = region_override[0], tuple(region_override[1])
            branch_paths: Tuple[Any, ...] = ()
            declared_families: Optional[Tuple[str, ...]] = None
        elif str(scope_key).startswith("merge:"):
            region = self.domain.merge_inputs(str(scope_key))
            mask, origin, branch_paths = region["mask"], tuple(region["origin_xy"]), ()
            declared_families = None
        elif decomposition == "contour_residual" and part_id == "contour":
            target = self.domain.targets[str(target_id)]
            mask, origin, branch_paths = (
                self.domain.region_mask(str(target_id)),
                tuple(target.origin_xy),
                (),
            )
            declared = self._target_declared(str(target_id))
            families = list(primitives) if primitives is not None else ["contour"]
            records = {}
            for family in families:
                entries = declared.get(str(family), ())
                if entries:
                    records[str(family)] = [dict(item) for item in entries]
            self._records[cache_key] = {
                key: [dict(item) for item in value] for key, value in records.items()
            }
            return {key: [dict(item) for item in value] for key, value in records.items()}
        elif decomposition and part_id:
            region = self.domain.region_for(str(target_id), decomposition, part_id)
            mask, origin, branch_paths = (
                np.asarray(region["mask"], dtype=bool),
                tuple(region["origin_xy"]),
                (),
            )
            target = self.domain.targets.get(str(target_id))
            declared_families = (
                tuple(sorted(target.primitives))
                if target is not None
                else None
            )
        else:
            target = self.domain.targets[str(target_id)]
            mask, origin, branch_paths = (
                self.domain.region_mask(str(target_id)),
                tuple(target.origin_xy),
                (),
            )
            declared_families = tuple(sorted(target.primitives))
            # Original target: use the declared records directly, never
            # re-enumerate.  This is the single authoritative domain.
            declared = self._target_declared(str(target_id))
            families = (
                list(primitives)
                if primitives is not None
                else sorted(declared)
            )
            records: Dict[str, List[Dict[str, Any]]] = {}
            for family in families:
                entries = declared.get(str(family), ())
                if entries:
                    records[str(family)] = [dict(item) for item in entries]
            self._records[cache_key] = {
                key: [dict(item) for item in value] for key, value in records.items()
            }
            return {key: [dict(item) for item in value] for key, value in records.items()}

        default_families = ["area", "branch", "contour"]
        wanted = (
            list(primitives)
            if primitives is not None
            else (
                [family for family in default_families if family in declared_families]
                if declared_families is not None
                else default_families
            )
        )
        records = {}
        for primitive in wanted:
            if declared_families is not None and primitive not in declared_families:
                continue
            if primitive == "area":
                from .area import area_parameter_records

                declared_records, _refused = area_parameter_records(mask, self.tool_profile)
            elif primitive == "branch":
                from .branch import branch_parameter_records

                declared_records, _refused = branch_parameter_records(branch_paths)
            elif primitive == "contour":
                from .contour import contour_parameter_records

                declared_records, _refused = contour_parameter_records(mask)
            else:
                raise ParametricGeometryError(f"unknown primitive {primitive!r}")
            if declared_records:
                records[primitive] = [dict(params) for params in declared_records]
        self._records[cache_key] = {
            key: [dict(item) for item in value] for key, value in records.items()
        }
        return {key: [dict(item) for item in value] for key, value in records.items()}



def rebuild_program(reference: Dict[str, Any], domain, tool_profile: ToolProfile):
    """Rebuild a program's geometry from its persisted reference.

    Reads only the record (organization, components, primitive parameters, tool
    profile) and the domain's masks/branches, then runs the same instantiators.
    A component may be a merge: its source targets are aligned through the
    domain's origins exactly like instantiation did.
    """

    from ...decision.contracts.motion_program import (
        ComponentSpec,
        ProgramSpec,
    )

    metadata_keys = (
        "organization",
        "source_target_ids",
        "decomposition",
        "part_id",
        "scope_key",
    )
    components = []
    for item in reference.get("components", []):
        raw_parameters = dict(item["parameters"])
        parameters = {
            key: value for key, value in raw_parameters.items() if key not in metadata_keys
        }
        components.append(
            ComponentSpec(
                component_id=str(item["component_id"]),
                organization=str(item.get("organization", "whole")),
                target_ids=tuple(str(t) for t in item["source_target_ids"]),
                primitive=str(item["primitive"]),
                parameters=parameters,
                decomposition=str(item.get("decomposition", "")),
                part_id=str(item.get("part_id", "")),
            )
        )
    spec = ProgramSpec(
        program_id=str(reference["program_id"]),
        organization=str(reference.get("organization", "whole")),
        source_target_ids=tuple(str(t) for t in reference.get("source_target_ids", [])),
        decomposition=reference.get("decomposition") or None,
        components=tuple(components),
    )
    return instantiate_program(spec, domain, tool_profile)
