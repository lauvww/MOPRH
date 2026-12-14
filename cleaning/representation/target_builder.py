from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from ..contracts.candidate_task_set import CandidateTaskSet, CoverageConstraint
from ..contracts.cleaning_task import CleaningTaskRegion
from ..primitives.candidate_generator import generate
from ..primitives.motion_plan_builder import build_motion_plans
from .geometry_descriptors import overlap_count
from .region_constraint import region_geometry
from .topology_analyzer import topology_features


def _fallback_plan(
    target_id: str,
    route: dict,
    *,
    radius_px: float,
    turn_threshold_deg: float,
):
    """A target the kernel could only describe as a skeleton walk.

    The kernel returns ``fallback_path_polylines`` when it has no candidate
    object (degenerate target). Those points are still real executable
    geometry, so they become one plan whose units are split at the same pass
    boundaries -- never silently dropped, and never re-costed here.
    """

    from ..contracts.enums import ExecutionRole
    from ..contracts.geometry import coverage_geometry
    from ..contracts.motion_plan import MotionPlan
    from ..contracts.motion_unit import MotionUnit
    from ..contracts.pose import poses_from_polylines
    from ..primitives.geometry_validator import validate_unit_geometry
    from ..primitives.motion_plan_builder import plan_execution_descriptors
    from ..primitives.motion_unit_builder import unit_descriptors
    from utils.workspace import coverage_for_route_segments

    region_mask = np.asarray(route["route_mask"], dtype=bool)
    origin = tuple(int(v) for v in route.get("coverage_origin_xy", (0, 0)))
    # ``fallback_path_polylines`` is already in image coordinates (the kernel
    # globalized it); its mask is the local crop. Convert once, into the local
    # frame, and globalize only when the unit geometry is built.
    polylines = [
        [[int(p[0]) - origin[0], int(p[1]) - origin[1]] for p in line]
        for line in route.get("fallback_path_polylines") or []
        if line
    ]
    if not polylines:
        return []
    plan_id = f"{target_id}:plan:fallback"
    units = []
    covered = np.zeros(region_mask.shape, dtype=bool)
    for index, line in enumerate(polylines):
        geometry_id = f"{plan_id}:pass:{index:03d}"
        footprint, _bounds = coverage_for_route_segments(
            region_mask.shape, [{"action_points_xy": line}], radius_px
        )
        unit_coverage = np.logical_and(footprint, region_mask)
        covered |= unit_coverage
        global_line = [[p[0] + origin[0], p[1] + origin[1]] for p in line]
        entry, exit_pose = poses_from_polylines([global_line])
        descriptors = unit_descriptors(
            line,
            radius_px=radius_px,
            turn_threshold_deg=turn_threshold_deg,
            pass_line=line,
            is_pass_start=True,
            pass_id=geometry_id,
            fragment_index=0,
        )
        descriptors["pass_index"] = int(index)
        descriptors["coverage_pixels"] = int(unit_coverage.sum())
        unit = MotionUnit(
            unit_id=f"{geometry_id}:forward",
            target_id=target_id,
            plan_id=plan_id,
            primitive_type="branch",
            geometry={
                "pattern": "skeleton_fallback",
                "path_polylines": [global_line],
                "coverage_origin_xy": [origin[0], origin[1]],
            },
            entry_pose=entry,
            exit_pose=exit_pose,
            coverage_geometry=coverage_geometry(unit_coverage, origin),
            raw_descriptors=descriptors,
            execution_role=ExecutionRole.REQUIRED.value,
            variant_id="forward",
            geometry_unit_id=geometry_id,
            alternative_group_id=f"{plan_id}:direction",
        )
        unit.geometry_validity = validate_unit_geometry(unit)
        units.append(unit)
    descriptors = plan_execution_descriptors(
        polylines,
        units,
        radius_px=radius_px,
        turn_threshold_deg=turn_threshold_deg,
    )
    descriptors.update({"pattern": "skeleton_fallback", "candidate_type": "branch_sweep"})
    return [
        MotionPlan(
            plan_id=plan_id,
            target_id=target_id,
            primitive_type="branch",
            motion_units=units,
            execution_role=ExecutionRole.REQUIRED.value,
            alternative_group_id=None,
            coverage_geometry=coverage_geometry(covered, origin),
            raw_descriptors=descriptors,
        )
    ]


def build_candidate_task_set(
    mask: np.ndarray,
    settings,
    *,
    task_id: Optional[str] = None,
    turn_threshold_deg: Optional[float] = None,
) -> CandidateTaskSet:
    """Create paper one's artifact from a final mask and the tool calibration.

    The frozen geometry kernel supplies the candidate pool; this function only
    translates it into the contract (targets, plans, units) and attaches the
    geometry facts each item declares about itself. No cost, rank or order is
    produced here.

    ``turn_threshold_deg`` is the configured payable-heading-change threshold.
    It is used to measure the turns a pass contains; the decision layer measures
    its hops with the same value. When omitted it is read from the config tree,
    so the CLI and the tests cannot silently use two different thresholds.
    """

    if turn_threshold_deg is None:
        from ..configuration import load_turn_threshold_degrees

        turn_threshold_deg = load_turn_threshold_degrees()

    binary = np.asarray(mask, dtype=bool)
    radius_px = float(settings.effective_coverage_diameter_px) / 2.0
    routes = generate(binary, settings, task_id=task_id)
    targets: List[CleaningTaskRegion] = []
    coverage_constraints: List[CoverageConstraint] = []
    domain_targets: List[Dict[str, object]] = []
    for index, route in enumerate(routes):
        target_id = f"target:{index:04d}"
        region_mask = np.asarray(route["route_mask"], dtype=bool)
        origin = tuple(int(v) for v in route.get("coverage_origin_xy", (0, 0)))
        plans = build_motion_plans(
            target_id, route, radius_px=radius_px,
            turn_threshold_deg=float(turn_threshold_deg),
            alternative_group_id=f"{target_id}:plan",
        )
        if not plans:
            plans = _fallback_plan(
                target_id,
                route,
                radius_px=radius_px,
                turn_threshold_deg=float(turn_threshold_deg),
            )
        units = [unit for plan in plans for unit in plan.motion_units]
        target_area = int(region_mask.sum())
        # Each unit declares what share of its target it reaches. This is a
        # geometry fact measured once here, so the decision layer never has to
        # re-derive coverage and can never disagree with the representation.
        for unit in units:
            coverage = unit.coverage_geometry
            fraction = 0.0
            if isinstance(coverage, dict) and "mask" in coverage:
                fraction = float(
                    overlap_count(region_mask, origin, coverage["mask"], coverage["origin_xy"])
                ) / float(max(1, target_area))
            unit.raw_descriptors = {
                **unit.raw_descriptors,
                "target_coverage_fraction": float(fraction),
            }
        for plan in plans:
            plan.raw_descriptors["target_coverage_fraction"] = _plan_coverage_fraction(
                plan, region_mask, origin, target_area
            )
        reachable = max(
            (float(plan.raw_descriptors.get("target_coverage_fraction", 0.0)) for plan in plans),
            default=0.0,
        )
        domain_targets.append(
            {
                "target_id": target_id,
                "mask": region_mask,
                "origin_xy": [int(origin[0]), int(origin[1])],
                "branch_paths": [
                    [[int(p[0]), int(p[1])] for p in path]
                    for path in (route.get("branch_path_polylines") or [])
                ],
            }
        )
        targets.append(
            CleaningTaskRegion(
                target_id=target_id,
                region_geometry=region_geometry(region_mask, origin),
                topology_features={
                    **topology_features(region_mask),
                    "bbox_xyxy_image": [int(v) for v in origin]
                    + [
                        int(origin[0] + region_mask.shape[1] - 1),
                        int(origin[1] + region_mask.shape[0] - 1),
                    ],
                },
                coverage_requirement={
                    "target_area_px": target_area,
                    "minimum_fraction": float(reachable),
                    "coverage_shortfall_px": int(round((1.0 - reachable) * target_area)),
                    "coordinate_unit": "px",
                },
                motion_plans=plans,
            )
        )
        coverage_constraints.append(
            CoverageConstraint(
                constraint_id=f"coverage:{target_id}",
                target_id=target_id,
                minimum_fraction=float(reachable),
                required_geometry={
                    "mask": region_mask.copy(),
                    "origin_xy": [origin[0], origin[1]],
                },
                description=(
                    "Cover this target mask to the fraction the best plan reaches; "
                    "the shortfall is a representation limit, not a tradable decision."
                ),
            )
        )
    from .domain_builder import build_planning_domain

    tool_profile = {
        "hardware_profile": settings.hardware_profile,
        "tool_effective_coverage_diameter_mm": float(settings.tool_effective_coverage_diameter_mm),
        "deployment_mm_per_px": float(settings.deployment_mm_per_px),
        "effective_coverage_diameter_px": float(settings.effective_coverage_diameter_px),
        "route_spacing_px": float(settings.route_spacing_px),
        "turn_threshold_deg": float(turn_threshold_deg),
    }
    planning_domain = build_planning_domain(
        task_id=str(task_id or "mask-task"),
        targets=domain_targets,
        tool_profile=tool_profile,
    )
    return CandidateTaskSet(
        schema_version="candidate-task-set/2.1",
        task_id=str(task_id or "mask-task"),
        coordinate_frame="image_pixels",
        coordinate_unit="px",
        tool_profile=tool_profile,
        targets=targets,
        coverage_constraints=coverage_constraints,
        planning_domain=planning_domain,
        metadata={
            "generator": "frozen_geometry_kernel",
            "target_count": len(targets),
            "plan_count": sum(len(target.motion_plans) for target in targets),
            "unit_count": sum(len(target.motion_units) for target in targets),
        },
    )


def _plan_coverage_fraction(plan, region_mask, origin, target_area: int) -> float:
    coverage = plan.coverage_geometry
    if not isinstance(coverage, dict) or "mask" not in coverage:
        return 0.0
    return float(overlap_count(region_mask, origin, coverage["mask"], coverage["origin_xy"])) / float(
        max(1, target_area)
    )
