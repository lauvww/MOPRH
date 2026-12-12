"""Candidate path program -> per-pass MotionUnits.

One candidate's ``path_polylines`` is a *program of passes*: each polyline is
one continuous sweep of the tool, and the straight move from the end of one
pass to the start of the next is a transfer the controller performs. Splitting
the candidate at that boundary is the granularity question of paper one: a
lawnmower area sweep with N strips is N executable units, not one blob.

Every footprint is computed with the frozen ``utils.workspace`` implementation
and intersected with the target mask, exactly like the candidate's own
coverage. Because the union of per-pass footprints is the candidate footprint
by construction, the units' union reproduces the candidate coverage exactly --
that is measured in the test suite, not assumed.

The single-point fallback (a compact target with no skeleton walk) is still a
unit: it is a real tool drop with no direction, so it gets no reverse variant.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from utils.workspace import (
    coverage_for_route_segments,
    polyline_length,
    polyline_turn_count,
)

from ..contracts.enums import ExecutionRole, MotionDirection
from ..contracts.geometry import coverage_geometry
from ..contracts.motion_unit import MotionUnit
from ..contracts.pose import poses_from_polylines
from .geometry_validator import validate_unit_geometry


def primitive_family(candidate_type: str) -> str:
    """Map the kernel's candidate type to one of the three primitive families."""

    value = str(candidate_type)
    if value == "branch_sweep":
        return "branch"
    if value == "contour_follow":
        return "contour"
    if value == "area_sweep":
        return "area"
    return value


def _globalize_primitive(primitive, origin):
    from utils.primitives import globalize_primitive_geometry

    return globalize_primitive_geometry(dict(primitive), origin)


def pass_descriptors(
    polylines: Sequence[Sequence[Sequence[int]]],
    *,
    radius_px: float,
) -> Dict[str, Any]:
    """Whole-program *travel* of one candidate: sweep and inter-pass moves.

    This is the plan-level accounting of the distance the tool travels: the
    polylines' sweep length plus the straight move between consecutive passes.
    It reproduces the frozen kernel's ``path_motion_breakdown`` on those two
    terms.

    It deliberately does **not** report turns or engagements. Those have
    exactly one owner each in this pipeline: a unit owns its turns (measured on
    the complete pass at the configured threshold, see
    :func:`unit_descriptors`), and a transition owns the entry engagement
    (measured at the true entry of the next unit, see
    ``cleaning.decision.transition_model``). Emitting them here as well would
    create a second accounting path whose numbers the plan builder would have
    to overwrite -- which is how a plan and its units drift apart.
    """

    lines = [line for line in polylines if line]
    sweep = float(sum(polyline_length(line) for line in lines))
    transfers = 0.0
    for previous, following in zip(lines, lines[1:]):
        transfers += float(
            np.hypot(
                float(following[0][0]) - float(previous[-1][0]),
                float(following[0][1]) - float(previous[-1][1]),
            )
        )
    return {
        "sweep_length_px": sweep,
        "transfer_length_px": transfers,
        "path_length_px": float(sweep + transfers),
        "action_count": int(sum(len(line) for line in lines)),
        "reposition_count": int(max(0, len(lines) - 1)),
    }


def unit_descriptors(
    line: Sequence[Sequence[int]],
    *,
    radius_px: float,
    turn_threshold_deg: float,
    pass_line: Optional[Sequence[Sequence[int]]] = None,
    is_pass_start: bool = True,
    pass_id: str = "",
    fragment_index: int = 0,
) -> Dict[str, Any]:
    """Execution components owned by ONE motion unit: sweep and its turns.

    A unit does not own a contact engagement and does not own the move to the
    next unit. Both are events *between* units, and both are priced by the
    transition model:

    * the engagement happens when the tool arrives at the unit, so it belongs
      to the incoming transition;
    * the move to the next unit's entry is a transfer, so it belongs to the
      outgoing transition.

    Billing either of them here would charge the same motion twice -- once
    inside the unit and once in the transition -- and would make a plan's cost
    depend on how finely its geometry happens to be split, which is a
    representation detail, not a fact about execution.

    Turns need the same care for the same reason. ``polyline_turn_count``
    resamples by run length starting at the polyline's first vertex, so
    counting a fragment on its own does not reproduce its share of the whole
    pass: cutting a straight program in two can *add* a turn at the cut. The
    turn count is therefore measured on the complete ``pass_line`` and
    attributed to the fragment that contains the pass's start
    (``is_pass_start``); later fragments of the same pass declare zero. The
    sum over fragments then equals the pass count exactly, for any cut, which
    is what makes a plan's cost independent of its split granularity.

    ``turn_threshold_deg`` is the configured payable-heading-change threshold,
    the same value the transition model charges hops with. Passing it in keeps
    a unit's in-pass turns and a hop's entry turn measured on one scale.
    """

    points = list(line)
    turns_source = list(pass_line) if pass_line is not None else points
    turns = (
        int(
            polyline_turn_count(
                turns_source,
                angle_threshold_deg=float(turn_threshold_deg),
                min_run_px=float(radius_px),
            )
        )
        if is_pass_start
        else 0
    )
    return {
        "sweep_length_px": float(polyline_length(points)),
        "turn_count": turns,
        "path_length_px": float(polyline_length(points)),
        "action_count": int(len(points)),
        "reposition_count": 0,
        "pass_id": str(pass_id),
        "fragment_index": int(fragment_index),
        "is_pass_start": bool(is_pass_start),
    }


def split_candidate_into_units(
    candidate,
    *,
    target_id: str,
    plan_id: str,
    path_origin_xy: Sequence[int],
    region_mask: np.ndarray,
    radius_px: float,
    turn_threshold_deg: float,
) -> List[MotionUnit]:
    """Split one candidate's pass program into one unit per polyline.

    Every unit is ``required`` inside its plan: executing the plan means
    executing all of these passes. Mutual exclusion happens between plans and
    between direction variants, never between the passes of one plan.
    """

    ox, oy = int(path_origin_xy[0]), int(path_origin_xy[1])
    mask = np.asarray(region_mask, dtype=bool)
    local_lines = [
        [[int(point[0]), int(point[1])] for point in line]
        for line in (candidate.path_polylines or [])
        if line
    ]
    if not local_lines:
        return []
    primitive = _globalize_primitive(candidate.primitive, (ox, oy))
    family = primitive_family(candidate.candidate_type)

    units: List[MotionUnit] = []
    for index, line in enumerate(local_lines):
        geometry_unit_id = f"{plan_id}:pass:{index:03d}"
        footprint, _bounds = coverage_for_route_segments(
            mask.shape, [{"action_points_xy": line}], radius_px
        )
        unit_coverage = np.logical_and(footprint, mask)
        global_line = [[point[0] + ox, point[1] + oy] for point in line]
        entry, exit_pose = poses_from_polylines([global_line])
        descriptors = unit_descriptors(
            line,
            radius_px=radius_px,
            turn_threshold_deg=turn_threshold_deg,
            pass_line=line,
            is_pass_start=True,
            pass_id=f"{plan_id}:pass:{index:03d}",
            fragment_index=0,
        )
        descriptors["pass_index"] = int(index)
        descriptors["pass_point_count"] = int(len(line))
        descriptors["coverage_pixels"] = int(unit_coverage.sum())
        unit = MotionUnit(
            unit_id=f"{geometry_unit_id}:forward",
            target_id=target_id,
            plan_id=plan_id,
            primitive_type=family,
            geometry={
                "pattern": str(candidate.pattern),
                "primitive": primitive,
                "path_polylines": [global_line],
                "coverage_origin_xy": [ox, oy],
            },
            entry_pose=entry,
            exit_pose=exit_pose,
            motion_direction=MotionDirection.FORWARD.value,
            coverage_geometry=coverage_geometry(unit_coverage, (ox, oy)),
            raw_descriptors=descriptors,
            execution_role=ExecutionRole.REQUIRED.value,
            alternative_group_id=f"{plan_id}:direction",
            variant_id="forward",
            geometry_unit_id=geometry_unit_id,
        )
        # One definition of "is this unit executable": the geometry validator
        # reads the same polylines, poses and coverage this unit already
        # declares. Repeating the checks here would let the two disagree.
        unit.geometry_validity = validate_unit_geometry(unit)
        units.append(unit)
    return units
