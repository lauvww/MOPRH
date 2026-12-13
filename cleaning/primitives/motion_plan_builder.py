"""Candidate -> MotionPlan: one complete coverage organisation per candidate.

The kernel's candidate pool is a pool of *plans*, not a pool of competing
units. Each candidate organises the whole target its own way (skeleton
traversal, contour follow, lawnmower strips, ...), and choosing between those
organisations is paper two's decision. Inside one plan nothing competes: all
of its passes execute.

Plans that describe the *same target* are mutually exclusive alternatives, so
they share one ``alternative_group_id``. A target with a single candidate
still gets a plan; it carries ``required`` instead of a one-member group,
because a "choice" with nothing to choose between is not a choice.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from ..contracts.enums import ExecutionRole
from ..contracts.geometry import coverage_area, coverage_geometry
from ..contracts.motion_plan import MotionPlan
from ..contracts.pose import CONTIGUOUS_EPSILON_PX, continues_motion_pass
from ..representation.geometry_descriptors import candidate_descriptors
from .motion_unit_builder import pass_descriptors, primitive_family, split_candidate_into_units
from .variant_builder import build_direction_variants
from .geometry_validator import validate_plan_geometry


def _plan_id_fragment(candidate, index: int) -> str:
    pattern = str(getattr(candidate, "pattern", "") or "candidate")
    return f"{index:03d}-{pattern}"


def _hop_events(forward_units, turn_threshold_deg: float):
    """Heading changes and engagements the plan performs *between* its passes.

    Turns are measured here rather than per unit so a plan's turn count
    describes the motion the controller must actually perform: entering each
    new strip requires a heading change, even when the tool stays on the
    surface across the U-turn.

    ``turn_threshold_deg`` is the configured payable-heading-change threshold,
    the same one the transition model prices hops with. It is passed in rather
    than hard-coded so a calibration change cannot make the plan declare a
    different number of turns than the decision charges.
    """

    import math

    threshold_rad = math.radians(float(turn_threshold_deg))
    entry_turns = 0
    entry_switches = 0
    for source, target in zip(forward_units, forward_units[1:]):
        if source.exit_pose is None or target.entry_pose is None:
            continue
        if continues_motion_pass(
            source.fragment_key, target.fragment_key, source.exit_pose, target.entry_pose
        ):
            continue
        distance = math.hypot(
            target.entry_pose.x - source.exit_pose.x,
            target.entry_pose.y - source.exit_pose.y,
        )
        if distance > CONTIGUOUS_EPSILON_PX:
            entry_switches += 1
        if (
            source.exit_pose.heading_rad is not None
            and target.entry_pose.heading_rad is not None
        ):
            delta = (
                target.entry_pose.heading_rad - source.exit_pose.heading_rad + math.pi
            ) % (2 * math.pi) - math.pi
            if abs(delta) > 1e-12 and abs(delta) >= threshold_rad:
                entry_turns += 1
    return entry_turns, entry_switches


def plan_execution_descriptors(
    local_lines,
    forward_units,
    *,
    radius_px: float,
    turn_threshold_deg: float,
) -> Dict[str, object]:
    """One plan's declared execution components, from its own units and hops.

    This is the only place a plan's sweep / transfer / turn / engagement
    numbers are produced, so a plan built from kernel candidates and a plan
    built from the degenerate fallback geometry cannot be accounted twice in
    two different ways.
    """

    descriptors = pass_descriptors(local_lines, radius_px=radius_px)
    entry_turns, entry_switches = _hop_events(forward_units, turn_threshold_deg)
    # Turns: the units own what happens inside a pass, the hops own what it
    # takes to enter the next one. Summing the units' declared turns (not
    # recomputing them here) is what makes "a plan is the sum of its units"
    # exact by construction instead of approximately true.
    in_pass_turns = sum(int(unit.raw_descriptors["turn_count"]) for unit in forward_units)
    descriptors["turn_count"] = int(in_pass_turns + entry_turns)
    # Engagements: the entry that puts the tool on the surface, plus one for
    # every hand-off that leaves a real gap. A degenerate single-point target
    # still has its entry engagement, so it can never cost nothing.
    descriptors["contact_switch_count"] = int(entry_switches) + (1 if forward_units else 0)
    descriptors["pass_count"] = int(len(local_lines))
    return descriptors


def build_motion_plans(
    target_id: str,
    route: dict,
    *,
    radius_px: float,
    turn_threshold_deg: float,
    alternative_group_id: Optional[str] = None,
) -> List[MotionPlan]:
    """Turn every kernel candidate of one target into one MotionPlan.

    Each plan's units are produced by splitting the candidate at pass
    boundaries, and (when the geometry allows it) each unit gains a reverse
    direction variant sharing its ``geometry_unit_id``.
    """

    region_mask = np.asarray(route["route_mask"], dtype=bool)
    origin = tuple(int(value) for value in route.get("coverage_origin_xy", (0, 0)))
    candidates = list(route.get("trajectory_candidate_objects") or [])
    group_id = alternative_group_id or f"{target_id}:plan"
    plans: List[MotionPlan] = []
    for index, candidate in enumerate(candidates):
        plan_id = f"{target_id}:plan:{_plan_id_fragment(candidate, index)}"
        units = split_candidate_into_units(
            candidate,
            target_id=target_id,
            plan_id=plan_id,
            path_origin_xy=origin,
            region_mask=region_mask,
            radius_px=radius_px,
            turn_threshold_deg=turn_threshold_deg,
        )
        variants = []
        for unit in units:
            variants.extend(
                build_direction_variants(
                    unit, radius_px=radius_px, region_mask=region_mask
                )
            )
        units = variants
        plan_coverage = coverage_geometry(
            np.asarray(candidate.coverage_mask, dtype=bool), origin
        )
        # The plan's cost components are derived from its own passes plus the
        # straight moves between them, so a plan and its units always agree.
        # The kernel's candidate-level accounting is kept alongside as an audit
        # reference; using it as the plan cost would price travel the units do
        # not perform.
        local_lines = [
            [[int(point[0]), int(point[1])] for point in line]
            for line in (candidate.path_polylines or [])
            if line
        ]
        # The kernel bills a U-turn between adjacent strips as a *contact
        # switch*; this pipeline bills it as a turn (the tool stays on the
        # surface), so the two numbers differ by a declared convention, not by
        # an error. Both are kept: the kernel values stay in
        # ``kernel_candidate_descriptors`` for reconciliation.
        forward_units = sorted(
            (unit for unit in units if unit.variant_id == "forward"),
            key=lambda unit: int(unit.raw_descriptors.get("pass_index", 0)),
        )
        descriptors = plan_execution_descriptors(
            local_lines,
            forward_units,
            radius_px=radius_px,
            turn_threshold_deg=turn_threshold_deg,
        )
        descriptors["pattern"] = str(getattr(candidate, "pattern", ""))
        descriptors["candidate_type"] = str(candidate.candidate_type)
        descriptors["kernel_candidate_descriptors"] = candidate_descriptors(candidate)
        plans.append(
            MotionPlan(
                plan_id=plan_id,
                target_id=target_id,
                primitive_type=primitive_family(candidate.candidate_type),
                motion_units=units,
                execution_role=ExecutionRole.ALTERNATIVE.value,
                alternative_group_id=group_id,
                coverage_geometry=plan_coverage,
                geometry_validity=validate_plan_geometry(plans_units=units, coverage=plan_coverage),
                raw_descriptors=descriptors,
            )
        )
    # A lone plan is not an alternative: promote it to required so the
    # contract never claims a choice that does not exist.
    if len(plans) == 1:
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
        plan.raw_descriptors["plan_coverage_pixels"] = int(coverage_area(plan.coverage_geometry))
    return plans
