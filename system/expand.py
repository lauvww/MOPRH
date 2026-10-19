"""Expand planner routes into the unified action representation (plan 2.1).

The expander is deliberately primitive-agnostic: it reads the resolved sweep
geometry the planner already carries on every route (``planned_sweep_segments``)
plus the auxiliary traversals (``motion_primitives``), and never regenerates
passes from a compact primitive. That keeps one geometry source of truth --
the evaluator sees exactly the motion the planner costed -- and lets external
baselines join the same comparison by emitting routes in the same shape.

Expansion rules, identical for every primitive family:

* a route that carries the planner's persisted execution-cost
  decomposition is expanded from those components directly -- they are the
  single source of truth for what the route costs, and they do not depend
  on how the motion is segmented;
* otherwise each sweep polyline is one ``sweep`` action, preceded by one
  ``contact_switch`` (engaging the surface) and followed by the ``turn``
  actions its heading changes imply;
* the straight move from the end of one pass to the start of the next is a
  ``transfer`` action;
* ``return_traverse`` motion primitives (approach / return legs that are
  not part of any pass) are ``transfer`` actions with their recorded
  lengths. The ``sweep`` primitives restate the passes as waypoint
  programs -- the same motion, not an extra leg -- so counting them again
  would double the route's travel.

Ordering is pass-major and deterministic; the evaluator sums time from the
four components, so ordering never double-counts simultaneous motion.
"""

from __future__ import annotations

import math
from typing import Dict, List

from PRISM.utils.workspace import polyline_length, polyline_turn_count

from .actions import (
    CONTACT_SWITCH,
    SWEEP,
    TRANSFER,
    TURN,
    MotionAction,
    UnifiedActionSequence,
)


def _pass_points(sweep_segment) -> List[List[float]]:
    """Points of one planned sweep segment.

    Route-level ``planned_sweep_segments`` entries are dicts carrying
    ``action_points_xy`` (the same accounting geometry the planner costed);
    bare point lists are accepted too so external adapters can emit either
    shape.
    """

    if isinstance(sweep_segment, dict):
        points = sweep_segment.get("action_points_xy") or []
    else:
        points = sweep_segment or []
    return [[float(point[0]), float(point[1])] for point in points]


def _start(pass_polyline: List[List[float]]):
    return (float(pass_polyline[0][0]), float(pass_polyline[0][1]))


def _end(pass_polyline: List[List[float]]):
    return (float(pass_polyline[-1][0]), float(pass_polyline[-1][1]))


def _sequence_from_breakdown(
    sequence: UnifiedActionSequence, breakdown: Dict[str, float]
) -> UnifiedActionSequence:
    """Build a sequence from a route's persisted cost decomposition.

    The components are the single source of truth for what a route costs,
    and they are segmentation-independent: the same motion encoded as one
    waypoint program or as many accounting passes costs exactly the same.
    """

    switch_count = int(breakdown.get("contact_switch_count", 0) or 0)
    sweep_length = float(breakdown.get("sweep_length_px", 0.0) or 0.0)
    transfer_length = float(breakdown.get("transfer_length_px", 0.0) or 0.0)
    turn_count = int(breakdown.get("turn_count", 0) or 0)
    if switch_count:
        sequence.extend(
            [MotionAction(kind=CONTACT_SWITCH, count=int(switch_count))]
        )
    if sweep_length > 0.0:
        sequence.extend([MotionAction(kind=SWEEP, length_px=float(sweep_length))])
    if transfer_length > 0.0:
        sequence.extend(
            [MotionAction(kind=TRANSFER, length_px=float(transfer_length))]
        )
    if turn_count:
        sequence.extend([MotionAction(kind=TURN, count=int(turn_count))])
    return sequence


def expand_route(route, *, execution_model=None, turn_run_px: float = 0.0) -> UnifiedActionSequence:
    """Expand one planner route into a unified action sequence.

    ``execution_model`` is accepted for interface symmetry with callers that
    cost sequences; the expansion itself is geometry-only and never needs it.
    ``turn_run_px`` is the turn-measurement horizon (the tool radius) used
    by the geometric fallback: turns are counted between runs of at least
    that length, so rasterization jitter between neighbouring samples is
    not billed as controller turns.

    A route that carries the planner's persisted ``path_motion_breakdown``
    is expanded from those components -- one source of truth for costing,
    independent of how the motion happens to be segmented. Routes from
    external adapters that do not carry a decomposition are expanded
    geometrically from their sweep passes.
    """

    sequence = UnifiedActionSequence(
        instance_id=str(route.get("instance_id", "")),
        primitive_type=str(route.get("trajectory_primitive_type", "")),
    )
    breakdown = route.get("path_motion_breakdown")
    if isinstance(breakdown, dict) and breakdown:
        return _sequence_from_breakdown(sequence, breakdown)
    passes = [
        _pass_points(sweep_segment)
        for sweep_segment in (route.get("planned_sweep_segments") or [])
    ]
    passes = [pass_polyline for pass_polyline in passes if pass_polyline]
    for index, pass_polyline in enumerate(passes):
        sequence.extend(
            [
                MotionAction(
                    kind=CONTACT_SWITCH,
                    start_xy=_start(pass_polyline),
                )
            ]
        )
        turns = polyline_turn_count(
            pass_polyline, min_run_px=float(turn_run_px)
        )
        sequence.extend(
            [
                MotionAction(
                    kind=SWEEP,
                    length_px=float(polyline_length(pass_polyline)),
                    start_xy=_start(pass_polyline),
                    end_xy=_end(pass_polyline),
                )
            ]
        )
        if turns:
            sequence.extend([MotionAction(kind=TURN, count=int(turns))])
        if index + 1 < len(passes):
            following = passes[index + 1]
            gap = math.hypot(
                float(following[0][0]) - float(pass_polyline[-1][0]),
                float(following[0][1]) - float(pass_polyline[-1][1]),
            )
            sequence.extend(
                [
                    MotionAction(
                        kind=TRANSFER,
                        length_px=float(gap),
                        start_xy=_end(pass_polyline),
                        end_xy=_start(following),
                    )
                ]
            )
    for primitive in route.get("motion_primitives") or []:
        if str(primitive.get("primitive", "")) != "return_traverse":
            # A 'sweep' primitive restates the passes as waypoint programs:
            # the same motion, already billed above. Only return legs are
            # auxiliary transfers.
            continue
        length_px = float(primitive.get("length_px", 0.0) or 0.0)
        if length_px <= 0.0:
            continue
        sequence.extend(
            [
                MotionAction(
                    kind=TRANSFER,
                    length_px=length_px,
                    angle_deg=0.0,
                )
            ]
        )
    return sequence


def expand_routes(
    routes, *, execution_model=None, turn_run_px: float = 0.0
) -> List[UnifiedActionSequence]:
    """Expand every route of one plan into unified action sequences."""

    return [
        expand_route(route, execution_model=execution_model, turn_run_px=turn_run_px)
        for route in routes
    ]
