"""Selected geometry -> unified action sequence.

Every trajectory is expressed as one flat sequence of labeled motions before
anyone costs or evaluates it. The vocabulary is deliberately tiny and
controller-shaped:

* ``sweep``     -- tool engaged on the surface, covering ground;
* ``transfer``  -- tool moving without cleaning (between passes or targets);
* ``turn``      -- a heading change the controller must pay for;
* ``contact_switch`` -- engaging or releasing the surface.

The four execution-cost components (sweep time, transfer time, turn time,
contact-switch time) are exactly the counts and lengths of these four kinds,
so costing a sequence under the frozen model never needs to know which
primitive family the trajectory came from.

Expansion reads the geometry the plan already carries and never regenerates
passes: one source of truth for the motion the planner costed. It also uses
the same two measurement constants the representation used -- the turn horizon
(one tool radius) and the payable-heading-change threshold -- and it threads
the previous route's exit pose into the next one, so a unit boundary is priced
as the hand-off the decision layer prices it as, not as an unconditional
re-engagement.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from utils.workspace import polyline_length, polyline_turn_count

from ..contracts.pose import CONTIGUOUS_EPSILON_PX, Pose, continues_motion_pass

SWEEP = "sweep"
TRANSFER = "transfer"
TURN = "turn"
CONTACT_SWITCH = "contact_switch"

ACTION_KINDS = (SWEEP, TRANSFER, TURN, CONTACT_SWITCH)


@dataclass(frozen=True)
class MotionAction:
    """One labeled motion of a unified action sequence."""

    kind: str
    length_px: float = 0.0
    count: int = 1
    start_xy: Optional[Tuple[float, float]] = None
    end_xy: Optional[Tuple[float, float]] = None
    angle_deg: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in ACTION_KINDS:
            raise ValueError(f"unknown motion kind: {self.kind!r}")


@dataclass
class UnifiedActionSequence:
    """A whole trajectory as one ordered list of labeled motions."""

    instance_id: str = ""
    primitive_type: str = ""
    actions: List[MotionAction] = field(default_factory=list)

    def extend(self, actions: Sequence[MotionAction]) -> None:
        self.actions.extend(actions)

    def counts_by_kind(self) -> Dict[str, int]:
        counts = {kind: 0 for kind in ACTION_KINDS}
        for action in self.actions:
            counts[action.kind] += int(action.count)
        return counts

    def components(self) -> Dict[str, float]:
        """The four execution-cost components, in planner pixel units."""

        sweep_length_px = 0.0
        transfer_length_px = 0.0
        turn_count = 0
        contact_switch_count = 0
        for action in self.actions:
            if action.kind == SWEEP:
                sweep_length_px += float(action.length_px)
            elif action.kind == TRANSFER:
                transfer_length_px += float(action.length_px)
            elif action.kind == TURN:
                turn_count += int(action.count)
            elif action.kind == CONTACT_SWITCH:
                contact_switch_count += int(action.count)
        return {
            "sweep_length_px": float(sweep_length_px),
            "transfer_length_px": float(transfer_length_px),
            "turn_count": int(turn_count),
            "contact_switch_count": int(contact_switch_count),
        }

    def time_s(self, execution_model) -> float:
        """Predicted execution time under the single execution cost model."""

        components = self.components()
        return float(
            execution_model.time_s(
                sweep_length_px=components["sweep_length_px"],
                transfer_length_px=components["transfer_length_px"],
                turn_count=int(components["turn_count"]),
                contact_switch_count=int(components["contact_switch_count"]),
            )
        )


def _pass_points(segment) -> List[List[float]]:
    if isinstance(segment, dict):
        points = segment.get("action_points_xy") or []
    else:
        points = segment or []
    return [[float(point[0]), float(point[1])] for point in points]


def _start(polyline: List[List[float]]):
    return (float(polyline[0][0]), float(polyline[0][1]))


def _end(polyline: List[List[float]]):
    return (float(polyline[-1][0]), float(polyline[-1][1]))


def _heading(polyline: List[List[float]]):
    """First/last direction of a polyline, as ``poses_from_polylines`` reads it."""

    def angle(first, second):
        dx = float(second[0]) - float(first[0])
        dy = float(second[1]) - float(first[1])
        return None if math.hypot(dx, dy) <= 1e-9 else math.atan2(dy, dx)

    entry = angle(polyline[0], polyline[1]) if len(polyline) > 1 else None
    exit_ = angle(polyline[-2], polyline[-1]) if len(polyline) > 1 else None
    return entry, exit_


def _wrap(angle: float) -> float:
    return (float(angle) + math.pi) % (2 * math.pi) - math.pi


def expand_route(
    route,
    *,
    turn_run_px: float,
    turn_angle_deg: float,
    previous_exit_xy: Optional[Tuple[float, float]] = None,
    previous_heading_rad: Optional[float] = None,
    previous_fragment_key=None,
    initial_engagement: bool = False,
) -> UnifiedActionSequence:
    """Expand one assembled route into a unified action sequence.

    Each sweep polyline becomes one ``sweep`` action, preceded by the
    ``contact_switch``/``transfer``/``turn`` events the hand-off into it
    actually requires and followed by the ``turn`` actions its own heading
    changes imply.

    The hand-off rule is the decision layer's: the tool re-engages only when it
    has to travel, and it turns only when the heading change reaches the
    configured threshold. Passing ``previous_exit_xy`` /
    ``previous_heading_rad`` (what :func:`expand_routes` does for consecutive
    routes) makes a unit boundary a real hop; leaving them out marks this route
    as the start of a program, which begins with one engagement and no turn.

    ``turn_run_px`` is the turn-measurement horizon (the tool radius) and
    ``turn_angle_deg`` the payable-heading-change threshold. Both are required:
    they are the same two values the representation measured the plan with, so
    the exported sequence is never priced on a different scale than the
    decision that produced it.
    """

    sequence = UnifiedActionSequence(
        instance_id=str(route.get("unit_id", route.get("instance_id", ""))),
        primitive_type=str(route.get("primitive_type", route.get("trajectory_primitive_type", ""))),
    )
    passes = [
        _pass_points(segment)
        for segment in (route.get("planned_sweep_segments") or [])
    ]
    passes = [polyline for polyline in passes if polyline]
    continuation = bool(
        previous_exit_xy is not None and passes
        and continues_motion_pass(
            previous_fragment_key, route.get("fragment_key"),
            Pose(*previous_exit_xy, previous_heading_rad),
            Pose(*passes[0][0], _heading(passes[0])[0]),
        )
    )
    for index, polyline in enumerate(passes):
        if index == 0:
            hand_off_from = previous_exit_xy
            hand_off_heading = previous_heading_rad
        else:
            hand_off_from = _end(passes[index - 1])
            hand_off_heading = _heading(passes[index - 1])[1]

        distance = 0.0
        if hand_off_from is not None:
            distance = math.hypot(
                float(polyline[0][0]) - float(hand_off_from[0]),
                float(polyline[0][1]) - float(hand_off_from[1]),
            )
        if hand_off_from is None or distance > CONTIGUOUS_EPSILON_PX or (index == 0 and initial_engagement):
            sequence.extend([MotionAction(kind=CONTACT_SWITCH, start_xy=_start(polyline))])
        if distance > 0.0:
            sequence.extend(
                [
                    MotionAction(
                        kind=TRANSFER,
                        length_px=float(distance),
                        start_xy=(float(hand_off_from[0]), float(hand_off_from[1])),
                        end_xy=_start(polyline),
                    )
                ]
            )

        entry_heading, exit_heading = _heading(polyline)
        if (hand_off_heading is not None and entry_heading is not None
                and not (index == 0 and continuation)):
            delta = _wrap(entry_heading - hand_off_heading)
            if abs(delta) > 1e-12 and abs(delta) >= math.radians(float(turn_angle_deg)):
                sequence.extend(
                    [
                        MotionAction(
                            kind=TURN,
                            count=1,
                            start_xy=_start(polyline),
                            angle_deg=float(math.degrees(delta)),
                        )
                    ]
                )

        turns = polyline_turn_count(
            polyline,
            angle_threshold_deg=float(turn_angle_deg),
            min_run_px=float(turn_run_px),
        )
        # A fragment's declared turns retain the complete-pass measurement
        # horizon. Re-sampling each fragment (or reversed raster) would reset
        # that horizon and invent turns that the decision never selected.
        descriptors = route.get("raw_descriptors", {})
        if len(passes) == 1 and "turn_count" in descriptors:
            turns = int(descriptors["turn_count"])
        sequence.extend(
            [
                MotionAction(
                    kind=SWEEP,
                    length_px=float(polyline_length(polyline)),
                    start_xy=_start(polyline),
                    end_xy=_end(polyline),
                )
            ]
        )
        if turns:
            sequence.extend([MotionAction(kind=TURN, count=int(turns))])
    return sequence


def expand_routes(
    routes, *, turn_run_px: float, turn_angle_deg: float, initial_pose=None
) -> List[UnifiedActionSequence]:
    """Expand every assembled route, threading each exit into the next entry.

    The routes are one continuous program in execution order, so the hop from
    one route to the next is priced exactly once -- by the sequence that
    arrives, using the same engagement/turn rule the transition matrix uses.
    """

    sequences: List[UnifiedActionSequence] = []
    previous_exit_xy = (initial_pose.x, initial_pose.y) if initial_pose is not None else None
    previous_heading_rad = initial_pose.heading_rad if initial_pose is not None else None
    previous_fragment_key = None
    for position, route in enumerate(routes):
        sequence = expand_route(
            route,
            turn_run_px=turn_run_px,
            turn_angle_deg=turn_angle_deg,
            previous_exit_xy=previous_exit_xy,
            previous_heading_rad=previous_heading_rad,
            previous_fragment_key=previous_fragment_key,
            initial_engagement=position == 0,
        )
        sequences.append(sequence)
        passes = [
            _pass_points(segment)
            for segment in (route.get("planned_sweep_segments") or [])
        ]
        passes = [polyline for polyline in passes if polyline]
        if passes:
            previous_exit_xy = _end(passes[-1])
            previous_heading_rad = _heading(passes[-1])[1]
            previous_fragment_key = route.get("fragment_key")
    return sequences
