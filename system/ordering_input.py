"""Real spatial pose representation of route terminals for sequencing.

The sequencing problem has always been "how expensive is it to go from target i
to target j". Answering that needs three things about each target: where the
tool *enters* it, where the tool *leaves* it, and which way the tool points at
each of those moments. Before this module, pairwise "transfer" cost was the
straight-line distance between target bounding-box centroids -- one point per
target, no direction, no entry/exit distinction -- and the learned policy was
fed a synthetic circle layout because the real positions never entered the
pipeline at all.

What this module provides:

* ``extract_route_terminals`` reads a route's exported sweep geometry and
  returns a genuine ``entry`` pose (first sweep point plus the heading of the
  motion leaving it) and ``exit`` pose (last sweep point plus the heading of
  the motion arriving at it). Headings come from adjacent points of the
  exported polyline, never from a region centre: a centre knows nothing about
  which way the tool travels.
* ``build_transition_matrices`` produces, from those poses, four *separate*
  quantities:

  - ``distance_mm`` -- straight-line exit_i -> entry_j. PRISM has no
    collision-aware inter-target path planner, so this is explicitly labelled a
    geometric **lower bound** on real travel, not a path length.
  - ``time_s`` -- the frozen ``ExecutionCostModel`` pricing of the transfer:
    travel at transfer speed, one payable heading change when the heading
    delta crosses the measurement threshold, one contact engagement. A
    candidate's own cleaning time is *never* part of a transition; it is
    carried separately as ``internal_time_s`` and billed exactly once when the
    target is visited.
  - ``phi_rad`` -- bearing of the transfer, ``atan2(entry_j - exit_i)``.
  - ``delta_heading_rad`` -- the turn between the tool's exit heading at i and
    the tool's entry heading at j. Kept apart from ``phi_rad`` on purpose:
    bearing says where the next target lies, heading delta says how far the
    tool must rotate. Folding them together makes a 180-degree reversal
    indistinguishable from a turn onto the same bearing.

The matrices are asymmetric and never symmetrised: leaving i for j starts at
i's exit pose and ends at j's entry pose, which is a different motion from
leaving j for i.

Paths are **open** by default. A fixed start pose may be supplied (the arm's
home pose -- data that belongs to the robot layer, not to PRISM), but no return
leg is invented. ``closed=True`` adds exactly one documented closing leg for
callers that genuinely need a loop.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .cost import ExecutionCostModel

#: A heading change at least this large is one payable controller turn. The
#: representation layer counts turns at the same threshold
#: (``polyline_turn_count``'s default), so the decision layer prices transfers
#: on the representation's own turn granularity instead of inventing a second
#: convention.
TURN_THRESHOLD_DEG = 30.0

#: ``distance_mm`` is straight-line. Nothing in PRISM plans a collision-free
#: path between targets, so the number bounds real travel from below, and it
#: says so rather than presenting itself as a path.
DISTANCE_KIND = "straight_line_geometric_lower_bound"

#: Documented pricing rule of one transfer, recorded on every matrix so an
#: audit does not have to re-derive it from the controller constants.
TURN_TIME_RULE = (
    "one payable turn per transfer when |delta_heading| >= threshold; the "
    "frozen model prices turn_count, not an angle"
)


@dataclass(frozen=True)
class TerminalPose:
    """Where the tool is, and which way it points, in image pixels.

    ``heading_rad`` is ``None`` when the exported geometry carries no direction
    (a single-point route: an isolated stain that is only touched, not swept).
    An undefined heading is not guessed and not replaced by a region centre; it
    contributes no turn term, and every consumer can see that it is undefined.
    """

    x_px: float
    y_px: float
    heading_rad: Optional[float] = None

    @property
    def has_heading(self) -> bool:
        return self.heading_rad is not None

    def as_dict(self) -> Dict[str, object]:
        return {
            "x_px": float(self.x_px),
            "y_px": float(self.y_px),
            "heading_rad": (
                None if self.heading_rad is None else float(self.heading_rad)
            ),
        }


def extract_route_terminals(
    route: Dict[str, object],
) -> Tuple[TerminalPose, TerminalPose, str]:
    """Entry and exit poses of one route's exported motion.

    Preference order: ``planned_sweep_segments`` (the sweep geometry the
    planner costed and the evaluator measures, already in image coordinates),
    then ``segments`` (the exported action-point segments), then ``points``.
    The chosen field is returned as the third value so an audit can tell where
    a pose came from.

    What is read is the route's *exported* carrier geometry. When the arbiter
    chooses a different pool member the planner rebuilds the route and these
    terminals follow that rebuild, so the pose always describes motion that
    would actually execute rather than geometry that was rejected.
    """

    polylines, source = _route_polylines(route)
    if not polylines:
        bbox = route.get("bbox_xyxy") or route.get("path_bbox_xyxy") or [0, 0, 0, 0]
        centre = TerminalPose(
            x_px=0.5 * (float(bbox[0]) + float(bbox[2])),
            y_px=0.5 * (float(bbox[1]) + float(bbox[3])),
            heading_rad=None,
        )
        # Last resort only: a route with no geometry at all has no terminal
        # pose. The bbox centre is used as a *position* and is labelled as such;
        # no heading is invented for it.
        return centre, centre, "bbox_centroid_fallback"
    first = polylines[0]
    last = polylines[-1]
    entry = TerminalPose(
        x_px=float(first[0][0]),
        y_px=float(first[0][1]),
        heading_rad=polyline_heading(first, from_start=True),
    )
    exit_pose = TerminalPose(
        x_px=float(last[-1][0]),
        y_px=float(last[-1][1]),
        heading_rad=polyline_heading(last, from_start=False),
    )
    return entry, exit_pose, source


def _route_polylines(
    route: Dict[str, object],
) -> Tuple[List[List[List[float]]], str]:
    for key in ("planned_sweep_segments", "segments"):
        raw = route.get(key) or []
        polylines: List[List[List[float]]] = []
        for item in raw:
            points = (
                item.get("action_points_xy") if isinstance(item, dict) else item
            )
            if not points:
                continue
            polylines.append([[float(point[0]), float(point[1])] for point in points])
        if polylines:
            return polylines, key
    points = route.get("points") or []
    if points:
        return [[[float(point[0]), float(point[1])] for point in points]], "points"
    return [], "none"


def polyline_heading(
    points: Sequence[Sequence[float]], *, from_start: bool
) -> Optional[float]:
    """Heading of the motion leaving the first point (or arriving at the last).

    The step is taken between adjacent points of the exported geometry. With
    ``from_start=False`` the direction is ``last - previous`` -- the way the
    tool is travelling as it *reaches* the last point -- not
    ``previous - last``, which would point back down the path.

    A zero-length step is skipped rather than treated as "no heading", because
    duplicated waypoints are common in exported polylines. A polyline whose
    every step is degenerate has no heading at all, and ``None`` says so.
    """

    if len(points) < 2:
        return None
    if from_start:
        anchor = points[0]
        for point in points[1:]:
            dx = float(point[0]) - float(anchor[0])
            dy = float(point[1]) - float(anchor[1])
            if math.hypot(dx, dy) > 1e-6:
                return math.atan2(dy, dx)
        return None
    anchor = points[-1]
    for point in reversed(points[:-1]):
        dx = float(anchor[0]) - float(point[0])
        dy = float(anchor[1]) - float(point[1])
        if math.hypot(dx, dy) > 1e-6:
            return math.atan2(dy, dx)
    return None


def wrap_angle(radians: float) -> float:
    """Wrap one angle to ``(-pi, pi]``."""

    value = float(radians)
    if not math.isfinite(value):
        return value
    wrapped = (value + math.pi) % (2.0 * math.pi) - math.pi
    # ``%`` maps +pi to -pi; the documented interval keeps +pi.
    return math.pi if math.isclose(wrapped, -math.pi, abs_tol=1e-12) else wrapped


def wrap_angles(values: np.ndarray) -> np.ndarray:
    """Elementwise ``wrap_angle``; ``nan`` passes through, ``-pi`` becomes ``pi``."""

    array = np.asarray(values, dtype=np.float64)
    wrapped = (array + np.pi) % (2.0 * np.pi) - np.pi
    return np.where(np.isclose(wrapped, -np.pi, atol=1e-12), np.pi, wrapped)


@dataclass(frozen=True)
class TransitionMatrices:
    """Everything a sequencer may know about moving between two visits.

    All arrays are ``(n, n)`` and asymmetric by construction. ``time_s`` prices
    transfers only (travel + turn + contact engagement); local cleaning time is
    not a transition and never appears here.
    """

    distance_mm: np.ndarray
    distance_px: np.ndarray
    time_s: np.ndarray
    phi_rad: np.ndarray
    delta_heading_rad: np.ndarray
    turn_count: np.ndarray
    feasible: np.ndarray
    entry_poses: Tuple[TerminalPose, ...]
    exit_poses: Tuple[TerminalPose, ...]
    distance_kind: str = DISTANCE_KIND
    turn_threshold_deg: float = TURN_THRESHOLD_DEG
    turn_time_rule: str = TURN_TIME_RULE

    @property
    def size(self) -> int:
        return int(self.distance_mm.shape[0])

    def as_dict(self) -> Dict[str, object]:
        return {
            "size": int(self.size),
            "distance_kind": str(self.distance_kind),
            "turn_threshold_deg": float(self.turn_threshold_deg),
            "turn_time_rule": str(self.turn_time_rule),
            "entry_heading_defined": int(
                sum(1 for pose in self.entry_poses if pose.has_heading)
            ),
            "exit_heading_defined": int(
                sum(1 for pose in self.exit_poses if pose.has_heading)
            ),
            "asymmetric_time_pairs": int(
                np.count_nonzero(
                    ~np.isclose(self.time_s, self.time_s.T, atol=1e-12)
                )
            ),
        }


def build_transition_matrices(
    entry_poses: Sequence[TerminalPose],
    exit_poses: Sequence[TerminalPose],
    model: ExecutionCostModel,
    *,
    turn_threshold_deg: float = TURN_THRESHOLD_DEG,
    feasible: Optional[np.ndarray] = None,
) -> TransitionMatrices:
    """Build the four transition quantities from real terminal poses.

    ``entry_poses`` and ``exit_poses`` are parallel lists: index i describes one
    visit, and ``[i][j]`` is "leave visit i, arrive at visit j". ``feasible``
    optionally masks transitions the caller knows are impossible; the diagonal
    is always infeasible because "move to yourself" is not a transition.

    Raises ``ValueError`` when the lists disagree in length or the mask has the
    wrong shape: a silently truncated matrix would pair one target's exit with
    another target set's entry.
    """

    if len(entry_poses) != len(exit_poses):
        raise ValueError(
            f"entry/exit pose lists differ in length: {len(entry_poses)} vs "
            f"{len(exit_poses)}"
        )
    size = len(entry_poses)
    entry_xy = np.array(
        [[pose.x_px, pose.y_px] for pose in entry_poses], dtype=np.float64
    ).reshape(size, 2)
    exit_xy = np.array(
        [[pose.x_px, pose.y_px] for pose in exit_poses], dtype=np.float64
    ).reshape(size, 2)
    entry_heading = np.array(
        [
            np.nan if pose.heading_rad is None else float(pose.heading_rad)
            for pose in entry_poses
        ],
        dtype=np.float64,
    )
    exit_heading = np.array(
        [
            np.nan if pose.heading_rad is None else float(pose.heading_rad)
            for pose in exit_poses
        ],
        dtype=np.float64,
    )

    # exit_i -> entry_j: the transfer starts where the tool left i and stops
    # where it will engage j.
    delta = entry_xy[None, :, :] - exit_xy[:, None, :]
    distance_px = np.hypot(delta[..., 0], delta[..., 1])
    distance_mm = distance_px * float(model.mm_per_px)
    phi = np.arctan2(delta[..., 1], delta[..., 0])

    delta_heading = wrap_angles(entry_heading[None, :] - exit_heading[:, None])
    with np.errstate(invalid="ignore"):
        turn_count = np.where(
            np.isfinite(delta_heading)
            & (np.abs(delta_heading) >= math.radians(float(turn_threshold_deg))),
            1,
            0,
        ).astype(np.int64)

    time_s = (
        distance_mm / max(1e-9, float(model.transfer_speed_mm_s))
        + turn_count * float(model.turn_time_s)
        + float(model.contact_switch_time_s)
    )

    np.fill_diagonal(time_s, 0.0)
    np.fill_diagonal(distance_mm, 0.0)
    np.fill_diagonal(distance_px, 0.0)
    np.fill_diagonal(turn_count, 0)
    np.fill_diagonal(delta_heading, 0.0)
    # "No move" has no bearing; writing 0.0 there would claim "east".
    np.fill_diagonal(phi, np.nan)

    feasible_mask = np.ones((size, size), dtype=bool)
    if feasible is not None:
        supplied = np.asarray(feasible, dtype=bool)
        if supplied.shape != (size, size):
            raise ValueError(
                f"feasibility mask shape {supplied.shape} does not match "
                f"{size} poses"
            )
        feasible_mask &= supplied
    np.fill_diagonal(feasible_mask, False)

    return TransitionMatrices(
        distance_mm=distance_mm,
        distance_px=distance_px,
        time_s=time_s,
        phi_rad=phi,
        delta_heading_rad=delta_heading,
        turn_count=turn_count,
        feasible=feasible_mask,
        entry_poses=tuple(entry_poses),
        exit_poses=tuple(exit_poses),
        turn_threshold_deg=float(turn_threshold_deg),
    )


def transfer_time(
    exit_pose: TerminalPose,
    entry_pose: TerminalPose,
    model: ExecutionCostModel,
    *,
    turn_threshold_deg: float = TURN_THRESHOLD_DEG,
) -> Tuple[float, float]:
    """Price one transfer exactly as the matrices do: ``(time_s, distance_mm)``.

    Depot legs go through this function so a depot->target move and a
    target->target move cannot drift apart.
    """

    distance_mm = (
        math.hypot(
            float(entry_pose.x_px) - float(exit_pose.x_px),
            float(entry_pose.y_px) - float(exit_pose.y_px),
        )
        * float(model.mm_per_px)
    )
    delta_heading = (
        None
        if exit_pose.heading_rad is None or entry_pose.heading_rad is None
        else wrap_angle(float(entry_pose.heading_rad) - float(exit_pose.heading_rad))
    )
    payable = (
        0
        if delta_heading is None
        else int(abs(delta_heading) >= math.radians(float(turn_threshold_deg)))
    )
    time_s = (
        distance_mm / max(1e-9, float(model.transfer_speed_mm_s))
        + payable * float(model.turn_time_s)
        + float(model.contact_switch_time_s)
    )
    return float(time_s), float(distance_mm)


def visit_positions_mm(
    entry_poses: Sequence[TerminalPose],
    exit_poses: Sequence[TerminalPose],
    model: ExecutionCostModel,
) -> np.ndarray:
    """One representative coordinate per visit, in millimetres.

    A constructive policy needs one coordinate per node, but a visit has two
    ends. The midpoint of entry and exit is used as the *visit's* position --
    a feature input only. Transition costs never come from it: they come from
    the true terminals through ``build_transition_matrices``, and the bearing
    and turn information a single point cannot express is carried by
    ``phi_rad`` / ``delta_heading_rad``.
    """

    if len(entry_poses) != len(exit_poses):
        raise ValueError("entry/exit pose lists differ in length")
    scale = float(model.mm_per_px)
    coordinates = [
        [
            0.5 * (float(entry.x_px) + float(exit_pose.x_px)) * scale,
            0.5 * (float(entry.y_px) + float(exit_pose.y_px)) * scale,
        ]
        for entry, exit_pose in zip(entry_poses, exit_poses)
    ]
    return np.array(coordinates, dtype=np.float64).reshape(len(entry_poses), 2)


def path_time_s(
    order: Sequence[int],
    internal_time_s: Sequence[float] | np.ndarray,
    matrices: TransitionMatrices,
    model: ExecutionCostModel,
    *,
    depot_pose: Optional[TerminalPose] = None,
    closed: bool = False,
    turn_threshold_deg: float = TURN_THRESHOLD_DEG,
) -> float:
    """Predicted time of one visit order on an open (or explicitly closed) path.

    Internal cleaning time is billed once per visited target; a transition is
    billed once per gap. ``closed=True`` adds exactly one closing leg -- from
    the last exit to the depot, or back to the first entry when no depot is
    known -- so an open path never pays a phantom return.
    """

    sequence = [int(index) for index in order]
    if not sequence:
        return 0.0
    internal = np.asarray(internal_time_s, dtype=np.float64)
    total = float(np.sum(internal[sequence]))
    total += sum(
        float(matrices.time_s[sequence[position], sequence[position + 1]])
        for position in range(len(sequence) - 1)
    )
    if depot_pose is not None:
        total += transfer_time(
            depot_pose,
            matrices.entry_poses[sequence[0]],
            model,
            turn_threshold_deg=turn_threshold_deg,
        )[0]
    if closed:
        target = depot_pose if depot_pose is not None else matrices.entry_poses[sequence[0]]
        total += transfer_time(
            matrices.exit_poses[sequence[-1]],
            target,
            model,
            turn_threshold_deg=turn_threshold_deg,
        )[0]
    return float(total)
