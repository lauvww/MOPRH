"""Directed transition cost and the open route's entry cost.

The cost of going from unit i to unit j is paid at the true exit of i and the
true entry of j, so it is *not* symmetric: entering a long pass at its near end
differs from entering it at its far end. Feasibility is a separate boolean
array so the absence of a connection is never encoded as a huge number.

What a transition owns
----------------------
A transition owns the events that happen *between* two units, and only those:

* the travel from ``exit_i`` to ``entry_j``;
* the heading change the tool must perform along the way;
* the contact engagement that starts unit j.

A unit's own descriptors deliberately omit the engagement and the inter-pass
move, so each is billed exactly once, here. The engagement is not charged on
every hop: when j begins where i ended (adjacent strips of one continuous
sweep program, the seam of a contour walk), the tool is already on the surface
and the motion is a turn, not a lift-and-touch. Charging a switch there would
make a plan's cost depend on how finely its geometry was split.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

from ..contracts.pose import CONTIGUOUS_EPSILON_PX, Pose


def wrap_angle(angle: float) -> float:
    return (float(angle) + math.pi) % (2 * math.pi) - math.pi


def transition_events(
    source: Optional[Pose],
    target: Optional[Pose],
    model,
    *,
    continuous: bool = False,
) -> dict:
    """The events one hop performs: travel, heading change, engagement.

    Returned as a record so the cost matrix and the audit report price exactly
    the same events.

    ``continuous=True`` means the two units are consecutive fragments of the
    same physical pass -- the kernel emitted them split, not the tool. The
    fragment boundary is an artefact of how the geometry was recorded, so the
    hop carries no heading change and no engagement: the tool is mid-pass and
    keeps both its surface contact and its heading. Turns inside the pass are
    already accounted at the pass level, where the kernel measured them.

    Otherwise the hop is a real hand-off between passes:

    * ``contact_switch_count`` -- 1 when the tool actually has to lift and
      touch down again, i.e. when the next pass does not start where the
      previous one ended;
    * ``turn_count`` -- the heading change the controller must perform to
      enter the next pass, measured from the exit heading.
    """

    threshold = float(model.turn_threshold_deg)
    distance_px = math.hypot(target.x - source.x, target.y - source.y)
    if continuous:
        if distance_px > CONTIGUOUS_EPSILON_PX:
            raise ValueError("continuous fragments must share an endpoint")
        return {
            "transfer_length_px": 0.0,
            "heading_change_rad": 0.0,
            "turn_count": 0,
            "contact_switch_count": 0,
        }
    heading_change = 0.0
    if source.heading_rad is not None and target.heading_rad is not None:
        heading_change = float(wrap_angle(target.heading_rad - source.heading_rad))
    turns = int(
        source.heading_rad is not None and target.heading_rad is not None
        and abs(heading_change) > 1e-12
        and abs(heading_change) >= math.radians(threshold)
    )
    contact_switch = int(distance_px > CONTIGUOUS_EPSILON_PX)
    return {
        "transfer_length_px": float(distance_px),
        "heading_change_rad": float(heading_change),
        "turn_count": int(turns),
        "contact_switch_count": int(contact_switch),
    }


def build_transition_costs(
    entries: Sequence[Optional[Pose]],
    exits: Sequence[Optional[Pose]],
    model,
    *,
    feasible=None,
    continuous=None,
):
    """Directed ``exit_i -> entry_j`` cost matrix plus its feasibility mask.

    ``continuous[i, j]`` identifies a verified directed fragment seam. It is
    never an arrival-node flag: other predecessors still pay real travel.
    """

    n = len(entries)
    if len(exits) != n:
        raise ValueError("entry and exit pose counts differ")
    if continuous is None:
        continuous = np.zeros((n, n), dtype=bool)
    continuous = np.asarray(continuous, dtype=bool)
    if continuous.shape != (n, n):
        raise ValueError("continuous must be a (node_count, node_count) pair matrix")
    costs = np.zeros((n, n), dtype=np.float64)
    legal = np.ones((n, n), dtype=bool) if feasible is None else np.asarray(feasible, dtype=bool).copy()
    np.fill_diagonal(legal, False)
    for i, source in enumerate(exits):
        for j, target in enumerate(entries):
            if i == j:
                continue
            if source is None or target is None:
                legal[i, j] = False
                costs[i, j] = 0.0
                continue
            events = transition_events(
                source,
                target,
                model,
                continuous=bool(continuous[i, j]),
            )
            costs[i, j] = model.time_s(
                sweep_length_px=0.0,
                transfer_length_px=events["transfer_length_px"],
                turn_count=events["turn_count"],
                contact_switch_count=events["contact_switch_count"],
            )
    return costs, legal


def initial_transition_costs(
    initial_pose: Optional[Pose],
    entries: Sequence[Optional[Pose]],
    model,
):
    """Cost of opening the route at each unit.

    Opening a route always costs exactly **one** contact engagement: the tool is
    off the surface before the first unit runs, and the first unit has no
    predecessor to hand off from. That engagement is the route's entry, so it is
    charged here and nowhere else -- no hop into the first unit exists to charge
    it, and a plan's own ledger counts it exactly once too. Charging it here
    unconditionally is what keeps a plan's declared ``contact_switch_count`` and
    the route's priced total identical instead of differing by one engagement
    whenever no start pose was supplied.

    When a pose *is* given, the opening also pays the travel from that pose and
    the heading change it implies. Those are added on top of the same single
    engagement, never instead of it.
    """

    entry_engagement_s = float(model.contact_switch_time_s)
    costs = np.zeros(len(entries), dtype=np.float64)
    for index, target in enumerate(entries):
        costs[index] = entry_engagement_s
        if initial_pose is None:
            continue
        if target is None:
            raise ValueError(f"initial pose supplied but unit {index} has no entry pose")
        events = transition_events(initial_pose, target, model)
        costs[index] += model.time_s(
            sweep_length_px=0.0,
            transfer_length_px=events["transfer_length_px"],
            turn_count=events["turn_count"],
            contact_switch_count=0,
        )
    return costs


def transition_event_cost(source: Optional[Pose], target: Optional[Pose], model, *, continuous: bool = False) -> float:
    """Time of one directed hop, from the same event decomposition as the matrix."""

    events = transition_events(source, target, model, continuous=continuous)
    return float(
        model.time_s(
            sweep_length_px=0.0,
            transfer_length_px=events["transfer_length_px"],
            turn_count=events["turn_count"],
            contact_switch_count=events["contact_switch_count"],
        )
    )


def initial_transition_event_cost(
    initial_pose: Optional[Pose], target: Optional[Pose], model
) -> float:
    """Time of opening the route at one unit (always includes one engagement).

    This is the single-hop counterpart of ``initial_transition_costs``: the
    engagement is charged exactly once here, and the approach from an external
    start pose adds only travel and heading change.
    """

    cost = float(model.contact_switch_time_s)
    if initial_pose is None:
        return cost
    if target is None:
        raise ValueError("initial pose supplied but unit has no entry pose")
    events = transition_events(initial_pose, target, model)
    cost += float(
        model.time_s(
            sweep_length_px=0.0,
            transfer_length_px=events["transfer_length_px"],
            turn_count=events["turn_count"],
            contact_switch_count=0,
        )
    )
    return cost
