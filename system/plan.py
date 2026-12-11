"""Joint multi-target planning over PRISM's candidate pools.

The representation layer (``PRISM.utils``) ends at "here is each target, here is
its candidate pool (with per-candidate coverage and motion components), here is
a declared carrier". This module is the decision that turns that into one
whole-basin schedule:

1. **Arbitration** -- pick one pool member per target under the unified cost,
   after the coverage gate.
2. **Sequencing** -- order the targets. Order matters physically, not just
   arithmetically: a tool footprint that sweeps target A also cleans the part
   of target B it passes over, so a later target can be fully absorbed and need
   no route at all.
3. **Absorption** -- a target that earlier real footprints already finished is
   dropped rather than re-cleaned. Recorded explicitly, never silent.

All three read only the numbers the representation layer reported (candidate
rows, target area, planned sweep segments). No geometry is recomputed here, so
there is exactly one implementation of "what a candidate covers".
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from PRISM.utils.planner import action_routes_for_mask
from PRISM.utils.settings import ActionPointSettings
from PRISM.utils.workspace import local_tool_coverage

from .cost import ExecutionCostModel, default_execution_model
from .ordering_input import (
    TerminalPose,
    TransitionMatrices,
    build_transition_matrices,
    extract_route_terminals,
    path_time_s,
    visit_positions_mm,
)
from .selection import feasible_indices, score_row, select_index
from .decision_settings import DecisionSettings, resolve_decision_settings
from .ordering_policy import OrderingPolicy


@dataclass
class CandidateScore:
    """One pool member after scoring (all inputs come from the exported row)."""

    index: int
    candidate_type: str
    cost: float
    terms: Dict[str, float]
    new_coverage_pixels: int
    feasible: bool


@dataclass
class TargetDecision:
    """One target after arbitration.

    ``entry_pose`` / ``exit_pose`` are the visit's real terminal poses in image
    pixels: where the tool engages, where it disengages, and the heading of the
    motion at each end. They come from the route's exported sweep geometry
    (``pose_source`` names the field), never from a region centre. ``None``
    means the geometry carried no direction at all -- visible, not guessed.
    """

    region_index: int
    target_area_px: int
    uncovered_px: int
    scores: List[CandidateScore]
    chosen: int
    sweep_length_px: float
    transfer_length_px: float
    turn_count: int
    contact_switch_count: int
    centroid_xy: Tuple[float, float] = (0.0, 0.0)
    # True when the target had no candidate pool and the representation
    # layer's declared skeleton fallback is the only option.
    declared_only: bool = False
    entry_pose: Optional[TerminalPose] = None
    exit_pose: Optional[TerminalPose] = None
    pose_source: str = "unknown"

    def entry_pose_or_centroid(self) -> TerminalPose:
        if self.entry_pose is not None:
            return self.entry_pose
        return TerminalPose(
            x_px=float(self.centroid_xy[0]),
            y_px=float(self.centroid_xy[1]),
            heading_rad=None,
        )

    def exit_pose_or_centroid(self) -> TerminalPose:
        if self.exit_pose is not None:
            return self.exit_pose
        return TerminalPose(
            x_px=float(self.centroid_xy[0]),
            y_px=float(self.centroid_xy[1]),
            heading_rad=None,
        )


def arbitrate_target(
    route: Dict[str, object],
    settings: ActionPointSettings,
    decision: DecisionSettings,
) -> Optional[TargetDecision]:
    """Score a target's exported pool and choose one member.

    Uses only the representation layer's reported numbers: per-candidate
    coverage, length and motion components, plus the target's own area. No
    mask algebra happens here, so there is no second geometry implementation.
    """

    rows = list(route.get("trajectory_candidates", []) or [])
    if not rows:
        return None
    target_area = int(route.get("route_target_area_pixels", 0) or 0)
    uncovered = int(route.get("route_target_area_pixels", 0) or 0)
    if target_area <= 0:
        return None
    # The pool was generated on the target's own geometry, so "new coverage"
    # is the row's coverage of the target; nothing has been swept yet.
    bbox = route.get("path_bbox_xyxy") or route.get("bbox_xyxy") or [0, 0, 1, 1]
    diagonal = float(
        math.hypot(float(bbox[2]) - float(bbox[0]), float(bbox[3]) - float(bbox[1]))
    )
    model = (
        decision.execution_model if decision.uses_execution_time_cost else None
    )
    new_coverages: List[int] = []
    costs: List[float] = []
    term_rows: List[Dict[str, float]] = []
    for row in rows:
        gained = int(row.get("coverage_pixels", 0) or 0)
        cost, terms = score_row(
            row,
            target_area_px=target_area,
            uncovered_px=uncovered,
            new_coverage_px=gained,
            bbox_diagonal_px=diagonal,
            spacing_px=float(settings.route_spacing_px),
            tool_diameter_px=float(settings.effective_coverage_diameter_px),
            weights=decision.weights,
            model=model,
        )
        new_coverages.append(gained)
        costs.append(cost)
        term_rows.append(terms)
    feasible = feasible_indices(
        new_coverages, uncovered, decision.coverage_sacrifice_tolerance
    )
    chosen_index = select_index(rows, costs, feasible)
    if chosen_index is None:
        chosen_index = select_index(rows, costs, list(range(len(rows))))
    if chosen_index is None:
        return None
    scores = [
        CandidateScore(
            index=index,
            candidate_type=str(row.get("candidate_type", "")),
            cost=float(costs[index]),
            terms=dict(term_rows[index]),
            new_coverage_pixels=int(new_coverages[index]),
            feasible=bool(index in set(feasible)),
        )
        for index, row in enumerate(rows)
    ]
    chosen = scores[chosen_index]
    row = rows[chosen.index]
    bbox = route.get("bbox_xyxy") or route.get("path_bbox_xyxy") or [0, 0, 1, 1]
    centroid = (
        0.5 * (float(bbox[0]) + float(bbox[2])),
        0.5 * (float(bbox[1]) + float(bbox[3])),
    )
    entry, exit_pose, pose_source = extract_route_terminals(route)
    item = TargetDecision(
        region_index=int(route.get("region_index", -1)),
        target_area_px=target_area,
        uncovered_px=uncovered,
        scores=scores,
        chosen=int(chosen.index),
        sweep_length_px=float(row.get("sweep_length", 0.0) or 0.0),
        transfer_length_px=float(row.get("transfer_length", 0.0) or 0.0),
        turn_count=int(row.get("turn_count", 0) or 0),
        contact_switch_count=int(row.get("contact_switch_count", 0) or 0),
        centroid_xy=centroid,
        entry_pose=entry,
        exit_pose=exit_pose,
        pose_source=pose_source,
    )
    return item


def refresh_decision_geometry(
    item: TargetDecision,
    route: Dict[str, object],
) -> TargetDecision:
    """Re-read one decision's motion fields from the route that will execute.

    Arbitration scores *candidate rows*; sequencing must describe the motion
    that actually runs. When the arbiter picks a non-declared pool member the
    planner rebuilds the route, and the exported geometry -- sweep/transfer/
    turn/contact-switch components and the terminal poses -- then belongs to
    the rebuilt route. Reading it from there keeps one source of truth and
    stops the sequencer from pricing a candidate that was not selected.

    The candidate scores stay exactly as arbitration produced them: they are
    the audit record of *why* this member won, not a description of the motion.
    """

    breakdown = route.get("path_motion_breakdown") or {}
    bbox = route.get("bbox_xyxy") or route.get("path_bbox_xyxy") or [0, 0, 1, 1]
    entry, exit_pose, pose_source = extract_route_terminals(route)
    item.sweep_length_px = float(breakdown.get("sweep_length_px", 0.0) or 0.0)
    item.transfer_length_px = float(breakdown.get("transfer_length_px", 0.0) or 0.0)
    item.turn_count = int(breakdown.get("turn_count", 0) or 0)
    item.contact_switch_count = int(breakdown.get("contact_switch_count", 0) or 0)
    item.centroid_xy = (
        0.5 * (float(bbox[0]) + float(bbox[2])),
        0.5 * (float(bbox[1]) + float(bbox[3])),
    )
    item.entry_pose = entry
    item.exit_pose = exit_pose
    item.pose_source = pose_source
    return item


def _decision_model(
    decision: DecisionSettings, settings: ActionPointSettings
) -> ExecutionCostModel:
    return decision.execution_model or default_execution_model(settings)


def internal_time(
    item: TargetDecision,
    model: ExecutionCostModel,
) -> float:
    """Local cleaning time of one target's chosen candidate.

    Billed once per visit. A target's own sweep must never appear in a
    transition: moving from i to j costs travel, turning and one contact
    engagement, not a second copy of i's or j's cleaning.

    ``transfer_length_px`` is the candidate's *internal* inter-pass transfer
    (the repositioning between its own passes), so it belongs here, with the
    sweep. Inter-target travel is a transition and is priced separately.
    """

    return float(
        model.time_s(
            sweep_length_px=float(item.sweep_length_px),
            transfer_length_px=float(item.transfer_length_px),
            turn_count=int(item.turn_count),
            contact_switch_count=int(item.contact_switch_count),
        )
    )


def decision_transition_matrices(
    decisions: Sequence[TargetDecision],
    decision: DecisionSettings,
    settings: ActionPointSettings,
) -> TransitionMatrices:
    """Transition matrices over the visits' real terminal poses.

    Each visit contributes its own entry and exit pose; the matrices are
    asymmetric and carry distance, time, bearing and heading delta separately.
    """

    model = _decision_model(decision, settings)
    entries = [item.entry_pose_or_centroid() for item in decisions]
    exits = [item.exit_pose_or_centroid() for item in decisions]
    return build_transition_matrices(entries, exits, model)


def order_cost(
    decisions: Sequence[TargetDecision],
    decision: DecisionSettings,
    settings: ActionPointSettings,
    *,
    order: Optional[Sequence[int]] = None,
    closed: bool = False,
    depot_pose: Optional[TerminalPose] = None,
) -> float:
    """Predicted execution time of one visit order.

    Two terms the representation layer never prices: the move from one visit to
    the next (travel + turn + contact engagement at the real exit/entry poses)
    and the target's own cleaning, billed exactly once.

    Paths are **open** by default: the sequence starts at a fixed pose (the
    arm's home pose, or the first target when no depot is known) and ends after
    the last target. Nothing is appended to bring the tool back, because
    returning home is not part of the cleaning task and charging it would make
    every ordering look worse by the same invented amount. ``closed=True``
    adds exactly one closing leg when a caller genuinely needs a loop.
    """

    if not decisions:
        return 0.0
    model = _decision_model(decision, settings)
    matrices = decision_transition_matrices(decisions, decision, settings)
    internal = np.array(
        [internal_time(item, model) for item in decisions], dtype=np.float64
    )
    sequence = (
        list(range(len(decisions))) if order is None else [int(i) for i in order]
    )
    return path_time_s(
        sequence,
        internal,
        matrices,
        model,
        depot_pose=depot_pose,
        closed=closed,
    )


def build_transfer_matrix(
    decisions: Sequence[TargetDecision],
    decision: DecisionSettings,
    settings: ActionPointSettings,
) -> List[List[float]]:
    """Predicted visit-to-visit transition time, as an asymmetric matrix.

    This is the bridge between the cleaning problem and an ordering solver: the
    solver needs "how bad is it to go from i to j", and that number is produced
    by the frozen execution cost model from the real exit/entry poses. The
    matrix is asymmetric on purpose -- a visit's entry and exit poses differ, so
    leaving i for j is not the same motion as leaving j for i -- and it contains
    transfers only, never a target's own cleaning time.

    The zero diagonal is "no move", not a free transition.
    """

    return decision_transition_matrices(decisions, decision, settings).time_s.tolist()


def _identity_indices(pool: Sequence[TargetDecision]) -> Dict[int, int]:
    """Position of each decision in ``pool``, keyed by object identity.

    ``TargetDecision`` is a dataclass with list-valued fields, so ``list.index``
    would both be quadratic and compare whatever the fields happen to hold.
    Positions are about *which object* sits where, so identity is the right
    key.
    """

    return {id(item): index for index, item in enumerate(pool)}


def order_with_policy(
    decisions: Sequence[TargetDecision],
    decision: DecisionSettings,
    checkpoint_path,
    settings: ActionPointSettings,
    *,
    seed: int = 0,
    start: int = 0,
) -> List[TargetDecision]:
    """Order targets with the trained constructive policy.

    The policy answers only "in what order"; every cost it sees was produced by
    the frozen execution model, and its coordinate input is the real relative
    layout of the visits in millimetres. A policy that ranks badly is therefore
    measurable rather than silently authoritative.
    """

    if len(decisions) <= 2:
        return sorted(decisions, key=lambda d: d.region_index)
    model = _decision_model(decision, settings)
    matrices = decision_transition_matrices(decisions, decision, settings)
    coords = visit_positions_mm(matrices.entry_poses, matrices.exit_poses, model)
    policy = OrderingPolicy.from_checkpoint(checkpoint_path)
    order = policy.tour(matrices.time_s, coords=coords, seed=seed, start=start)
    return [decisions[index] for index in order]


def improve_order(
    decisions: Sequence[TargetDecision],
    decision: DecisionSettings,
    settings: ActionPointSettings,
    *,
    max_rounds: int = 8,
    depot_pose: Optional[TerminalPose] = None,
) -> List[TargetDecision]:
    """Nearest-neighbour insertion + 2-opt over the visit order.

    Both steps minimise the full open-path order cost (transitions plus each
    target's cleaning billed once), not travel alone. Deterministic: ties break
    on ``region_index``.
    """

    remaining = sorted(decisions, key=lambda d: d.region_index)
    if len(remaining) <= 1:
        return list(remaining)
    model = _decision_model(decision, settings)
    matrices = decision_transition_matrices(decisions, decision, settings)
    internal = np.array(
        [internal_time(item, model) for item in decisions], dtype=np.float64
    )
    positions = _identity_indices(decisions)

    def cost_of(sequence: Sequence[TargetDecision]) -> float:
        return path_time_s(
            [positions[id(item)] for item in sequence],
            internal,
            matrices,
            model,
            depot_pose=depot_pose,
        )

    ordered: List[TargetDecision] = [remaining.pop(0)]
    while remaining:
        best_key: Optional[Tuple[float, int]] = None
        best_item: Optional[TargetDecision] = None
        for item in remaining:
            cost = cost_of(list(ordered) + [item])
            key = (cost, int(item.region_index))
            if best_key is None or key < best_key:
                best_key, best_item = key, item
        assert best_item is not None  # remaining is non-empty
        ordered.append(best_item)
        remaining.remove(best_item)

    improved, rounds = True, 0
    while improved and rounds < max_rounds:
        improved, rounds = False, rounds + 1
        best_cost = cost_of(ordered)
        for i in range(len(ordered) - 1):
            for j in range(i + 1, len(ordered)):
                trial = (
                    ordered[:i]
                    + list(reversed(ordered[i : j + 1]))
                    + ordered[j + 1 :]
                )
                cost = cost_of(trial)
                if cost < best_cost - 1e-9:
                    ordered, best_cost, improved = trial, cost, True
    return ordered


def route_mask_in_image(
    route: Dict[str, object], shape: Tuple[int, ...]
) -> Optional[np.ndarray]:
    """Place a route's target mask into full-image coordinates.

    The representation layer reports ``route_mask`` inside the target's own
    bounding box -- that keeps per-target analysis cheap and is what
    ``export``/``feedback`` rely on. Cross-target reasoning (sequencing
    centroids, absorption) needs one common frame, so the mask is stamped back
    through ``bbox_xyxy`` here. Nothing is recomputed: the same pixels are
    merely relocated.
    """

    mask = route.get("route_mask", None)
    if not isinstance(mask, np.ndarray) or mask.ndim != 2 or not mask.any():
        return None
    if mask.shape == tuple(shape):
        return mask.astype(bool)
    bbox = route.get("bbox_xyxy") or route.get("path_bbox_xyxy")
    if not bbox:
        return None
    x1, y1 = int(bbox[0]), int(bbox[1])
    full = np.zeros(tuple(shape), dtype=bool)
    h, w = mask.shape
    # Guard against a bbox that does not match the crop: clamp to the image
    # instead of raising, because a partially out-of-frame target is still a
    # legitimate target.
    x2 = min(full.shape[1], x1 + w)
    y2 = min(full.shape[0], y1 + h)
    if x2 <= x1 or y2 <= y1:
        return None
    full[y1:y2, x1:x2] = mask[: y2 - y1, : x2 - x1]
    return full


def _footprint(
    shape: Tuple[int, ...], segments: Sequence[Dict[str, object]], radius_px: float
) -> np.ndarray:
    covered = np.zeros(shape, dtype=bool)
    for segment in segments:
        points = segment.get("action_points_xy", []) or []
        if not points:
            continue
        bounds, footprint = local_tool_coverage(shape, points, radius_px)
        x1, x2, y1, y2 = bounds
        if x2 <= x1 or y2 <= y1:
            continue
        covered[y1:y2, x1:x2] |= footprint
    return covered


def _diagnostic_records(
    ordered: Sequence[TargetDecision],
    routes: Sequence[Dict[str, object]],
) -> List[Dict[str, object]]:
    """Diagnostics for a run that did not need to rebuild the pool."""

    by_region = {int(r.get("region_index", -1)): r for r in routes}
    records: List[Dict[str, object]] = []
    for item in ordered:
        route = by_region.get(item.region_index)
        if route is None:
            continue
        records.append(
            {
                "phase": "joint_plan",
                "region_index": int(item.region_index),
                "status": "planned",
                "region_area_pixels": int(item.target_area_px),
                "carried_trajectory_type": str(
                    route.get("trajectory_primitive_type", "branch_sweep")
                ),
                "chosen_candidate_index": int(item.chosen),
                "declared_carrier_only": bool(item.declared_only),
                "trajectory_candidates": [
                    dict(candidate)
                    for candidate in route.get("trajectory_candidates", []) or []
                ],
            }
        )
    return records


def declared_carrier_decision(
    route: Dict[str, object],
    settings: ActionPointSettings,
    decision: DecisionSettings,
) -> Optional[TargetDecision]:
    """Decision for a target whose candidate pool was empty.

    The representation layer exports the skeleton traversal as a declared
    fallback in this case. Skipping such targets would silently drop every
    single-family arm, so the fallback is honoured as the carrier and the
    target still takes part in sequencing and absorption.
    """

    if not (route.get("points") or route.get("segments")):
        return None
    target_area = int(route.get("route_target_area_pixels", 0) or 0)
    if target_area <= 0:
        return None
    breakdown = route.get("path_motion_breakdown") or {}
    bbox = route.get("bbox_xyxy") or route.get("path_bbox_xyxy") or [0, 0, 1, 1]
    entry, exit_pose, pose_source = extract_route_terminals(route)
    return TargetDecision(
        region_index=int(route.get("region_index", -1)),
        target_area_px=target_area,
        uncovered_px=target_area,
        scores=[],
        chosen=0,
        sweep_length_px=float(breakdown.get("sweep_length_px", 0.0) or 0.0),
        transfer_length_px=float(breakdown.get("transfer_length_px", 0.0) or 0.0),
        turn_count=int(breakdown.get("turn_count", 0) or 0),
        contact_switch_count=int(
            breakdown.get("contact_switch_count", 0) or 0
        ),
        centroid_xy=(
            0.5 * (float(bbox[0]) + float(bbox[2])),
            0.5 * (float(bbox[1]) + float(bbox[3])),
        ),
        declared_only=True,
        entry_pose=entry,
        exit_pose=exit_pose,
        pose_source=pose_source,
    )


def sequence_decisions(
    decisions: Sequence[TargetDecision],
    decision: DecisionSettings,
    settings: ActionPointSettings,
    *,
    method: str,
    policy_checkpoint=None,
    policy_seed: int = 0,
) -> Tuple[List[TargetDecision], str]:
    """Run one sequencing method and say which one ran.

    Three methods share one cost definition (``order_cost``): the deterministic
    insertion + 2-opt baseline, the trained policy over single-visit nodes, and
    the cluster-constrained policy in :mod:`PRISM.system.gtsp_decoder`. Sharing
    the cost is what makes a comparison a comparison of *orderings* rather than
    of cost models.
    """

    name = str(method)
    if name in ("insertion_2opt", "greedy_2opt"):
        return improve_order(decisions, decision, settings), "insertion_2opt"
    if name == "policy":
        if policy_checkpoint is None:
            raise ValueError("sequencing method 'policy' needs a checkpoint")
        return (
            order_with_policy(
                decisions,
                decision,
                policy_checkpoint,
                settings,
                seed=policy_seed,
            ),
            "learned_policy",
        )
    if name == "gtsp_policy":
        from .gtsp_decoder import order_targets_with_gtsp

        if policy_checkpoint is None:
            raise ValueError("sequencing method 'gtsp_policy' needs a checkpoint")
        return (
            order_targets_with_gtsp(
                decisions,
                decision,
                checkpoint_path=policy_checkpoint,
                settings=settings,
                seed=policy_seed,
            ),
            "gtsp_learned_policy",
        )
    raise ValueError(
        "sequencing method must be one of 'insertion_2opt', 'policy', "
        f"'gtsp_policy', got {method!r}"
    )


def plan_joint(
    mask: np.ndarray,
    settings: ActionPointSettings,
    decision: Optional[DecisionSettings] = None,
    *,
    policy_checkpoint=None,
    policy_seed: int = 0,
    region_diagnostics: Optional[List[Dict[str, object]]] = None,
    method: Optional[str] = None,
) -> Tuple[List[Dict[str, object]], List[TargetDecision]]:
    """Plan the whole basin: arbitrate, sequence, absorb, export in order.

    ``method`` selects sequencing: ``insertion_2opt`` (deterministic baseline),
    ``policy`` (trained ordering policy over single visits) or ``gtsp_policy``
    (cluster-constrained policy over candidate-level clusters). ``None`` keeps
    the historical switch -- a checkpoint means ``policy``, no checkpoint means
    ``insertion_2opt`` -- so existing callers are unchanged.

    Returns routes in execution order plus the per-target decisions, so an
    evaluator or an audit can read exactly the objects the planner used.
    """

    binary = np.asarray(mask, dtype=bool)
    if not binary.any():
        return [], []
    if decision is None:
        decision = resolve_decision_settings({}, settings)
    if method is None:
        method = "policy" if policy_checkpoint is not None else "insertion_2opt"

    routes = action_routes_for_mask(binary, settings)
    if not routes:
        return [], []

    # An empty pool is NOT "no decision": the representation layer declared a
    # skeleton fallback carrier for it, and single-family arms (E01/E05/E06,
    # the closed-loop I3 arm) consist almost entirely of such targets. Those
    # targets therefore keep a decision built from their declared carrier.
    decisions: List[TargetDecision] = []
    for r in routes:
        item = arbitrate_target(r, settings, decision)
        if item is None:
            item = declared_carrier_decision(r, settings, decision)
        if item is not None:
            decisions.append(item)
    if not decisions:
        return [], []

    chosen_by_region = {d.region_index: d.chosen for d in decisions}

    # Rebuilding the pool is only necessary when the decision disagrees with
    # the declared carrier. On real masks that is a small minority of targets,
    # so skipping the rebuild when nothing moved avoids paying for the whole
    # candidate pipeline twice.
    needs_rebuild = any(
        int(chosen_by_region.get(int(r.get("region_index", -1)), 0)) != 0
        for r in routes
    )
    if needs_rebuild:
        def _selector(pool, region_index: int) -> int:
            return int(chosen_by_region.get(int(region_index), 0))

        rebuilt = {
            int(r.get("region_index", -1)): r
            for r in action_routes_for_mask(
                binary,
                settings,
                carrier_selector=_selector,
                region_diagnostics=region_diagnostics,
            )
        }
    else:
        rebuilt = {int(r.get("region_index", -1)): r for r in routes}

    # Sequencing prices motion, so it must see the geometry that will execute.
    # Arbitration scored candidate rows; the route that carries the winning
    # member is what runs, and its terminal poses and components are read here.
    decisions = [
        refresh_decision_geometry(item, rebuilt[item.region_index])
        if rebuilt.get(item.region_index) is not None
        else item
        for item in decisions
    ]

    ordered, ordering_method = sequence_decisions(
        decisions,
        decision,
        settings,
        method=method,
        policy_checkpoint=policy_checkpoint,
        policy_seed=policy_seed,
    )
    if not needs_rebuild and region_diagnostics is not None:
        # No rebuild happened, so the diagnostics must describe the routes
        # that are actually returned.
        region_diagnostics.extend(_diagnostic_records(ordered, routes))

    radius_px = float(settings.effective_coverage_diameter_px) / 2.0
    swept = np.zeros(binary.shape, dtype=bool)
    final: List[Dict[str, object]] = []
    for position, item in enumerate(ordered):
        route = rebuilt.get(item.region_index)
        if route is None:
            continue
        # ``route_mask`` arrives in the target's crop frame; absorption and
        # footprint accumulation need one common frame.
        target = route_mask_in_image(route, binary.shape)
        if target is not None and int(target.sum()) > 0:
            if int(np.logical_and(target, swept).sum()) >= int(target.sum()):
                # Fully absorbed by earlier physical footprints. The route is
                # kept as an audit record but must not execute again: clearing
                # its geometry is what makes "absorbed" true downstream, where
                # expand/evaluate/decon read the geometry and not the flag.
                route["absorbed"] = True
                route["absorbed_by_sequence_index"] = int(
                    _absorber(target, final, binary.shape)
                )
                route["points"] = []
                route["segments"] = []
                route["planned_sweep_segments"] = []
                route["planned_path_length_px"] = 0.0
                route["path_motion_breakdown"] = {
                    "sweep_length_px": 0.0,
                    "transfer_length_px": 0.0,
                    "turn_count": 0,
                    "contact_switch_count": 0,
                }
                final.append(route)
                continue
        footprint = _footprint(
            binary.shape, route.get("planned_sweep_segments") or [], radius_px
        )
        swept |= np.logical_and(binary, footprint)
        route["absorbed"] = False
        route["sequence_index"] = int(position)
        final.append(route)

    total_cost = order_cost(ordered, decision, settings)
    for route in final:
        route["sequence_target_count"] = int(len(final))
        route["sequence_ordering_method"] = str(ordering_method)
        route["predicted_order_cost_s"] = float(total_cost)
    return final, ordered


def _absorber(
    target: np.ndarray,
    previous: Sequence[Dict[str, object]],
    shape: Tuple[int, ...],
) -> int:
    """Sequence index of the earlier route whose target overlaps this one."""

    for index in range(len(previous) - 1, -1, -1):
        other = route_mask_in_image(previous[index], shape)
        if other is None:
            continue
        if np.logical_and(target, other).any():
            return int(index)
    return -1
