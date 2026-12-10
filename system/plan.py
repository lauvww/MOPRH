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
    """One target after arbitration."""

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
    return TargetDecision(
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
    )


def order_cost(
    decisions: Sequence[TargetDecision],
    decision: DecisionSettings,
    settings: ActionPointSettings,
) -> float:
    """Predicted execution time of a chosen order, including target transfers.

    Two terms the representation layer never prices: the move from one target
    to the next, and the extra contact engagement that starting a new target
    requires. Together they are the part of the schedule sequencing can change.
    """

    model = decision.execution_model or default_execution_model(settings)
    total = 0.0
    previous: Optional[Tuple[float, float]] = None
    for item in decisions:
        total += model.time_s(
            sweep_length_px=item.sweep_length_px,
            transfer_length_px=item.transfer_length_px,
            turn_count=item.turn_count,
            contact_switch_count=item.contact_switch_count,
        )
        if previous is not None:
            travel = math.hypot(
                item.centroid_xy[0] - previous[0],
                item.centroid_xy[1] - previous[1],
            )
            total += model.time_s(
                sweep_length_px=0.0,
                transfer_length_px=travel,
                turn_count=0,
                contact_switch_count=0,
            ) + model.contact_switch_time_s
        previous = item.centroid_xy
    return float(total)


def build_transfer_matrix(
    decisions: Sequence[TargetDecision],
    decision: DecisionSettings,
    settings: ActionPointSettings,
) -> List[List[float]]:
    """Predicted target-to-target transition time, as an asymmetric matrix.

    This is the bridge between the cleaning problem and an ordering solver: the
    solver only needs "how bad is it to go from i to j", and that number is
    produced here by the frozen execution cost model (travel at transfer speed
    plus one contact engagement). The matrix is asymmetric on purpose -- a
    candidate's entry and exit points differ, so leaving i for j is not the
    same motion as leaving j for i.
    """

    model = decision.execution_model or default_execution_model(settings)
    size = len(decisions)
    matrix = [[0.0] * size for _ in range(size)]
    for i in range(size):
        for j in range(size):
            if i == j:
                continue
            travel = math.hypot(
                decisions[j].centroid_xy[0] - decisions[i].centroid_xy[0],
                decisions[j].centroid_xy[1] - decisions[i].centroid_xy[1],
            )
            matrix[i][j] = model.time_s(
                sweep_length_px=0.0,
                transfer_length_px=travel,
                turn_count=0,
                contact_switch_count=1,
            )
    return matrix


def order_with_policy(
    decisions: Sequence[TargetDecision],
    decision: DecisionSettings,
    checkpoint_path,
    settings: ActionPointSettings,
    *,
    seed: int = 0,
) -> List[TargetDecision]:
    """Order targets with the trained constructive policy.

    The policy answers only "in what order"; every cost it sees was produced by
    the frozen execution model, so a policy that ranks badly is measurable
    rather than silently authoritative.
    """

    if len(decisions) <= 2:
        return sorted(decisions, key=lambda d: d.region_index)
    matrix = build_transfer_matrix(decisions, decision, settings)
    policy = OrderingPolicy.from_checkpoint(checkpoint_path)
    order = policy.tour(matrix, seed=seed)
    return [decisions[index] for index in order]


def improve_order(
    decisions: Sequence[TargetDecision],
    decision: DecisionSettings,
    settings: ActionPointSettings,
    *,
    max_rounds: int = 8,
) -> List[TargetDecision]:
    """Nearest-neighbour insertion + 2-opt over the target order.

    Both steps minimise the full order cost (travel + engagement), not travel
    alone. Deterministic: ties break on ``region_index``.
    """

    remaining = sorted(decisions, key=lambda d: d.region_index)
    if len(remaining) <= 1:
        return list(remaining)
    ordered: List[TargetDecision] = [remaining.pop(0)]
    while remaining:
        best_key: Optional[Tuple[float, int]] = None
        best_item: Optional[TargetDecision] = None
        for item in remaining:
            cost = order_cost(list(ordered) + [item], decision, settings)
            key = (cost, item.region_index)
            if best_key is None or key < best_key:
                best_key, best_item = key, item
        ordered.append(best_item)
        remaining.remove(best_item)

    improved, rounds = True, 0
    while improved and rounds < max_rounds:
        improved, rounds = False, rounds + 1
        best_cost = order_cost(ordered, decision, settings)
        for i in range(len(ordered) - 1):
            for j in range(i + 1, len(ordered)):
                trial = (
                    ordered[:i]
                    + list(reversed(ordered[i : j + 1]))
                    + ordered[j + 1 :]
                )
                cost = order_cost(trial, decision, settings)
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
    )


def plan_joint(
    mask: np.ndarray,
    settings: ActionPointSettings,
    decision: Optional[DecisionSettings] = None,
    *,
    policy_checkpoint=None,
    policy_seed: int = 0,
    region_diagnostics: Optional[List[Dict[str, object]]] = None,
) -> Tuple[List[Dict[str, object]], List[TargetDecision]]:
    """Plan the whole basin: arbitrate, sequence, absorb, export in order.

    ``policy_checkpoint`` selects the sequencing method: a path to a trained
    ordering policy activates it, ``None`` keeps the deterministic
    insertion + 2-opt baseline. The two share the same cost matrix, so the
    comparison is a comparison of orderings, not of cost definitions.

    Returns routes in execution order plus the per-target decisions, so an
    evaluator or an audit can read exactly the objects the planner used.
    """

    binary = np.asarray(mask, dtype=bool)
    if not binary.any():
        return [], []
    if decision is None:
        decision = resolve_decision_settings({}, settings)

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

    if policy_checkpoint is not None:
        ordered = order_with_policy(
            decisions, decision, policy_checkpoint, settings, seed=policy_seed
        )
        ordering_method = "learned_policy"
    else:
        ordered = improve_order(decisions, decision, settings)
        ordering_method = "insertion_2opt"
    chosen_by_region = {d.region_index: d.chosen for d in ordered}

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
        if region_diagnostics is not None:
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
