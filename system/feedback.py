"""Closed-loop feedback driver for the plan's I/X/A/H experiments.

One loop skeleton serves every closed-loop arm; the arms differ only in
the registered ``LoopMethod`` flags, never in code paths (the project's
no-per-experiment-branching discipline):

- selection source: the joint planner's arbitration over PRISM's candidate
  pool, with either the length-normalised cost or the execution-time cost;
  single-family arms restrict the pool instead of bypassing arbitration;
- history: disable candidate families whose observed post-round residue
  exceeds the frozen floor (the full method's cross-round effectiveness
  use; A2 removes it);
- local correction: re-plan residual components individually instead of
  handing the whole residual to one planning call (the full method's
  local update; A3 removes it);
- feedback: A4/I1 execute the first plan only.

The planner only ever sees the perceived residual; the simulated truth
stays inside this module and is handed to the independent evaluator at
the end (plan 7.3). Acceptance uses the true residual against the frozen
acceptance threshold; stopping at the stop threshold while failing
acceptance is recorded as an error completion.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from PRISM.system.baselines.bcd import plan_boustrophedon
from PRISM.system.decon import (
    DecontaminationModel,
    dirty_pixels,
    execute_route,
)
from PRISM.system.ledger import LoopState
from PRISM.system.shape_rules import (
    family_for_bucket,
    load_rule_table,
    morphology_bucket,
)
from PRISM.utils.settings import ActionPointSettings

from PRISM.system.decision_settings import (
    DecisionSettings,
    resolve_decision_settings,
)
from PRISM.system.plan import plan_joint

# Frozen protocol constants (registered in docs/baselines.md).
HISTORY_RESIDUE_FLOOR = 0.25

# Where the learned ordering policy's weights live. Treated as data: the
# training project is retired, only the checkpoint survives.
DEFAULT_POLICY_CHECKPOINT = (
    Path(__file__).resolve().parents[1]
    / "checkpoints"
    / "ATSP"
    / "epoch_199.ckpt"
)
# Disableable families at route granularity: route dicts record the chosen
# candidate type ("branch_sweep" / "contour_follow" / "area_sweep"); lawnmower
# and spiral share the area_sweep type, so the area family is disabled as a
# whole (both settings knobs together). The skeleton family is the substrate
# and is never disabled.
_HISTORY_DISABLEABLE = ("contour_follow", "area_sweep")


@dataclass(frozen=True)
class LoopMethod:
    """One closed-loop arm of the experiment plan."""

    name: str
    planner: str = "prism"  # "prism" | "bcd"
    # Which decision cost the arbiter uses: "normalized_length" is the
    # normalised path-length term, "execution_time" the frozen controller
    # model. The pool itself (which families exist) is a representation
    # setting and stays on the resolved settings.
    cost_model: str = "normalized_length"
    # Sequencing method: "insertion_2opt" (deterministic baseline) or
    # "learned_policy" (the trained ordering policy's weights).
    ordering: str = "insertion_2opt"
    # Representation switch for the arm: "full" keeps every candidate family,
    # "skeleton_only" turns candidate generation off entirely.
    pool: str = "full"
    use_history: bool = False
    local_correction: bool = False
    shape_rules: bool = False
    feedback: bool = True
    max_rounds: int = 6

    def describe(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "planner": self.planner,
            "cost_model": self.cost_model,
            "ordering": self.ordering,
            "pool": self.pool,
            "use_history": self.use_history,
            "local_correction": self.local_correction,
            "shape_rules": self.shape_rules,
            "feedback": self.feedback,
            "max_rounds": self.max_rounds,
        }


def loop_method_registry() -> Dict[str, LoopMethod]:
    """Every closed-loop arm the plan defines (H3/H4 comparisons)."""

    return {
        # Baselines
        "I1": LoopMethod("I1", cost_model="normalized_length", feedback=False),
        "I2": LoopMethod("I2", cost_model="normalized_length"),
        "I3": LoopMethod(
            "I3", cost_model="normalized_length", pool="skeleton_only"
        ),
        "I4": LoopMethod(
            "I4",
            cost_model="normalized_length",
            shape_rules=True,
            local_correction=True,
        ),
        "X2": LoopMethod("X2", planner="bcd"),
        # Full method: execution-time cost + history + local correction, with
        # the learned ordering policy doing the sequencing.
        "FULL": LoopMethod(
            "FULL",
            cost_model="execution_time",
            ordering="learned_policy",
            use_history=True,
            local_correction=True,
        ),
        # Ablations of the full method, one factor at a time.
        "A1": LoopMethod(
            "A1",
            cost_model="normalized_length",
            use_history=True,
            local_correction=True,
        ),
        "A2": LoopMethod("A2", cost_model="execution_time", local_correction=True),
        "A3": LoopMethod("A3", cost_model="execution_time", use_history=True),
        "A4": LoopMethod(
            "A4",
            cost_model="execution_time",
            use_history=True,
            local_correction=True,
            feedback=False,
        ),
        # Ordering ablation: everything as FULL but with the baseline sequencer.
        "A5": LoopMethod(
            "A5",
            cost_model="execution_time",
            ordering="insertion_2opt",
            use_history=True,
            local_correction=True,
        ),
    }


def _route_points(route: Dict[str, object]) -> List[List[float]]:
    points: List[List[float]] = []
    for segment in route.get("planned_sweep_segments") or []:
        for point in segment.get("action_points_xy") or []:
            points.append([float(point[0]), float(point[1])])
    return points


def _offset_route(route: Dict[str, object], dx: int, dy: int) -> Dict[str, object]:
    """Translate a route planned in a cropped frame back to image coords."""

    shifted: Dict[str, object] = dict(route)
    segments = []
    for segment in route.get("planned_sweep_segments") or []:
        points = [
            [float(p[0]) + dx, float(p[1]) + dy]
            for p in segment.get("action_points_xy") or []
        ]
        new_segment = dict(segment)
        new_segment["action_points_xy"] = points
        segments.append(new_segment)
    shifted["planned_sweep_segments"] = segments
    if route.get("action_points_xy"):
        shifted["action_points_xy"] = [
            [float(p[0]) + dx, float(p[1]) + dy] for p in route["action_points_xy"]
        ]
    route_mask = route.get("route_mask")
    if isinstance(route_mask, np.ndarray) and route_mask.size:
        full = np.zeros(
            (route_mask.shape[0] + dy, route_mask.shape[1] + dx), dtype=bool
        )
        full[dy : dy + route_mask.shape[0], dx : dx + route_mask.shape[1]] = (
            route_mask
        )
        shifted["route_mask"] = full
    for key in ("bbox_xyxy", "path_bbox_xyxy"):
        if route.get(key):
            x1, y1, x2, y2 = [int(v) for v in route[key]]
            shifted[key] = [x1 + dx, y1 + dy, x2 + dx, y2 + dy]
    return shifted


def _component_crops(mask: np.ndarray) -> List[Tuple[np.ndarray, int, int]]:
    """(crop, dx, dy) for every 8-connected component of ``mask``."""

    import cv2

    count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    crops: List[Tuple[np.ndarray, int, int]] = []
    for label in range(1, count):
        ys, xs = np.nonzero(labels == label)
        if ys.size == 0:
            continue
        y1, y2 = int(ys.min()), int(ys.max())
        x1, x2 = int(xs.min()), int(xs.max())
        crop = mask[y1 : y2 + 1, x1 : x2 + 1]
        crops.append((crop, int(x1), int(y1)))
    return crops


def _plan_prism_whole(
    mask: np.ndarray,
    settings: ActionPointSettings,
    decision: Optional[DecisionSettings] = None,
    policy_checkpoint=None,
) -> List[Dict[str, object]]:
    """Whole-residual planning through the joint decision layer."""

    routes, _ = plan_joint(
        mask,
        settings,
        decision or resolve_decision_settings({}, settings),
        policy_checkpoint=policy_checkpoint,
    )
    return routes


def _plan_prism_components(
    mask: np.ndarray,
    settings: ActionPointSettings,
    family_for_component=None,
    decision: Optional[DecisionSettings] = None,
    policy_checkpoint=None,
) -> List[Dict[str, object]]:
    """Local correction: plan each residual component on its own.

    Cross-component merging is the whole-residual behaviour this
    deliberately avoids; each component keeps its own identity and
    history. With ``family_for_component`` the component's candidate pool
    is restricted first (the I4 shape-rule arm).
    """

    routes: List[Dict[str, object]] = []
    for crop, dx, dy in _component_crops(mask):
        component_settings = settings
        if family_for_component is not None:
            family = family_for_component(crop)
            if family is not None:
                component_settings = _with_single_family(settings, family)
        planned = _plan_prism_whole(
            crop, component_settings, decision, policy_checkpoint
        )
        for route in planned:
            routes.append(_offset_route(route, dx, dy))
    # Each component was planned in its own frame, so the planner numbered its
    # routes from zero. Renumber globally: downstream expanders key the unified
    # action representation on these ids, and duplicates would collide there.
    for position, route in enumerate(routes):
        route["instance_id"] = int(position)
        route["region_index"] = int(position + 1)
        route["sequence_index"] = int(position)
    return routes


def _with_single_family(
    settings: ActionPointSettings, family: str
) -> ActionPointSettings:
    return replace(
        settings,
        candidate_skeleton_enabled=(family == "skeleton"),
        candidate_contour_enabled=(family == "contour"),
        candidate_lawnmower_enabled=(family == "area"),
        candidate_spiral_enabled=(family == "area"),
    )


def _family_route_type(route: Dict[str, object]) -> str:
    return str(route.get("trajectory_primitive_type", "branch_sweep"))


def _route_predicted_time_s(
    route: Dict[str, object], settings: ActionPointSettings
) -> float:
    from PRISM.system.expand import expand_route
    from PRISM.system.cost import default_execution_model

    model = default_execution_model(settings)
    radius = float(settings.effective_coverage_diameter_px) / 2.0
    sequence = expand_route(route, execution_model=model, turn_run_px=radius)
    return float(sequence.time_s(model))


def _history_settings(
    state: LoopState,
    settings: ActionPointSettings,
    previous_round_index: int,
) -> Tuple[ActionPointSettings, List[str]]:
    """Disable candidate families whose observed residue exceeded the floor.

    Effectiveness is measured per family over the routes it served last
    round: the dirty share of each route's target region that survived
    the round. A family leaving more than the frozen floor of its targets
    dirty is removed from the next round's pool; the skeleton family is
    the substrate and is never disabled.
    """

    disabled: List[str] = []
    adjusted = settings
    for family in _HISTORY_DISABLEABLE:
        # ``family`` is a route-level candidate type (contour_follow /
        # area_sweep), matching what the route dict actually records.
        fractions: List[float] = []
        for target in state.targets.values():
            entry = None
            for candidate in reversed(target.entries):
                if candidate.get("round_index") == previous_round_index:
                    entry = candidate
                    break
            if entry is None:
                continue
            # Plan line: never read an interrupted route as evidence that
            # its primitive is ineffective (coverage loss caused by the
            # interruption must not be attributed to the primitive).
            if entry.get("execution_status", "completed") != "completed":
                continue
            if _family_route_type(entry["route"]) != family:
                continue
            before = float(entry["region_dirty_before_px"])
            after = float(entry["region_dirty_after_px"])
            if before <= 0.0:
                continue
            fractions.append(after / before)
        if fractions and float(np.median(fractions)) > HISTORY_RESIDUE_FLOOR:
            disabled.append(family)
    if disabled:
        area_disabled = "area_sweep" in disabled
        adjusted = replace(
            settings,
            candidate_contour_enabled=(
                settings.candidate_contour_enabled
                and "contour_follow" not in disabled
            ),
            candidate_lawnmower_enabled=(
                settings.candidate_lawnmower_enabled and not area_disabled
            ),
            candidate_spiral_enabled=(
                settings.candidate_spiral_enabled and not area_disabled
            ),
        )
    return adjusted, disabled


def _polyline_length(points) -> float:
    total = 0.0
    for (x1, y1), (x2, y2) in zip(points, points[1:]):
        total += float((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
    return total


def _truncate_polyline(points, max_len):
    """Points of one polyline up to ``max_len`` path length (>=2 or None)."""

    kept: List[List[float]] = [list(points[0])]
    acc = 0.0
    for (x1, y1), (x2, y2) in zip(points, points[1:]):
        step = float((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
        if acc + step <= max_len + 1e-9:
            kept.append([float(x2), float(y2)])
            acc += step
            continue
        if step > 1e-9:
            t = (max_len - acc) / step
            if t > 1e-9:
                kept.append([float(x1) + t * (float(x2) - float(x1)),
                             float(y1) + t * (float(y2) - float(y1))])
        break
    return kept if len(kept) >= 2 else None


def _cut_route_by_length_fraction(route, fraction):
    """Executed-only copy of a route, cut at ``fraction`` of its swept length.

    The task-time interruption (plan 7.2: perturbation defined by task
    time, never by action index) lands proportionally on swept length --
    in the frozen cost model sweep time is length at a fixed speed, so a
    length cut is the time cut. Only the executed part of the boundary
    polyline contacts the surface; the decontamination model therefore
    sees a genuinely interrupted execution.
    """

    if fraction >= 1.0:
        return dict(route)
    if fraction <= 0.0:
        return None
    segments = route.get("planned_sweep_segments") or []
    lengths = [_polyline_length(list(seg.get("action_points_xy") or []))
               for seg in segments]
    total = float(sum(lengths))
    if total <= 0.0:
        return None
    remaining = float(fraction) * total
    kept_segments = []
    for segment, seg_len in zip(segments, lengths):
        points = list(segment.get("action_points_xy") or [])
        if remaining >= seg_len - 1e-9:
            kept_segments.append(dict(segment))
            remaining -= seg_len
            continue
        truncated = _truncate_polyline(points, remaining)
        if truncated is not None:
            new_segment = dict(segment)
            new_segment["action_points_xy"] = truncated
            kept_segments.append(new_segment)
        remaining = 0.0
        break
    if not kept_segments:
        return None
    executed = dict(route)
    executed["planned_sweep_segments"] = kept_segments
    kept_points = [list(p) for seg in kept_segments
                   for p in seg.get("action_points_xy") or []]
    executed["action_points_xy"] = kept_points
    executed["_interrupted"] = True
    return executed


def _route_target_mask(
    route: Dict[str, object], perceived: np.ndarray
) -> np.ndarray:
    """The region a route acted on (for target bookkeeping)."""

    route_mask = route.get("route_mask")
    if isinstance(route_mask, np.ndarray) and route_mask.shape == perceived.shape:
        return route_mask.astype(bool)
    import cv2

    points = _route_points(route)
    if not points:
        return np.zeros_like(perceived, dtype=bool)
    count, labels = cv2.connectedComponents(perceived.astype(np.uint8), connectivity=8)
    picked: List[int] = []
    for x, y in points:
        xi, yi = int(round(x)), int(round(y))
        if 0 <= yi < labels.shape[0] and 0 <= xi < labels.shape[1]:
            label = int(labels[yi, xi])
            if label > 0:
                picked.append(label)
    if picked:
        values, counts = np.unique(np.asarray(picked), return_counts=True)
        return labels == int(values[int(np.argmax(counts))])
    return np.zeros_like(perceived, dtype=bool)


def run_loop(
    mask: np.ndarray,
    settings: ActionPointSettings,
    method: LoopMethod,
    decon: DecontaminationModel,
    *,
    budget_s: float,
    stop_px: float,
    accept_px: float,
    gt_mask: Optional[np.ndarray] = None,
    execution_fraction: float = 1.0,
) -> Dict[str, object]:
    """Run one closed-loop task and return the full execution record.

    ``execution_fraction < 1`` enables the plan 7.2 "partial action
    failure" scenario: each round may execute only that fraction of its
    planned task time, in plan order, with the boundary route cut
    geometrically (interrupted execution).
    """

    state = LoopState(mask)
    tool_radius = float(settings.effective_coverage_diameter_px) / 2.0
    all_routes: List[Dict[str, object]] = []
    stop_reason = "max_rounds"
    interrupted_round_count = 0
    started = time.perf_counter()

    round_index = 0
    while True:
        perceived = state.planning_mask()
        if not perceived.any():
            stop_reason = "residual_empty"
            break
        if not method.feedback and round_index >= 1:
            stop_reason = "one_shot"
            break
        if round_index >= int(method.max_rounds):
            stop_reason = "max_rounds"
            break
        if round_index >= 1 and state.cumulative_time_s >= float(budget_s):
            stop_reason = "budget"
            break

        round_settings = settings
        disabled_families: List[str] = []
        if method.use_history and round_index >= 1:
            round_settings, disabled_families = _history_settings(
                state, settings, round_index - 1
            )
        # Decision preferences for this arm: what a candidate costs, and how
        # targets are sequenced. Both live outside the representation layer.
        round_decision = resolve_decision_settings(
            {"decision": {"candidate_cost_model": method.cost_model}},
            round_settings,
        )
        policy_checkpoint = (
            DEFAULT_POLICY_CHECKPOINT
            if method.ordering == "learned_policy"
            and DEFAULT_POLICY_CHECKPOINT.is_file()
            else None
        )

        rule_table = load_rule_table() if method.shape_rules else None
        if method.planner == "bcd":
            routes = list(plan_boustrophedon(perceived, round_settings))
        elif method.shape_rules:
            routes = _plan_prism_components(
                perceived,
                round_settings,
                family_for_component=lambda crop: family_for_bucket(
                    morphology_bucket(crop), rule_table
                ),
                decision=round_decision,
                policy_checkpoint=policy_checkpoint,
            )
        elif method.local_correction:
            routes = _plan_prism_components(
                perceived,
                round_settings,
                decision=round_decision,
                policy_checkpoint=policy_checkpoint,
            )
        else:
            routes = _plan_prism_whole(
                perceived,
                round_settings,
                round_decision,
                policy_checkpoint,
            )

        if not routes:
            stop_reason = "no_routes"
            break

        residual_before = state.true_residual_px
        contacted_total = 0.0
        cleaned_total = 0.0
        round_time = 0.0
        planned_time_total = 0.0
        round_execution_budget = float("inf")
        if float(execution_fraction) < 1.0:
            planned_time_total = sum(
                _route_predicted_time_s(route, round_settings) for route in routes
            )
            round_execution_budget = float(execution_fraction) * planned_time_total
        executed_time = 0.0
        round_interrupted = False
        target_masks: List[np.ndarray] = []
        route_summaries: List[Dict[str, object]] = []
        primitive_counts: Dict[str, int] = {}
        for route in routes:
            route_time = _route_predicted_time_s(route, round_settings)
            execution_status = "completed"
            executed_route = route
            if executed_time + route_time > round_execution_budget + 1e-9:
                remaining_time = round_execution_budget - executed_time
                fraction = remaining_time / route_time if route_time > 0 else 0.0
                executed_route = _cut_route_by_length_fraction(route, fraction)
                if executed_route is None:
                    execution_status = "not_executed"
                    round_interrupted = True
                    break
                execution_status = "interrupted"
                round_interrupted = True
                route_time = remaining_time
            target_mask = _route_target_mask(route, perceived)
            # Region dirt mass BEFORE this round's execution (the history
            # denominator) -- captured before the decontamination mutates
            # the world state.
            region_dirty_before = float(state.true_dirt[target_mask].sum())
            stats = execute_route(
                executed_route, state.true_dirt, state.contact_count,
                decon, tool_radius,
            )
            contacted_total += stats["contacted_px"]
            cleaned_total += stats["cleaned_px"]
            executed_time += route_time
            round_time += route_time
            primitive = _family_route_type(route)
            primitive_counts[primitive] = primitive_counts.get(primitive, 0) + 1
            target_masks.append(target_mask)
            route_summaries.append(
                {
                    "route": route,
                    "primitive": primitive,
                    "contacted_px": stats["contacted_px"],
                    "cleaned_px": stats["cleaned_px"],
                    "region_dirty_before_px": region_dirty_before,
                    "region_dirty_after_px": 0.0,  # filled after the round
                    "execution_status": execution_status,
                }
            )
            all_routes.append(executed_route)
            if round_interrupted:
                break

        # Post-round region masses, measured once every route of the round
        # has executed (the history numerator).
        for summary, target_mask in zip(route_summaries, target_masks):
            summary["region_dirty_after_px"] = float(
                state.true_dirt[target_mask].sum()
            )

        # Accurate perception (plan 7.2 stage one): the reviewed residual
        # is the simulated truth.
        state.perceived_dirt = state.true_dirt.copy()
        state.register_round_targets(round_index, target_masks, route_summaries)
        state.rounds.append(
            _make_round_record(
                round_index,
                routes,
                contacted_total,
                cleaned_total,
                residual_before,
                state.true_residual_px,
                round_time,
                primitive_counts,
                disabled_families,
                interrupted=round_interrupted,
            )
        )
        if round_interrupted:
            interrupted_round_count += 1
        state.cumulative_time_s += round_time

        if state.perceived_residual_px <= float(stop_px):
            stop_reason = "stop_threshold"
            break
        if state.cumulative_time_s >= float(budget_s):
            stop_reason = "budget"
            break
        round_index += 1

    wall_time_s = time.perf_counter() - started
    final_true_residual_px = state.true_residual_px
    accepted = final_true_residual_px <= float(accept_px)
    error_completion = bool(stop_reason == "stop_threshold" and not accepted)

    result: Dict[str, object] = {
        "method": method.describe(),
        "rounds": len(state.rounds),
        "stop_reason": stop_reason,
        "cumulative_time_s": float(state.cumulative_time_s),
        "contacted_px": float(sum(r.contacted_px for r in state.rounds)),
        "cleaned_px": float(sum(r.cleaned_px for r in state.rounds)),
        "initial_dirt_px": float(state.initial_dirt_px),
        "final_true_residual_px": float(final_true_residual_px),
        "final_residual_ratio": (
            float(final_true_residual_px) / float(state.initial_dirt_px)
            if state.initial_dirt_px
            else 0.0
        ),
        "accepted": bool(accepted),
        "error_completion": error_completion,
        "execution_failure": interrupted_round_count > 0,
        "interrupted_rounds": int(interrupted_round_count),
        "wall_time_s": float(wall_time_s),
        "per_round": [
            {
                "round_index": r.round_index,
                "route_count": len(r.routes),
                "contacted_px": r.contacted_px,
                "cleaned_px": r.cleaned_px,
                "residual_before_px": r.residual_before_px,
                "residual_after_px": r.residual_after_px,
                "predicted_time_s": r.predicted_time_s,
                "primitive_counts": r.primitive_counts,
                "disabled_families": r.disabled_families,
                "interrupted": bool(r.interrupted),
                "stop_reason": r.stop_reason,
            }
            for r in state.rounds
        ],
        "target_count": len(state.targets),
    }

    if gt_mask is not None:
        gt = np.asarray(gt_mask) > 0
        residual_mask = dirty_pixels(state.true_dirt)
        gt_residual = np.logical_and(residual_mask, gt)
        result["gt_residual_px"] = float(gt_residual.sum())
        result["gt_residual_ratio"] = (
            float(gt_residual.sum()) / float(gt.sum()) if gt.any() else 0.0
        )

    result["_state"] = state
    result["_routes"] = all_routes
    return result


def _make_round_record(
    round_index: int,
    routes: List[Dict[str, object]],
    contacted_px: float,
    cleaned_px: float,
    residual_before_px: float,
    residual_after_px: float,
    predicted_time_s: float,
    primitive_counts: Dict[str, int],
    disabled_families: List[str],
    interrupted: bool = False,
):
    from PRISM.system.ledger import RoundRecord

    return RoundRecord(
        round_index=int(round_index),
        routes=list(routes),
        contacted_px=float(contacted_px),
        cleaned_px=float(cleaned_px),
        residual_before_px=float(residual_before_px),
        residual_after_px=float(residual_after_px),
        predicted_time_s=float(predicted_time_s),
        primitive_counts=dict(primitive_counts),
        disabled_families=list(disabled_families),
        interrupted=bool(interrupted),
    )
