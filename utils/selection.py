"""Unified cost and selection for multi-candidate cleaning trajectories.

Every actionable target produces several candidate trajectories; this module
scores them with one shared multi-objective cost, filters out candidates that
sacrifice cleaning coverage, and picks the minimum-cost survivor with a
deterministic tie-break. Selection is by cost only, never by a stain-shape rule.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .candidates import TrajectoryCandidate
from .primitives import (
    AREA_SWEEP,
    BRANCH_SWEEP,
    CONTOUR_FOLLOW,
    CONTOUR_FOLLOWING,
    LAWNMOWER,
    SKELETON_TRAVERSAL,
    SPIRAL,
)
from .weights import CandidateCostWeights, ExecutionCostModel

# Re-exported for callers that historically imported the weight type from the
# selection module; the definition now lives in the leaf ``weights`` module.
__all__ = [
    "CandidateCostWeights",
    "feasible_candidates",
    "select_trajectory_candidate",
    "trajectory_cost",
]

# Deterministic preference order for exact cost ties.
_CANDIDATE_ORDER = (BRANCH_SWEEP, CONTOUR_FOLLOW, AREA_SWEEP)
_PATTERN_ORDER = (SKELETON_TRAVERSAL, CONTOUR_FOLLOWING, LAWNMOWER, SPIRAL)


def trajectory_cost(
    candidate: TrajectoryCandidate,
    *,
    target_area_pixels: int,
    uncovered_target_pixels: int,
    new_coverage_pixels: int,
    bbox_diagonal_px: float,
    spacing_px: float,
    tool_diameter_px: float,
    weights: CandidateCostWeights,
    length_reference_px: float = 0.0,
    execution_model: Optional[ExecutionCostModel] = None,
    execution_time_reference_s: float = 0.0,
) -> Tuple[float, Dict[str, float]]:
    """Unified multi-objective cost of one trajectory candidate.

    ``J = w1 * CoverageLoss + w2 * PathLength + w3 * ActionComplexity
    + w4 * OverlapPenalty``, with every term normalized so the comparison is
    scale-free across targets. Coverage loss is measured against the
    currently uncovered pixels of this target, so shared swept credit from
    earlier targets cannot make a candidate look artificially good. Path
    length is normalized against the shortest traversal the candidate set can
    achieve (``length_reference_px``), floored by the theoretical single-sweep
    length of the target area.

    The action-complexity term is a representation-scale metric (encoded
    action points), reported in the audit terms but weighted zero by
    default: it is not an execution-complexity driver, because the frozen
    controller cost prices motion components, not point counts, and point
    counts differ by encoding family rather than by execution difficulty.

    When ``execution_model`` is given, the length term is replaced by the
    predicted execution time under that frozen controller-level model
    (sweep + transfer + turn + contact-switch time, normalized the same way).
    The remaining terms, the coverage hard gate and the tie-break are
    untouched, so the two modes differ only in what "cheaper" means. The raw
    seconds are reported in the audit terms either way.
    """

    target = max(1, int(uncovered_target_pixels))
    coverage = int(min(new_coverage_pixels, target))
    coverage_loss = 1.0 - (coverage / target)
    tool_width = max(1.0, float(tool_diameter_px))
    # The length term is a ratio to the shortest traversal the candidate set
    # can achieve, floored by the theoretical single-sweep length. It is
    # deliberately not clamped: a candidate that takes k times longer than the
    # best available traversal pays k times the path-length weight, so thin
    # targets (where every candidate saturates an absolute reference) still
    # discriminate instead of collapsing onto the action-count term.
    single_sweep_length = max(1.0, int(target_area_pixels) / tool_width)
    length_reference = max(1.0, single_sweep_length, float(length_reference_px))
    length_norm = float(candidate.path_length_px) / length_reference
    action_reference = max(
        1.0, math.ceil(float(bbox_diagonal_px) / max(1.0, float(spacing_px)))
    )
    action_norm = min(1.0, float(candidate.action_count) / action_reference)
    footprint = max(1, int(candidate.footprint_pixels))
    covered = int(np.asarray(candidate.coverage_mask, dtype=bool).sum())
    overlap_penalty = 1.0 - (covered / footprint)
    terms = {
        "coverage_loss": float(coverage_loss),
        "action_complexity": float(action_norm),
        "overlap_penalty": float(overlap_penalty),
    }
    if execution_model is not None:
        execution_time_s = float(
            execution_model.time_s(
                sweep_length_px=float(candidate.sweep_length_px),
                transfer_length_px=float(candidate.transfer_length_px),
                turn_count=int(candidate.turn_count),
                contact_switch_count=int(candidate.contact_switch_count),
            )
        )
        single_sweep_time_s = float(
            execution_model.time_s(
                sweep_length_px=single_sweep_length,
                transfer_length_px=0.0,
                turn_count=0,
                contact_switch_count=0,
            )
        )
        time_reference = max(
            1e-9, single_sweep_time_s, float(execution_time_reference_s)
        )
        terms["path_length"] = float(execution_time_s / time_reference)
        terms["execution_time_s"] = execution_time_s
        path_term = terms["path_length"]
    else:
        terms["path_length"] = float(length_norm)
        path_term = terms["path_length"]
    cost = (
        float(weights.coverage_loss) * terms["coverage_loss"]
        + float(weights.path_length) * path_term
        + float(weights.action_complexity) * terms["action_complexity"]
        + float(weights.overlap_penalty) * terms["overlap_penalty"]
    )
    return float(cost), terms


def feasible_candidates(
    candidates: List[TrajectoryCandidate],
    new_coverages: Dict[int, int],
    uncovered_target_pixels: int,
    tolerance: float,
) -> List[TrajectoryCandidate]:
    """Keep candidates whose coverage loss is within tolerance of the best.

    Cleaning coverage is never traded away for cheaper or shorter paths: a
    candidate may only win on length/actions/overlap among the near-best
    covering options. The dropped candidates remain in the audit with
    ``feasible=False``, so the rejection is visible instead of silent.
    """

    if not candidates:
        return []
    best = max(
        int(new_coverages.get(index, 0)) for index in range(len(candidates))
    )
    allowed_shortfall = max(
        0, int(round(float(tolerance) * max(1, int(uncovered_target_pixels))))
    )
    return [
        candidate
        for index, candidate in enumerate(candidates)
        if int(new_coverages.get(index, 0)) + allowed_shortfall >= best
    ]


def select_trajectory_candidate(
    candidates: Sequence[TrajectoryCandidate],
    costs: Sequence[Tuple[float, Dict[str, float]]],
) -> Optional[Tuple[TrajectoryCandidate, Dict[str, float]]]:
    """Pick the minimum-cost candidate with a deterministic tie-break."""

    if not candidates:
        return None
    best_index = 0
    best_cost = costs[0][0]
    for index in range(1, len(candidates)):
        cost = costs[index][0]
        if cost < best_cost - 1e-12:
            best_index, best_cost = index, cost
        elif abs(cost - best_cost) <= 1e-12:
            current = candidates[best_index]
            challenger = candidates[index]
            current_key = (
                _CANDIDATE_ORDER.index(current.candidate_type)
                if current.candidate_type in _CANDIDATE_ORDER
                else len(_CANDIDATE_ORDER),
                _PATTERN_ORDER.index(current.pattern)
                if current.pattern in _PATTERN_ORDER
                else len(_PATTERN_ORDER),
            )
            challenger_key = (
                _CANDIDATE_ORDER.index(challenger.candidate_type)
                if challenger.candidate_type in _CANDIDATE_ORDER
                else len(_CANDIDATE_ORDER),
                _PATTERN_ORDER.index(challenger.pattern)
                if challenger.pattern in _PATTERN_ORDER
                else len(_PATTERN_ORDER),
            )
            if challenger_key < current_key:
                best_index = index
    return candidates[best_index], dict(costs[best_index][1])
