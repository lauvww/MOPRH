"""Candidate cost, coverage gate and deterministic tie-break.

This is the cost half of the decision layer. It scores the candidate rows that
the representation layer exports -- it never touches the routes' geometry, so
there is exactly one implementation of "what a candidate covers" (PRISM.utils)
and one of "what it costs" (here).

All three pieces are deliberately separate from the planner in ``plan.py`` so
they can be tested and changed without touching sequencing:

* ``score_row`` -- the unified multi-objective cost of one pool member;
* ``feasible_indices`` -- the coverage hard gate;
* ``select_index`` -- the minimum-cost choice with a fixed tie-break.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

from .cost import CandidateCostWeights, ExecutionCostModel

# Deterministic preference order for exact cost ties. A tie means the cost
# model cannot separate the candidates, so the declared family order decides --
# never the order they happen to appear in.
_TYPE_ORDER = ("branch_sweep", "contour_follow", "area_sweep")
_PATTERN_ORDER = ("skeleton_traversal", "contour_following", "lawnmower", "spiral")


def preference_key(row: Dict[str, object]) -> Tuple[int, int]:
    """Sort key expressing the declared family preference."""

    candidate_type = str(row.get("candidate_type", ""))
    pattern = str(row.get("pattern", ""))
    return (
        _TYPE_ORDER.index(candidate_type)
        if candidate_type in _TYPE_ORDER
        else len(_TYPE_ORDER),
        _PATTERN_ORDER.index(pattern)
        if pattern in _PATTERN_ORDER
        else len(_PATTERN_ORDER),
    )


def score_row(
    row: Dict[str, object],
    *,
    target_area_px: int,
    uncovered_px: int,
    new_coverage_px: int,
    bbox_diagonal_px: float,
    spacing_px: float,
    tool_diameter_px: float,
    weights: CandidateCostWeights,
    model: Optional[ExecutionCostModel] = None,
) -> Tuple[float, Dict[str, float]]:
    """Unified multi-objective cost of one exported candidate row.

    ``J = w1*CoverageLoss + w2*PathLength + w3*ActionComplexity + w4*Overlap``,
    with every term normalised so different targets are comparable. In
    execution-time mode the length term is replaced by predicted controller
    time; the remaining terms, the gate and the tie-break are identical, so the
    two modes differ only in what "cheaper" means.
    """

    target = max(1, int(uncovered_px))
    coverage = min(int(new_coverage_px), target)
    coverage_loss = 1.0 - (coverage / target)

    tool_width = max(1.0, float(tool_diameter_px))
    # The reference is the theoretical single-sweep traversal of the target: the
    # shortest any trajectory could possibly be while covering it once.
    single_sweep_length = max(1.0, int(target_area_px) / tool_width)
    length_norm = float(row.get("length", 0.0) or 0.0) / single_sweep_length

    action_reference = max(
        1.0, math.ceil(float(bbox_diagonal_px) / max(1.0, float(spacing_px)))
    )
    action_norm = min(
        1.0, float(row.get("action_count", 0) or 0) / action_reference
    )

    covered = float(row.get("coverage_pixels", 0) or 0)
    footprint = max(1.0, float(row.get("footprint_pixels", 0) or 1))
    overlap_penalty = max(0.0, 1.0 - covered / footprint)

    terms: Dict[str, float] = {
        "coverage_loss": float(coverage_loss),
        "action_complexity": float(action_norm),
        "overlap_penalty": float(overlap_penalty),
    }
    if model is not None:
        seconds = float(
            model.time_s(
                sweep_length_px=float(row.get("sweep_length", 0.0) or 0.0),
                transfer_length_px=float(row.get("transfer_length", 0.0) or 0.0),
                turn_count=int(row.get("turn_count", 0) or 0),
                contact_switch_count=int(row.get("contact_switch_count", 0) or 0),
            )
        )
        baseline = float(
            model.time_s(
                sweep_length_px=single_sweep_length,
                transfer_length_px=0.0,
                turn_count=0,
                contact_switch_count=0,
            )
        )
        terms["path_length"] = seconds / max(1e-9, baseline)
        terms["execution_time_s"] = seconds
    else:
        terms["path_length"] = float(length_norm)

    cost = (
        float(weights.coverage_loss) * terms["coverage_loss"]
        + float(weights.path_length) * terms["path_length"]
        + float(weights.action_complexity) * terms["action_complexity"]
        + float(weights.overlap_penalty) * terms["overlap_penalty"]
    )
    return float(cost), terms


def feasible_indices(
    new_coverages: Sequence[int],
    uncovered_target_pixels: int,
    tolerance: float,
) -> List[int]:
    """Indices whose coverage is within ``tolerance`` of the best on offer.

    Cleaning coverage is never traded away for a cheaper or shorter path: only
    near-best-covering candidates may compete on time, points and overlap. The
    dropped ones stay in the audit with ``feasible=False``, so the rejection is
    visible instead of silent.
    """

    if not new_coverages:
        return []
    best = max(int(value) for value in new_coverages)
    allowed_shortfall = max(
        0,
        int(round(float(tolerance) * max(1, int(uncovered_target_pixels)))),
    )
    return [
        index
        for index, value in enumerate(new_coverages)
        if int(value) + allowed_shortfall >= best
    ]


def select_index(
    rows: Sequence[Dict[str, object]],
    costs: Sequence[float],
    indices: Sequence[int],
) -> Optional[int]:
    """Index of the minimum-cost candidate within ``indices``.

    Ties resolve by the declared family preference, so the winner is
    independent of the order the pool happens to be stored in.
    """

    if not rows or not indices:
        return None
    best = int(indices[0])
    best_cost = float(costs[best])
    for index in indices[1:]:
        index = int(index)
        cost = float(costs[index])
        if cost < best_cost - 1e-12:
            best, best_cost = index, cost
        elif abs(cost - best_cost) <= 1e-12:
            if preference_key(rows[index]) < preference_key(rows[best]):
                best = index
    return int(best)
