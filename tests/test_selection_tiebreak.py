"""Direct tests of the selection layer's decision boundaries (audit I5).

The candidate suite exercised selection only through end-to-end behaviour,
so the tie-break order, the 1e-12 cost epsilon and the coverage-gate
shortfall rounding had no direct guard: a flip in any of them silently
 changes the selection distribution without failing a test.
"""

from __future__ import annotations

import pytest

from PRISM.utils.candidates import TrajectoryCandidate
from PRISM.utils.primitives import (
    AREA_SWEEP,
    BRANCH_SWEEP,
    CONTOUR_FOLLOW,
    CONTOUR_FOLLOWING,
    LAWNMOWER,
    SKELETON_TRAVERSAL,
    SPIRAL,
)
from PRISM.utils.selection import (
    feasible_candidates,
    select_trajectory_candidate,
)


def _candidate(candidate_type: str, pattern: str) -> TrajectoryCandidate:
    return TrajectoryCandidate(candidate_type=candidate_type, pattern=pattern)


class TestDeterministicTieBreak:
    def test_exact_tie_prefers_candidate_type_order(self):
        # Preference order is branch_sweep, then contour_follow, then
        # area_sweep -- independent of the input order.
        candidates = [
            _candidate(AREA_SWEEP, LAWNMOWER),
            _candidate(CONTOUR_FOLLOW, CONTOUR_FOLLOWING),
            _candidate(BRANCH_SWEEP, SKELETON_TRAVERSAL),
        ]
        costs = [(1.5, {}), (1.5, {}), (1.5, {})]
        chosen, _ = select_trajectory_candidate(candidates, costs)
        assert chosen.candidate_type == BRANCH_SWEEP
        reversed_candidates = list(reversed(candidates))
        reversed_costs = list(reversed(costs))
        chosen, _ = select_trajectory_candidate(reversed_candidates, reversed_costs)
        assert chosen.candidate_type == BRANCH_SWEEP

    def test_tie_within_epsilon_uses_pattern_order(self):
        # Two area_sweep candidates whose costs differ by less than 1e-12
        # are a tie: the pattern order (skeleton, contour, lawnmower,
        # spiral) decides, not the microscopic cost difference.
        candidates = [
            _candidate(AREA_SWEEP, SPIRAL),
            _candidate(AREA_SWEEP, LAWNMOWER),
        ]
        costs = [(1.0, {}), (1.0 - 5e-13, {})]
        chosen, _ = select_trajectory_candidate(candidates, costs)
        assert chosen.pattern == LAWNMOWER

    def test_cost_difference_beyond_epsilon_wins_outright(self):
        candidates = [
            _candidate(BRANCH_SWEEP, SKELETON_TRAVERSAL),
            _candidate(AREA_SWEEP, SPIRAL),
        ]
        costs = [(1.0, {}), (1.0 - 1e-9, {})]
        chosen, _ = select_trajectory_candidate(candidates, costs)
        assert chosen.pattern == SPIRAL

    def test_empty_pool_returns_none(self):
        assert select_trajectory_candidate([], []) is None


class TestCoverageHardGate:
    def test_shortfall_within_tolerance_is_kept(self):
        candidates = [
            _candidate(BRANCH_SWEEP, SKELETON_TRAVERSAL),
            _candidate(CONTOUR_FOLLOW, CONTOUR_FOLLOWING),
            _candidate(AREA_SWEEP, LAWNMOWER),
            _candidate(AREA_SWEEP, SPIRAL),
        ]
        # tolerance 0.001 over 1000 uncovered pixels allows a 1px shortfall.
        kept = feasible_candidates(
            candidates,
            {0: 100, 1: 100, 2: 99, 3: 98},
            uncovered_target_pixels=1000,
            tolerance=0.001,
        )
        assert [c.candidate_type for c in kept] == [
            BRANCH_SWEEP,
            CONTOUR_FOLLOW,
            AREA_SWEEP,
        ]
        assert kept[-1].pattern == LAWNMOWER

    def test_shortfall_rounding_is_pinned(self):
        # The allowed shortfall is int(round(tolerance * uncovered)); Python
        # rounds halves to even, so 0.0025 * 1000 = 2.5 allows 2 pixels, not
        # 3. The boundary is pinned here so a change is a decision, not an
        # accident.
        candidates = [
            _candidate(BRANCH_SWEEP, SKELETON_TRAVERSAL),
            _candidate(CONTOUR_FOLLOW, CONTOUR_FOLLOWING),
        ]
        kept = feasible_candidates(
            candidates,
            {0: 100, 1: 98},
            uncovered_target_pixels=1000,
            tolerance=0.0025,
        )
        assert [c.pattern for c in kept] == [SKELETON_TRAVERSAL, CONTOUR_FOLLOWING]
        dropped = feasible_candidates(
            candidates,
            {0: 100, 1: 97},
            uncovered_target_pixels=1000,
            tolerance=0.0025,
        )
        assert [c.pattern for c in dropped] == [SKELETON_TRAVERSAL]

    def test_empty_candidate_list(self):
        assert feasible_candidates([], {}, 100, 0.001) == []
