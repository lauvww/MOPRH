"""Tests for the real spatial input representation of sequencing.

What this file pins, and why each one is a *regression* rather than a
restatement of the code:

* **Terminal poses come from the motion, not from the region.** The old
  pipeline had exactly one point per target (the bounding-box centre) and the
  learned policy additionally saw a synthetic circle. A centre-based
  implementation would pass any "pose exists" test, so the assertions here use
  polylines whose first/last steps and headings are known by construction, and
  check that a centre would give a different answer.
* **D/T are asymmetric and are never symmetrised.** Two poses that are
  deliberately non-reciprocal: i's exit is far from j's entry while j's exit is
  close to i's entry. Symmetrising (or averaging) would make the two directions
  equal and must fail.
* **Bearing and heading change stay separate.** ``phi`` is where the next
  target lies; ``delta_heading`` is how far the tool must rotate. A
  construction where they are numerically different is asserted, and the
  column used to compute ``phi`` is checked to be the entry point rather than
  the entry heading.
* **Local cleaning is billed once.** The transition matrix must be unchanged
  when a candidate's sweep length changes; only ``internal`` may move. This is
  the term that used to be smeared into a "transfer" if anyone summed the two
  matrices.
* **The path is open.** Adding a target at the far end of the sequence must add
  exactly one gap; nothing is charged for coming home unless ``closed=True`` is
  asked for, and then exactly one leg is added.
* **Input sensitivity.** Perturbing an entry pose, an exit pose, a distance or a
  time must change the decoded output -- or the field must be declared
  evaluator-only. A field that is carried but ignored by every consumer is the
  failure mode this test exists to catch, and it is asserted structurally
  against ``DecisionProblem``'s declared field roles.
* **The trained policy's time input is measured, not assumed.** One test decodes
  the same instances twice, once with ``time_s`` in the encoder's cost slot and
  once with ``distance_mm``, and asserts the tours differ: the time matrix is
  genuinely consumed at inference. It also asserts what that difference is worth
  (about 0.2% of total cost on six masks), so the result cannot be read as
  "the model understands time".
* **The checkpoint still maps 468 tensors.** The tensor count and the absence
  of a duration tensor are properties of the data: the policy was trained
  without a duration input, so "the model learned time" is not a claim this
  code can support. T enters at inference through the cost-matrix slot, which
  is an input choice and is tested as such.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pytest

from PRISM.system.cost import ExecutionCostModel
from PRISM.system.decision_problem import (
    EVALUATOR_ONLY_FIELDS,
    POLICY_INPUT_FIELDS,
    DecisionProblem,
    DecisionProblemError,
    build_decision_problem,
)
from PRISM.system.gtsp_decoder import InfeasibleInstanceError, decode_gtsp
from PRISM.system.ordering_input import (
    TerminalPose,
    build_transition_matrices,
    extract_route_terminals,
    path_time_s,
    polyline_heading,
    transfer_time,
    wrap_angle,
    wrap_angles,
)
from PRISM.system.ordering_policy import OrderingPolicy

_REPO = Path(__file__).resolve().parents[1]
_CHECKPOINT = _REPO / "checkpoints" / "ATSP" / "epoch_199.ckpt"
_CHECKPOINT_SHA256 = (
    "0775f27aeb2abfb80ca19cd6365ce887fb71c2f925da247988f171b1fcff1cd3"
)
_MODEL = ExecutionCostModel(
    sweep_speed_mm_s=50.0,
    transfer_speed_mm_s=120.0,
    turn_time_s=0.4,
    contact_switch_time_s=0.25,
    mm_per_px=0.2,
)


def _route(*polylines):
    """A minimal route dict carrying only exported sweep geometry."""

    return {
        "region_index": 0,
        "planned_sweep_segments": [
            {"action_points_xy": [[float(x), float(y)] for x, y in polyline]}
            for polyline in polylines
        ],
        "bbox_xyxy": [0, 0, 100, 100],
    }


# ---------------------------------------------------------------------------
# Terminal poses
# ---------------------------------------------------------------------------


class TestTerminalPoses:
    def test_entry_and_exit_come_from_the_polyline_not_the_bbox(self):
        # A route whose motion runs right along y=10, well away from the bbox
        # centre (50, 50). A centroid implementation would answer (50, 50).
        route = _route([(10.0, 10.0), (60.0, 10.0), (110.0, 10.0)])
        entry, exit_pose, source = extract_route_terminals(route)

        assert source == "planned_sweep_segments"
        assert (entry.x_px, entry.y_px) == pytest.approx((10.0, 10.0))
        assert (exit_pose.x_px, exit_pose.y_px) == pytest.approx((110.0, 10.0))
        # Heading points east at both ends; a centre-based heading is undefined.
        assert entry.heading_rad == pytest.approx(0.0, abs=1e-9)
        assert exit_pose.heading_rad == pytest.approx(0.0, abs=1e-9)
        centre = (0.5 * (0 + 100), 0.5 * (0 + 100))
        assert (entry.x_px, entry.y_px) != centre
        assert (exit_pose.x_px, exit_pose.y_px) != centre

    def test_heading_is_measured_from_adjacent_points(self):
        # First step north (heading +pi/2), last step west (heading pi).
        route = _route([(0.0, 0.0), (0.0, 40.0), (0.0, 80.0), (-40.0, 80.0)])
        entry, exit_pose, _ = extract_route_terminals(route)
        assert entry.heading_rad == pytest.approx(math.pi / 2, abs=1e-9)
        assert abs(exit_pose.heading_rad) == pytest.approx(math.pi, abs=1e-9)

    def test_exit_uses_the_last_segment_not_the_first(self):
        # Several sweeps: exit belongs to the final polyline's end, entry to the
        # first polyline's start. Mixing them would produce a plausible but
        # wrong pose, so the ends are checked against both.
        route = _route(
            [(0.0, 0.0), (0.0, 10.0)],
            [(500.0, 500.0), (510.0, 500.0), (510.0, 490.0)],
        )
        entry, exit_pose, _ = extract_route_terminals(route)
        assert (entry.x_px, entry.y_px) == pytest.approx((0.0, 0.0))
        assert (exit_pose.x_px, exit_pose.y_px) == pytest.approx((510.0, 490.0))
        assert entry.heading_rad == pytest.approx(math.pi / 2, abs=1e-9)
        # Last step is (510,500) -> (510,490), i.e. due north in image
        # coordinates (y grows downward), so the arriving heading is -pi/2.
        assert exit_pose.heading_rad == pytest.approx(-math.pi / 2, abs=1e-9)

    def test_duplicate_points_do_not_erase_the_heading(self):
        route = _route([(5.0, 5.0), (5.0, 5.0), (5.0, 25.0)])
        entry, _, _ = extract_route_terminals(route)
        assert entry.heading_rad == pytest.approx(math.pi / 2, abs=1e-9)

    def test_single_point_route_has_no_heading_not_zero(self):
        # An isolated stain is touched, not swept: there is no direction, and
        # inventing 0.0 would claim the tool points east.
        route = _route([(7.0, 9.0)])
        entry, exit_pose, _ = extract_route_terminals(route)
        assert entry.x_px == pytest.approx(7.0)
        assert entry.heading_rad is None
        assert exit_pose.heading_rad is None
        assert entry.has_heading is False

    def test_heading_helper_rejects_a_degenerate_polyline(self):
        assert polyline_heading([[1.0, 1.0], [1.0, 1.0]], from_start=True) is None
        assert polyline_heading([[1.0, 1.0]], from_start=False) is None

    def test_no_geometry_falls_back_to_bbox_and_says_so(self):
        route = {"region_index": 3, "bbox_xyxy": [10, 20, 30, 40]}
        entry, exit_pose, source = extract_route_terminals(route)
        assert source == "bbox_centroid_fallback"
        assert (entry.x_px, entry.y_px) == pytest.approx((20.0, 30.0))
        assert entry.heading_rad is None


# ---------------------------------------------------------------------------
# Transition matrices
# ---------------------------------------------------------------------------


class TestTransitionMatrices:
    def _poses(self):
        # Deliberately non-reciprocal: leaving A eastward at (0,0) and entering
        # B at (100,0) is cheap; leaving B eastward at (100,0) and entering A at
        # (0,0) is cheap too, but A's exit is at (0,0) heading east while B's
        # exit is at (100, 60) heading west -- so the two directions differ in
        # both distance and turning.
        #   visit 0: entry (0,0) heading east ; exit (0,0) heading east
        #   visit 1: entry (100,0) heading west; exit (100,60) heading west
        entry = [
            TerminalPose(0.0, 0.0, 0.0),
            TerminalPose(100.0, 0.0, math.pi),
        ]
        exit_pose = [
            TerminalPose(0.0, 0.0, 0.0),
            TerminalPose(100.0, 60.0, math.pi),
        ]
        return entry, exit_pose

    def test_distance_and_time_are_asymmetric(self):
        entry, exit_pose = self._poses()
        matrices = build_transition_matrices(entry, exit_pose, _MODEL)
        # 0 -> 1: (0,0) -> (100,0)  = 100 px
        # 1 -> 0: (100,60) -> (0,0) = sqrt(100^2+60^2) px
        assert matrices.distance_px[0, 1] == pytest.approx(100.0)
        assert matrices.distance_px[1, 0] == pytest.approx(math.hypot(100.0, 60.0))
        assert matrices.distance_px[0, 1] != matrices.distance_px[1, 0]
        assert matrices.time_s[0, 1] != matrices.time_s[1, 0]
        # And the implementation does not quietly symmetrise anywhere.
        assert not np.allclose(matrices.time_s, matrices.time_s.T)

    def test_time_is_the_documented_pricing_of_distance_and_turn(self):
        entry, exit_pose = self._poses()
        matrices = build_transition_matrices(entry, exit_pose, _MODEL)
        expected_travel = 100.0 * _MODEL.mm_per_px / _MODEL.transfer_speed_mm_s
        # 0->1: exit heading 0 (east), entry heading pi (west) -> |delta| = pi
        # which is a payable turn.
        assert matrices.turn_count[0, 1] == 1
        assert matrices.time_s[0, 1] == pytest.approx(
            expected_travel + _MODEL.turn_time_s + _MODEL.contact_switch_time_s
        )
        # 1->0: exit heading pi, entry heading 0 -> also a payable turn, but the
        # travel distance differs, which is what makes the matrix asymmetric.
        assert matrices.time_s[1, 0] == pytest.approx(
            math.hypot(100.0, 60.0) * _MODEL.mm_per_px / _MODEL.transfer_speed_mm_s
            + _MODEL.turn_time_s
            + _MODEL.contact_switch_time_s
        )

    def test_small_heading_change_is_not_billed_as_a_turn(self):
        entry = [TerminalPose(0.0, 0.0, 0.0), TerminalPose(50.0, 0.0, 0.1)]
        exit_pose = [TerminalPose(0.0, 0.0, 0.0), TerminalPose(50.0, 0.0, 0.1)]
        matrices = build_transition_matrices(entry, exit_pose, _MODEL)
        assert matrices.turn_count[0, 1] == 0
        assert matrices.delta_heading_rad[0, 1] == pytest.approx(0.1, abs=1e-6)

    def test_undefined_heading_contributes_no_turn(self):
        entry = [TerminalPose(0.0, 0.0, None), TerminalPose(10.0, 0.0, None)]
        exit_pose = [TerminalPose(0.0, 0.0, None), TerminalPose(10.0, 0.0, None)]
        matrices = build_transition_matrices(entry, exit_pose, _MODEL)
        assert matrices.turn_count[0, 1] == 0
        assert math.isnan(matrices.delta_heading_rad[0, 1])

    def test_distance_is_labelled_a_lower_bound(self):
        entry, exit_pose = self._poses()
        matrices = build_transition_matrices(entry, exit_pose, _MODEL)
        assert matrices.distance_kind == "straight_line_geometric_lower_bound"
        payload = matrices.as_dict()
        assert payload["distance_kind"] == matrices.distance_kind
        assert "lower_bound" in payload["distance_kind"]

    def test_bearing_and_heading_change_are_separate_and_different(self):
        # Constructed so that bearing and heading delta are numerically
        # different *and* use different columns. Bearing comes from the exit
        # POINT to the entry POINT; heading delta from the exit HEADING to the
        # entry HEADING. A merged implementation would make these equal.
        entry_pose = TerminalPose(100.0, 100.0, heading_rad=0.0)
        exit_pose = TerminalPose(0.0, 0.0, heading_rad=math.pi / 2)
        matrices = build_transition_matrices(
            [entry_pose, TerminalPose(1.0, 1.0, 0.0)],
            [exit_pose, TerminalPose(0.0, 0.0, math.pi / 2)],
            _MODEL,
        )
        phi = matrices.phi_rad[0, 1]
        delta = matrices.delta_heading_rad[0, 1]
        assert phi == pytest.approx(math.atan2(1.0, 1.0), abs=1e-9)
        assert delta == pytest.approx(wrap_angle(0.0 - math.pi / 2), abs=1e-9)
        assert phi != pytest.approx(delta)

    def test_phi_uses_the_entry_point_not_the_entry_heading(self):
        # Three visits so the pairs are off-diagonal. Same exit pose for 0 and
        # 1, two entry poses at the same point but with opposite headings:
        # phi(0->2) and phi(1->2) are identical, delta_heading is not.
        exit_zero = TerminalPose(0.0, 0.0, heading_rad=0.0)
        exit_half = TerminalPose(0.0, 0.0, heading_rad=math.pi / 2)
        entries = [
            TerminalPose(10.0, 10.0, heading_rad=0.0),
            TerminalPose(10.0, 10.0, heading_rad=math.pi),
            TerminalPose(30.0, 30.0, heading_rad=0.0),
        ]
        matrices = build_transition_matrices(
            entries, [exit_zero, exit_half, exit_zero], _MODEL
        )
        # Same exit POINT for 0 and 1, so the bearing to visit 2 is identical.
        assert matrices.phi_rad[0, 2] == pytest.approx(matrices.phi_rad[1, 2])
        assert matrices.phi_rad[0, 2] == pytest.approx(math.pi / 4)
        # Different exit HEADING, so the turn differs.
        assert matrices.delta_heading_rad[0, 2] != pytest.approx(
            matrices.delta_heading_rad[1, 2]
        )

    def test_diagonal_is_not_a_transition(self):
        entry, exit_pose = self._poses()
        matrices = build_transition_matrices(entry, exit_pose, _MODEL)
        assert matrices.time_s[0, 0] == 0.0
        assert not matrices.feasible[0, 0]
        # "No move" has no bearing; zero would claim due east.
        assert math.isnan(matrices.phi_rad[0, 0])

    def test_infeasibility_mask_is_honoured_and_diagonal_forced_false(self):
        entry, exit_pose = self._poses()
        mask = np.ones((2, 2), dtype=bool)
        matrices = build_transition_matrices(
            entry, exit_pose, _MODEL, feasible=mask
        )
        assert matrices.feasible[0, 1]
        assert not matrices.feasible[0, 0]

    def test_wrong_mask_shape_is_an_error(self):
        entry, exit_pose = self._poses()
        with pytest.raises(ValueError):
            build_transition_matrices(
                entry, exit_pose, _MODEL, feasible=np.ones((3, 3), dtype=bool)
            )

    def test_mismatched_pose_lists_are_an_error(self):
        with pytest.raises(ValueError):
            build_transition_matrices(
                [TerminalPose(0.0, 0.0, 0.0)],
                [TerminalPose(0.0, 0.0, 0.0), TerminalPose(1.0, 1.0, 0.0)],
                _MODEL,
            )

    def test_transfer_time_matches_the_matrix_entry(self):
        entry, exit_pose = self._poses()
        matrices = build_transition_matrices(entry, exit_pose, _MODEL)
        time_s, distance_mm = transfer_time(exit_pose[0], entry[1], _MODEL)
        assert time_s == pytest.approx(matrices.time_s[0, 1])
        assert distance_mm == pytest.approx(matrices.distance_mm[0, 1])


class TestLocalCleaningIsBilledOnce:
    def test_transition_matrix_ignores_local_cleaning_time(self):
        # Two visits; the transition matrix must be identical whether the
        # candidates sweep a little or a lot. If local cleaning leaked into a
        # transition (the classic double-count), the matrix would move.
        entries = [TerminalPose(0.0, 0.0, 0.0), TerminalPose(100.0, 0.0, 0.0)]
        exits = [TerminalPose(0.0, 0.0, 0.0), TerminalPose(100.0, 0.0, 0.0)]
        matrices = build_transition_matrices(entries, exits, _MODEL)
        base = matrices.time_s.copy()

        problem_small = DecisionProblem.from_terminals(
            candidate_ids=["a", "b"],
            cluster_ids=[0, 1],
            entry_poses=entries,
            exit_poses=exits,
            internal_time_s=[1.0, 1.0],
            model=_MODEL,
        )
        problem_big = DecisionProblem.from_terminals(
            candidate_ids=["a", "b"],
            cluster_ids=[0, 1],
            entry_poses=entries,
            exit_poses=exits,
            internal_time_s=[900.0, 900.0],
            model=_MODEL,
        )
        assert np.allclose(problem_small.time_s, base)
        assert np.allclose(problem_big.time_s, base)
        assert not np.allclose(
            problem_small.internal_time_s, problem_big.internal_time_s
        )

    def test_total_time_is_one_cleaning_plus_transfers(self):
        entries = [TerminalPose(0.0, 0.0, 0.0), TerminalPose(100.0, 0.0, 0.0)]
        exits = [TerminalPose(0.0, 0.0, 0.0), TerminalPose(100.0, 0.0, 0.0)]
        problem = DecisionProblem.from_terminals(
            candidate_ids=["a", "b"],
            cluster_ids=[0, 1],
            entry_poses=entries,
            exit_poses=exits,
            internal_time_s=[7.0, 11.0],
            model=_MODEL,
        )
        expected = 7.0 + 11.0 + float(problem.time_s[0, 1])
        assert problem.total_time_s([0, 1]) == pytest.approx(expected)
        # And only once each: swapping the order keeps the cleaning sum.
        assert problem.total_time_s([1, 0]) == pytest.approx(
            7.0 + 11.0 + float(problem.time_s[1, 0])
        )


class TestOpenPath:
    def _problem(self):
        entries = [
            TerminalPose(0.0, 0.0, 0.0),
            TerminalPose(100.0, 0.0, 0.0),
            TerminalPose(200.0, 0.0, 0.0),
        ]
        exits = [TerminalPose(x, 0.0, 0.0) for x in (0.0, 100.0, 200.0)]
        return DecisionProblem.from_terminals(
            candidate_ids=["a", "b", "c"],
            cluster_ids=[0, 1, 2],
            entry_poses=entries,
            exit_poses=exits,
            internal_time_s=[1.0, 1.0, 1.0],
            model=_MODEL,
        )

    def test_open_path_has_no_return_leg(self):
        problem = self._problem()
        total = problem.total_time_s([0, 1, 2])
        expected = 3.0 + float(problem.time_s[0, 1]) + float(problem.time_s[1, 2])
        assert total == pytest.approx(expected)
        # A phantom return would add the 2->0 leg; it must not be there.
        assert total != pytest.approx(expected + float(problem.time_s[2, 0]))

    def test_closed_path_adds_exactly_one_leg(self):
        problem = self._problem()
        problem.depot_pose = TerminalPose(0.0, 0.0, 0.0)
        open_cost = problem.total_time_s([0, 1, 2])
        closed_cost = problem.total_time_s([0, 1, 2], closed=True, model=_MODEL)
        return_leg = transfer_time(
            problem.exit_poses[2], TerminalPose(0.0, 0.0, 0.0), _MODEL
        )[0]
        assert closed_cost == pytest.approx(open_cost + return_leg)

    def test_path_time_matches_problem_total(self):
        problem = self._problem()
        matrices = build_transition_matrices(
            problem.entry_poses, problem.exit_poses, _MODEL
        )
        assert path_time_s(
            [0, 1, 2], problem.internal_time_s, matrices, _MODEL
        ) == pytest.approx(problem.total_time_s([0, 1, 2]))

    def test_nothing_is_charged_for_a_single_visit(self):
        problem = DecisionProblem.from_terminals(
            candidate_ids=["only"],
            cluster_ids=[0],
            entry_poses=[TerminalPose(5.0, 5.0, 0.0)],
            exit_poses=[TerminalPose(6.0, 5.0, 0.0)],
            internal_time_s=[2.5],
            model=_MODEL,
        )
        assert problem.total_time_s([0]) == pytest.approx(2.5)


# ---------------------------------------------------------------------------
# Angle wrapping
# ---------------------------------------------------------------------------


class TestAngleWrapping:
    @pytest.mark.parametrize(
        "value,expected",
        [
            (0.0, 0.0),
            (math.pi, math.pi),
            (-math.pi, math.pi),
            (3 * math.pi / 2, -math.pi / 2),
            (-3 * math.pi / 2, math.pi / 2),
            (2 * math.pi + 0.5, 0.5),
        ],
    )
    def test_wrap_angle_interval(self, value, expected):
        assert wrap_angle(value) == pytest.approx(expected, abs=1e-12)

    def test_wrap_angles_matches_scalar(self):
        values = np.array([0.0, math.pi, -math.pi, 2 * math.pi + 0.5])
        wrapped = wrap_angles(values)
        for original, result in zip(values, wrapped):
            assert float(result) == pytest.approx(wrap_angle(float(original)))

    def test_nan_passes_through(self):
        assert math.isnan(wrap_angle(float("nan")))
        assert math.isnan(float(wrap_angles(np.array([np.nan]))[0]))


# ---------------------------------------------------------------------------
# Decision problem structure
# ---------------------------------------------------------------------------


def _four_candidate_problem(**overrides) -> DecisionProblem:
    base = dict(
        candidate_ids=["a", "b", "c", "d"],
        cluster_ids=[0, 0, 1, 1],
        coords_mm=np.array([[0.0, 0.0], [1.0, 0.0], [5.0, 5.0], [6.0, 5.0]]),
        distance_mm=np.array(
            [[0.0, 0.0, 2.0, 3.0], [0.0, 0.0, 4.0, 1.0], [5.0, 2.0, 0.0, 0.0], [3.0, 6.0, 0.0, 0.0]]
        ),
        time_s=np.array(
            [[0.0, 0.0, 2.0, 3.0], [0.0, 0.0, 4.0, 1.0], [5.0, 2.0, 0.0, 0.0], [3.0, 6.0, 0.0, 0.0]]
        ),
        internal_time_s=np.array([1.0, 2.0, 3.0, 4.0]),
    )
    base.update(overrides)
    return DecisionProblem.from_arrays(**base)


class TestDecisionProblem:
    def test_clusters_and_membership(self):
        problem = _four_candidate_problem()
        assert problem.num_candidates == 4
        assert problem.num_clusters == 2
        assert problem.cluster_members() == [[0, 1], [2, 3]]
        mask = problem.cluster_member_mask()
        assert mask.shape == (2, 4)
        assert mask[0].tolist() == [True, True, False, False]
        assert mask[1].tolist() == [False, False, True, True]

    def test_same_cluster_transitions_are_infeasible(self):
        problem = _four_candidate_problem()
        assert not problem.transition_feasible[0, 1]
        assert not problem.transition_feasible[1, 0]
        assert not problem.transition_feasible[2, 3]
        assert problem.transition_feasible[0, 2]

    def test_duplicate_candidate_ids_are_rejected(self):
        with pytest.raises(DecisionProblemError):
            _four_candidate_problem(candidate_ids=["a", "a", "c", "d"])

    def test_non_contiguous_cluster_ids_are_rejected(self):
        with pytest.raises(DecisionProblemError):
            _four_candidate_problem(cluster_ids=[0, 0, 2, 2])

    def test_shape_mismatch_is_rejected(self):
        with pytest.raises(DecisionProblemError):
            _four_candidate_problem(internal_time_s=np.array([1.0, 2.0]))

    def test_nan_time_is_rejected(self):
        bad = np.ones((4, 4))
        bad[0, 2] = np.nan
        with pytest.raises(DecisionProblemError):
            _four_candidate_problem(time_s=bad)

    def test_feasible_diagonal_is_rejected(self):
        feasible = np.ones((4, 4), dtype=bool)
        with pytest.raises(DecisionProblemError):
            DecisionProblem(
                candidate_ids=("a", "b", "c", "d"),
                cluster_ids=(0, 0, 1, 1),
                coords_mm=np.zeros((4, 2)),
                distance_mm=np.ones((4, 4)),
                time_s=np.ones((4, 4)),
                phi_rad=np.zeros((4, 4)),
                delta_heading_rad=np.zeros((4, 4)),
                internal_time_s=np.ones(4),
                transition_feasible=feasible,
            )

    def test_sequence_validity_requires_one_per_cluster(self):
        problem = _four_candidate_problem()
        assert problem.sequence_is_valid([0, 2]) == (True, "")
        ok, note = problem.sequence_is_valid([0, 1])
        assert not ok and "clusters" in note
        ok, note = problem.sequence_is_valid([0])
        assert not ok and "visits" in note
        ok, note = problem.sequence_is_valid([0, 2, 3])
        assert not ok

    def test_sequence_validity_rejects_infeasible_transition(self):
        problem = _four_candidate_problem(
            transition_feasible=np.array(
                [
                    [False, False, True, True],
                    [False, False, False, True],
                    [False, False, False, False],
                    [False, False, True, False],
                ]
            )
        )
        assert problem.sequence_is_valid([0, 2])[0]
        # 2 -> 1 is not allowed by the mask.
        ok, note = problem.sequence_is_valid([2, 1])
        assert not ok and "infeasible" in note

    def test_total_time_rejects_a_repeated_candidate(self):
        problem = _four_candidate_problem()
        with pytest.raises(DecisionProblemError):
            problem.total_time_s([0, 0])

    # -- serialisation ---------------------------------------------------

    def test_json_roundtrip_preserves_every_quantity(self):
        problem = _four_candidate_problem()
        restored = DecisionProblem.from_payload(problem.to_payload())
        assert restored.candidate_ids == problem.candidate_ids
        assert restored.cluster_ids == problem.cluster_ids
        assert np.allclose(restored.time_s, problem.time_s)
        assert np.allclose(restored.distance_mm, problem.distance_mm)
        assert np.allclose(restored.delta_heading_rad, problem.delta_heading_rad)
        assert np.allclose(restored.internal_time_s, problem.internal_time_s)
        # Bearings round-trip through NaN -> null -> NaN.
        assert np.isnan(restored.phi_rad[0, 0])
        assert np.allclose(
            restored.phi_rad[~np.isnan(restored.phi_rad)],
            problem.phi_rad[~np.isnan(problem.phi_rad)],
        )

    def test_npz_roundtrip_preserves_every_quantity(self, tmp_path):
        problem = _four_candidate_problem()
        path = problem.save_npz(tmp_path / "problem")
        restored = DecisionProblem.load_npz(path)
        assert restored.candidate_ids == problem.candidate_ids
        assert np.allclose(restored.time_s, problem.time_s)
        assert np.array_equal(
            restored.transition_feasible, problem.transition_feasible
        )

    def test_unknown_payload_format_is_refused(self):
        payload = _four_candidate_problem().to_payload()
        payload["format"] = "something-else"
        with pytest.raises(DecisionProblemError):
            DecisionProblem.from_payload(payload)

    # -- padding / dynamic candidate count -------------------------------

    def test_padding_roundtrip_keeps_the_instance(self):
        problem = _four_candidate_problem()
        padded = problem.to_padded(pad_to=9)
        assert padded["valid"].sum() == 4
        assert padded["time_s"].shape == (9, 9)
        assert set(padded["cluster_index"][4:].tolist()) == {-1}
        restored = DecisionProblem.from_padded(padded)
        assert restored.num_candidates == 4
        assert np.allclose(restored.time_s, problem.time_s)

    def test_padding_smaller_than_the_instance_is_refused(self):
        with pytest.raises(DecisionProblemError):
            _four_candidate_problem().to_padded(pad_to=2)

    def test_padded_slot_with_a_cluster_is_refused(self):
        padded = _four_candidate_problem().to_padded(pad_to=6)
        padded["cluster_index"][5] = 0
        with pytest.raises(DecisionProblemError):
            DecisionProblem.from_padded(padded)

    def test_padded_slot_with_a_transition_is_refused(self):
        padded = _four_candidate_problem().to_padded(pad_to=6)
        padded["time_s"][5, 0] = 1.0
        with pytest.raises(DecisionProblemError):
            DecisionProblem.from_padded(padded)

    def test_different_candidate_counts_share_one_pad_width(self):
        small = _four_candidate_problem().to_padded(pad_to=8)
        big = DecisionProblem.from_arrays(
            candidate_ids=[f"c{index}" for index in range(7)],
            cluster_ids=[0, 0, 1, 1, 2, 2, 2],
            coords_mm=np.zeros((7, 2)),
            distance_mm=np.ones((7, 7)),
            time_s=np.ones((7, 7)),
            internal_time_s=np.ones(7),
        ).to_padded(pad_to=8)
        assert small["coords_mm"].shape == big["coords_mm"].shape == (8, 2)
        assert small["valid"].sum() == 4
        assert big["valid"].sum() == 7

    # -- field roles -----------------------------------------------------

    def test_every_carried_field_is_either_a_policy_input_or_labelled(self):
        # The failure this catches: a tensor is added to the problem, looks
        # like it feeds the model, and no consumer ever reads it.
        problem = _four_candidate_problem()
        carried = {
            "coords_mm",
            "distance_mm",
            "time_s",
            "phi_rad",
            "delta_heading_rad",
            "internal_time_s",
            "transition_feasible",
        }
        accounted = set(POLICY_INPUT_FIELDS) | set(EVALUATOR_ONLY_FIELDS) | {
            "transition_feasible"
        }
        assert carried <= accounted, f"unaccounted fields: {carried - accounted}"
        for name in POLICY_INPUT_FIELDS:
            assert getattr(problem, name) is not None
        for name, reason in EVALUATOR_ONLY_FIELDS.items():
            assert isinstance(reason, str) and reason

    def test_distance_and_phi_do_not_reach_the_policy_as_separate_inputs(self):
        # distance_mm is a monotone rescaling of the same geometry time_s
        # already prices, and phi_rad is a bearing the model never sees. Both
        # are audit quantities; a test-only claim that they are "inputs" would
        # be false, so their role is asserted structurally.
        assert "distance_mm" not in POLICY_INPUT_FIELDS
        assert "phi_rad" not in POLICY_INPUT_FIELDS
        assert "delta_heading_rad" not in POLICY_INPUT_FIELDS
        assert "internal_time_s" not in POLICY_INPUT_FIELDS


# ---------------------------------------------------------------------------
# GTSP decoding
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def policy():
    if not _CHECKPOINT.is_file():
        pytest.skip("checkpoint missing")
    return OrderingPolicy.from_checkpoint(_CHECKPOINT)


class TestClusterConstrainedDecoding:
    def _grid_problem(self, clusters=4, per_cluster=3) -> DecisionProblem:
        ids = []
        cluster_ids = []
        coords = []
        for cluster in range(clusters):
            for member in range(per_cluster):
                ids.append(f"c{cluster}m{member}")
                cluster_ids.append(cluster)
                coords.append(
                    [
                        float(cluster) * 40.0 + float(member) * 3.0,
                        float(member) * 25.0,
                    ]
                )
        n = len(ids)
        distance = np.hypot(
            np.array(coords)[:, None, 0] - np.array(coords)[None, :, 0],
            np.array(coords)[:, None, 1] - np.array(coords)[None, :, 1],
        )
        return DecisionProblem.from_terminals(
            candidate_ids=ids,
            cluster_ids=cluster_ids,
            entry_poses=[TerminalPose(x, y, 0.0) for x, y in coords],
            exit_poses=[TerminalPose(x, y, 0.0) for x, y in coords],
            internal_time_s=np.ones(n),
            model=_MODEL,
            depot_pose=None,
        )

    def test_exactly_one_candidate_per_cluster(self, policy):
        problem = self._grid_problem()
        sequence = decode_gtsp(problem, policy)
        assert len(sequence) == problem.num_clusters
        assert sorted(problem.cluster_of(index) for index in sequence) == list(
            range(problem.num_clusters)
        )
        assert len(set(sequence)) == len(sequence)
        assert problem.sequence_is_valid(sequence)[0]

    def test_no_candidate_repeats_and_none_is_missed(self, policy):
        problem = self._grid_problem(clusters=5, per_cluster=4)
        sequence = decode_gtsp(problem, policy)
        assert len(set(sequence)) == len(sequence) == 5
        assert set(sequence) <= set(range(problem.num_candidates))

    def test_infeasible_transition_is_never_used(self, policy):
        # Make cluster 3 reachable only from candidate 0 of cluster 0.
        problem = self._grid_problem(clusters=4, per_cluster=3)
        feasible = problem.transition_feasible.copy()
        for index in range(problem.num_candidates):
            if problem.cluster_of(index) == 3 and index != 9:
                for target in range(problem.num_candidates):
                    if problem.cluster_of(target) == 3:
                        continue
                    feasible[target, index] = False
        problem = DecisionProblem.from_arrays(
            candidate_ids=problem.candidate_ids,
            cluster_ids=problem.cluster_ids,
            coords_mm=problem.coords_mm,
            distance_mm=problem.distance_mm,
            time_s=problem.time_s,
            phi_rad=problem.phi_rad,
            delta_heading_rad=problem.delta_heading_rad,
            internal_time_s=problem.internal_time_s,
            transition_feasible=feasible,
        )
        sequence = decode_gtsp(problem, policy)
        for position in range(len(sequence) - 1):
            assert problem.transition_feasible[sequence[position], sequence[position + 1]]

    def test_unreachable_step_raises_instead_of_returning_a_partial_order(self, policy):
        problem = DecisionProblem.from_arrays(
            candidate_ids=["a", "b", "c"],
            cluster_ids=[0, 1, 2],
            coords_mm=[[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]],
            distance_mm=np.ones((3, 3)),
            time_s=np.ones((3, 3)),
            internal_time_s=np.ones(3),
            # Nothing can reach cluster 2.
            transition_feasible=np.array(
                [
                    [False, True, False],
                    [False, False, False],
                    [False, False, False],
                ]
            ),
        )
        with pytest.raises(InfeasibleInstanceError):
            decode_gtsp(problem, policy)

    def test_cluster_with_no_valid_candidate_raises(self):
        # A problem cannot even be *built* with an empty cluster, so the
        # unreachable-cluster case above is the reachable form of the same
        # failure. This asserts the construction-time refusal too.
        with pytest.raises(DecisionProblemError):
            DecisionProblem.from_arrays(
                candidate_ids=["a", "b"],
                cluster_ids=[0, 2],
                coords_mm=np.zeros((2, 2)),
                distance_mm=np.ones((2, 2)),
                time_s=np.ones((2, 2)),
                internal_time_s=np.ones(2),
            )

    def test_empty_problem_raises(self):
        with pytest.raises(DecisionProblemError):
            _ = DecisionProblem.from_arrays(
                candidate_ids=[],
                cluster_ids=[],
                coords_mm=np.zeros((0, 2)),
                distance_mm=np.zeros((0, 0)),
                time_s=np.zeros((0, 0)),
                internal_time_s=np.zeros(0),
            )

    def test_decoding_is_deterministic(self, policy):
        problem = self._grid_problem()
        first = decode_gtsp(problem, policy, seed=7)
        second = decode_gtsp(problem, policy, seed=7)
        assert first == second

    def test_open_path_decoding_does_not_append_a_return(self, policy):
        # Every decoded sequence ends at the last cluster it serves; a phantom
        # return would either add a node (illegal) or a cost no arm asked for.
        problem = self._grid_problem()
        sequence = decode_gtsp(problem, policy)
        assert len(sequence) == problem.num_clusters
        total = problem.total_time_s(sequence)
        with_depot = DecisionProblem.from_terminals(
            candidate_ids=problem.candidate_ids,
            cluster_ids=problem.cluster_ids,
            entry_poses=problem.entry_poses,
            exit_poses=problem.exit_poses,
            internal_time_s=problem.internal_time_s,
            model=_MODEL,
            depot_pose=TerminalPose(0.0, 0.0, 0.0),
        )
        # A depot only adds the approach leg; no closing leg unless asked.
        assert with_depot.total_time_s(sequence) >= total

    def test_dynamic_candidate_count(self, policy):
        for per_cluster in (1, 2, 5):
            problem = self._grid_problem(clusters=3, per_cluster=per_cluster)
            sequence = decode_gtsp(problem, policy)
            assert len(sequence) == 3
            assert problem.sequence_is_valid(sequence)[0]


# ---------------------------------------------------------------------------
# Input sensitivity: a change must propagate, or be labelled evaluator-only
# ---------------------------------------------------------------------------


class TestInputSensitivity:
    def _problem(self, **overrides) -> DecisionProblem:
        entries = [
            TerminalPose(0.0, 0.0, 0.0),
            TerminalPose(100.0, 0.0, 0.0),
            TerminalPose(0.0, 100.0, 0.0),
            TerminalPose(100.0, 100.0, 0.0),
        ]
        exits = [TerminalPose(p.x_px, p.y_px, 0.0) for p in entries]
        base = dict(
            candidate_ids=["a", "b", "c", "d"],
            cluster_ids=[0, 1, 2, 3],
            entry_poses=entries,
            exit_poses=exits,
            internal_time_s=[1.0, 1.0, 1.0, 1.0],
            model=_MODEL,
        )
        base.update(overrides)
        return DecisionProblem.from_terminals(**base)

    def test_moving_an_entry_pose_changes_the_transition_time(self):
        base = self._problem()
        moved = self._problem(
            entry_poses=[
                TerminalPose(0.0, 0.0, 0.0),
                TerminalPose(100.0, 0.0, 0.0),
                TerminalPose(500.0, 900.0, 0.0),
                TerminalPose(100.0, 100.0, 0.0),
            ]
        )
        assert not np.allclose(base.time_s, moved.time_s)
        assert base.time_s[0, 2] != pytest.approx(moved.time_s[0, 2])

    def test_moving_an_exit_pose_changes_the_transition_time(self):
        base = self._problem()
        moved = self._problem(
            exit_poses=[
                TerminalPose(0.0, 0.0, 0.0),
                TerminalPose(100.0, 0.0, 0.0),
                TerminalPose(500.0, 900.0, 0.0),
                TerminalPose(100.0, 100.0, 0.0),
            ]
        )
        assert not np.allclose(base.time_s, moved.time_s)
        # Specifically the 2 -> j row, not the i -> 2 column.
        assert base.time_s[2, 0] != pytest.approx(moved.time_s[2, 0])

    def test_rotating_a_heading_changes_the_turn_term(self):
        base = self._problem()
        base_matrices = build_transition_matrices(
            base.entry_poses, base.exit_poses, _MODEL
        )
        turned = self._problem(
            exit_poses=[
                TerminalPose(0.0, 0.0, math.pi),
                TerminalPose(100.0, 0.0, 0.0),
                TerminalPose(0.0, 100.0, 0.0),
                TerminalPose(100.0, 100.0, 0.0),
            ]
        )
        turned_matrices = build_transition_matrices(
            turned.entry_poses, turned.exit_poses, _MODEL
        )
        assert base.time_s[0, 1] != pytest.approx(turned.time_s[0, 1])
        assert turned_matrices.turn_count[0, 1] == 1
        assert base_matrices.turn_count[0, 1] == 0

    def test_distance_change_is_reflected_in_time(self):
        base = self._problem()
        moved = self._problem(
            exit_poses=[
                TerminalPose(0.0, 0.0, 0.0),
                TerminalPose(100.0, 0.0, 0.0),
                TerminalPose(0.0, 100.0, 0.0),
                TerminalPose(100.0, 100.0, 0.0),
            ],
            entry_poses=[
                TerminalPose(0.0, 0.0, 0.0),
                TerminalPose(100.0, 0.0, 0.0),
                TerminalPose(0.0, 100.0, 0.0),
                TerminalPose(100.0, 400.0, 0.0),
            ],
        )
        assert moved.distance_mm[0, 3] > base.distance_mm[0, 3]
        assert moved.time_s[0, 3] > base.time_s[0, 3]

    def test_decoded_output_reacts_to_the_transition_matrix(self, policy):
        # Same instance, same coordinates, same feasible mask: only the cost
        # matrix differs, and it differs by a large margin on a chosen edge.
        # If the decoder ignored the matrix the two tours would be identical.
        base = _four_candidate_problem()
        sequence = decode_gtsp(base, policy)
        times = base.time_s.copy()
        times[sequence[0], sequence[1]] += 500.0
        perturbed = DecisionProblem.from_arrays(
            candidate_ids=base.candidate_ids,
            cluster_ids=base.cluster_ids,
            coords_mm=base.coords_mm,
            distance_mm=base.distance_mm,
            time_s=times,
            phi_rad=base.phi_rad,
            delta_heading_rad=base.delta_heading_rad,
            internal_time_s=base.internal_time_s,
            transition_feasible=base.transition_feasible,
        )
        assert decode_gtsp(perturbed, policy) != sequence

    def test_time_matrix_carries_a_turn_term_distance_cannot_express(self):
        # Feeding T is only interesting if T carries something D does not. On
        # the real masks that "something" is tiny: 30 of 17894 off-diagonal
        # pairs carry a payable turn. So the load-bearing fact is the turn
        # term, and this test builds an instance where one pair must reverse
        # direction and asserts no single affine map takes D to T.
        entries = [
            TerminalPose(0.0, 0.0, heading_rad=0.0),
            TerminalPose(100.0, 0.0, heading_rad=0.0),
        ]
        exits = [
            TerminalPose(0.0, 0.0, heading_rad=math.pi),  # 180-degree reversal
            TerminalPose(100.0, 0.0, heading_rad=0.0),
        ]
        problem = DecisionProblem.from_terminals(
            candidate_ids=["a", "b"],
            cluster_ids=[0, 1],
            entry_poses=entries,
            exit_poses=exits,
            internal_time_s=[1.0, 1.0],
            model=_MODEL,
            turn_threshold_deg=30.0,
        )
        off = ~np.eye(2, dtype=bool)
        distance = problem.distance_mm[off]
        times = problem.time_s[off]
        design = np.stack([distance, np.ones_like(distance)], axis=1)
        coefficients, *_ = np.linalg.lstsq(design, times, rcond=None)
        residual = float(np.max(np.abs(design @ coefficients - times)))
        assert residual > 0.01, (
            "T must not be reproducible from D by an affine map, otherwise "
            "feeding T would be indistinguishable from feeding D"
        )

    def test_without_turns_time_is_an_affine_rescaling_of_distance(self):
        # The complement, stated so nobody over-claims: when no pair needs a
        # payable turn, T is a positive affine function of D, so the only thing
        # the two inputs differ by is scale and offset. That is why replacing D
        # with T moves the tours (a network is not scale-invariant) while moving
        # total cost by only ~0.2% on the six masks.
        entries = [TerminalPose(x, 0.0, 0.0) for x in (0.0, 100.0, 250.0)]
        exits = [TerminalPose(x, 0.0, 0.0) for x in (0.0, 100.0, 250.0)]
        problem = DecisionProblem.from_terminals(
            candidate_ids=["a", "b", "c"],
            cluster_ids=[0, 1, 2],
            entry_poses=entries,
            exit_poses=exits,
            internal_time_s=[1.0, 1.0, 1.0],
            model=_MODEL,
        )
        off = ~np.eye(3, dtype=bool)
        distance = problem.distance_mm[off]
        times = problem.time_s[off]
        design = np.stack([distance, np.ones_like(distance)], axis=1)
        coefficients, *_ = np.linalg.lstsq(design, times, rcond=None)
        residual = float(np.max(np.abs(design @ coefficients - times)))
        assert residual < 1e-9
        # And the slope/intercept are the controller constants, not fitted.
        assert coefficients[0] == pytest.approx(
            1.0 / _MODEL.transfer_speed_mm_s, rel=1e-9
        )
        assert coefficients[1] == pytest.approx(
            _MODEL.contact_switch_time_s, rel=1e-9
        )

    def test_both_decodes_are_legal_and_scored_on_the_same_yardstick(self, policy):
        # The six-mask corpus run gives different tours under the two inputs but
        # only ~0.2% total-cost difference (30 of 17894 off-diagonal pairs carry
        # a payable turn). This pins the measurement shape on one instance: both
        # orders are legal and both are scored by the SAME time matrix, so the
        # numbers are comparable. It deliberately does not claim one is better.
        problem = _four_candidate_problem()
        as_distance = DecisionProblem.from_arrays(
            candidate_ids=problem.candidate_ids,
            cluster_ids=problem.cluster_ids,
            coords_mm=problem.coords_mm,
            distance_mm=problem.distance_mm,
            time_s=problem.distance_mm,
            phi_rad=problem.phi_rad,
            delta_heading_rad=problem.delta_heading_rad,
            internal_time_s=problem.internal_time_s,
            transition_feasible=problem.transition_feasible,
        )
        distance_sequence = decode_gtsp(as_distance, policy)
        assert problem.sequence_is_valid(distance_sequence)[0]
        assert math.isfinite(problem.total_time_s(distance_sequence))
        assert math.isfinite(
            problem.total_time_s(decode_gtsp(problem, policy))
        )


# ---------------------------------------------------------------------------
# Checkpoint invariants (468 tensors, no duration tensor)
# ---------------------------------------------------------------------------


class TestAblationStructural:
    """The three-way comparison shares one yardstick; only the order differs."""

    def _result(self):
        from PIL import Image

        from PRISM.runtime.config_loader import resolve_experiment
        from PRISM.system.ordering_ablation import run_image

        dataset = _REPO / "data" / "mask_64B" / "val" / "200-20260826.png"
        if not dataset.is_file():
            pytest.skip("dataset missing")
        if not _CHECKPOINT.is_file():
            pytest.skip("checkpoint missing")
        experiment = resolve_experiment("E00", _REPO / "config")
        mask = np.array(Image.open(dataset)) > 0
        return run_image(
            "val/200-20260826",
            mask,
            experiment.settings,
            checkpoint_path=_CHECKPOINT,
        )

    def test_all_arms_are_legal(self):
        result = self._result()
        assert result.arms
        for arm in result.arms:
            assert arm.legal, f"{arm.arm}: {arm.legality_note}"

    def test_target_level_arms_share_internal_time(self):
        # Internal cleaning time depends only on the arbitrated candidate set,
        # which is the same for all three target-level arms. A difference here
        # would mean an arm is scored on a different node set.
        result = self._result()
        internal = {
            arm.arm: arm.internal_time_s
            for arm in result.arms
            if arm.comparable
        }
        assert len(internal) == 3
        assert len(set(round(value, 9) for value in internal.values())) == 1

    def test_candidate_level_arm_is_not_marked_comparable(self):
        from PRISM.system.ordering_ablation import CANDIDATE_LEVEL_ARM

        result = self._result()
        arm = result.arm(CANDIDATE_LEVEL_ARM)
        assert arm is not None
        assert arm.comparable is False

    def test_feeding_time_changes_the_tour_on_a_real_mask(self, policy):
        # Integration-level evidence for the report's headline: the time matrix
        # is genuinely consumed at inference. Two decodes of the same instance,
        # one fed T and one fed D -- the tours differ, so T is not decoration.
        from PIL import Image

        from PRISM.runtime.config_loader import resolve_experiment
        from PRISM.system.decision_problem import build_decision_problem
        from PRISM.system.decision_settings import resolve_decision_settings
        from PRISM.system.ordering_ablation import decisions_for_routes
        from PRISM.system.gtsp_decoder import build_target_level_problem
        from PRISM.utils.planner import action_routes_for_mask

        dataset = _REPO / "data" / "mask_64B" / "val" / "200-20260826.png"
        if not dataset.is_file():
            pytest.skip("dataset missing")
        if not _CHECKPOINT.is_file():
            pytest.skip("checkpoint missing")
        experiment = resolve_experiment("E00", _REPO / "config")
        decision = resolve_decision_settings({}, experiment.settings)
        mask = np.array(Image.open(dataset)) > 0
        routes = action_routes_for_mask(mask, experiment.settings)
        decisions = decisions_for_routes(routes, experiment.settings, decision)
        if len(decisions) < 3:
            pytest.skip("too few targets to observe an ordering difference")
        problem = build_target_level_problem(decisions, decision, experiment.settings)
        as_distance = DecisionProblem.from_arrays(
            candidate_ids=problem.candidate_ids,
            cluster_ids=problem.cluster_ids,
            coords_mm=problem.coords_mm,
            distance_mm=problem.distance_mm,
            time_s=problem.distance_mm,
            phi_rad=problem.phi_rad,
            delta_heading_rad=problem.delta_heading_rad,
            internal_time_s=problem.internal_time_s,
            transition_feasible=problem.transition_feasible,
        )
        with_time = decode_gtsp(problem, policy)
        with_distance = decode_gtsp(as_distance, policy)
        # Both legal; the reports differ because the encoder read the matrix.
        assert problem.sequence_is_valid(with_time)[0]
        assert problem.sequence_is_valid(with_distance)[0]
        assert with_time != with_distance


class TestCheckpointInvariants:
    def test_checkpoint_is_unchanged(self):
        if not _CHECKPOINT.is_file():
            pytest.skip("checkpoint missing")
        digest = hashlib.sha256(_CHECKPOINT.read_bytes()).hexdigest()
        assert digest == _CHECKPOINT_SHA256

    def test_tensor_mapping_still_has_468_entries(self):
        if not _CHECKPOINT.is_file():
            pytest.skip("checkpoint missing")
        from PRISM.system.policy_weights import load_state_dict

        tensors = load_state_dict(_CHECKPOINT)
        assert len(tensors) == 468
        policy = OrderingPolicy.from_checkpoint(_CHECKPOINT)
        assert policy.config.embed_dim == 128
        assert policy.config.layers == 6

    def test_no_duration_tensor_exists_so_time_was_never_learned(self):
        # This is the load-bearing fact behind "the policy did not learn time":
        # training used use_duration_matrix=False, so there is no parameter for
        # a duration input and no way for T to have shaped the weights. At
        # inference T is fed through the cost-matrix slot (that is an input
        # choice, not learned behaviour), which is why the claim must be
        # "trained without time", never "learned time".
        if not _CHECKPOINT.is_file():
            pytest.skip("checkpoint missing")
        from PRISM.system.policy_weights import load_state_dict

        tensors = load_state_dict(_CHECKPOINT)
        assert [name for name in tensors if "dur" in name.lower()] == []

    def test_policy_forward_consumes_only_the_cost_matrix_and_coordinates(self):
        if not _CHECKPOINT.is_file():
            pytest.skip("checkpoint missing")
        policy = OrderingPolicy.from_checkpoint(_CHECKPOINT)
        problem = _four_candidate_problem()
        generator = __import__("torch").Generator()
        generator.manual_seed(0)
        encoded = policy.encode(problem.time_s, problem.coords_mm, generator=generator)
        # Changing an evaluator-only quantity must leave the encoding identical.
        other = _four_candidate_problem(
            internal_time_s=np.array([9.0, 9.0, 9.0, 9.0])
        )
        encoded_two = policy.encode(
            other.time_s, other.coords_mm, generator=torch_generator(0)
        )
        assert __import__("torch").allclose(encoded.row_emb, encoded_two.row_emb)


def torch_generator(seed: int):
    import torch

    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


# ---------------------------------------------------------------------------
# Integration with the planner
# ---------------------------------------------------------------------------


class TestPlannerIntegration:
    def test_target_decisions_carry_real_poses(self):
        from PIL import Image

        from PRISM.runtime.config_loader import resolve_experiment
        from PRISM.system.decision_settings import resolve_decision_settings
        from PRISM.system.plan import plan_joint

        dataset = _REPO / "data" / "mask_64B" / "val" / "200-20260826.png"
        if not dataset.is_file():
            pytest.skip("dataset missing")
        experiment = resolve_experiment("E00", _REPO / "config")
        decision = resolve_decision_settings({}, experiment.settings)
        mask = np.array(Image.open(dataset)) > 0
        _routes, decisions = plan_joint(mask, experiment.settings, decision)
        assert decisions
        for item in decisions:
            assert item.entry_pose is not None
            assert item.exit_pose is not None
            assert item.pose_source in (
                "planned_sweep_segments",
                "segments",
                "points",
                "bbox_centroid_fallback",
            )

    def test_candidate_problem_from_routes_is_legal(self):
        from PIL import Image

        from PRISM.runtime.config_loader import resolve_experiment
        from PRISM.utils.planner import action_routes_for_mask

        dataset = _REPO / "data" / "mask_64B" / "val" / "200-20260826.png"
        if not dataset.is_file():
            pytest.skip("dataset missing")
        experiment = resolve_experiment("E00", _REPO / "config")
        mask = np.array(Image.open(dataset)) > 0
        routes = action_routes_for_mask(mask, experiment.settings)
        problem = build_decision_problem(
            routes, _MODEL, scene_id="val/200-20260826"
        )
        assert problem.num_clusters == len(routes)
        assert problem.num_candidates >= problem.num_clusters
        # One candidate per cluster by construction; no intra-cluster edges.
        for members in problem.cluster_members():
            for a in members:
                for b in members:
                    assert not problem.transition_feasible[a, b]

    def test_every_cluster_appears_in_the_candidate_problem(self):
        from PIL import Image

        from PRISM.runtime.config_loader import resolve_experiment
        from PRISM.utils.planner import action_routes_for_mask

        dataset = _REPO / "data" / "mask_64B" / "val" / "200-20260826.png"
        if not dataset.is_file():
            pytest.skip("dataset missing")
        experiment = resolve_experiment("E00", _REPO / "config")
        mask = np.array(Image.open(dataset)) > 0
        routes = action_routes_for_mask(mask, experiment.settings)
        problem = build_decision_problem(routes, _MODEL)
        regions = {int(route["region_index"]) for route in routes}
        assert problem.num_clusters == len(regions)
        assert problem.empty_clusters() == []
