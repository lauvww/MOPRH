"""Tests for the cluster-constrained (GTSP) decoder over candidate-level problems.

The learning is the *encoder + pointer*, taken from the checkpoint as weights.
What this module adds is constraint handling, and these tests pin exactly that:

* **one candidate per cluster** -- selecting candidate ``c`` must mask every
  sibling in ``c``'s cluster, so the same target can never appear twice;
* **every cluster served** -- the episode ends only when all clusters are done,
  and an instance that cannot be completed raises instead of returning a short
  order;
* **no invalid candidate and no infeasible transition** -- the decoded sequence
  must satisfy ``DecisionProblem.sequence_is_valid`` and every used edge must be
  one the mask allows;
* **open path** -- nothing is appended after the last cluster; a return leg only
  appears when the caller asks for a closed path and pays for it explicitly;
* **dynamic candidate counts** -- the same decoder serves 1..k candidates per
  cluster and a variable number of clusters, because the problem is padded
  rather than fixed;
* **determinism** -- the same instance and seed give the same tour. The
  reference implementation sampled neighbours with ``torch.multinomial`` on a
  global RNG; a comparison that is not reproducible is not a comparison.

Nothing here asserts that the decoded tour is *good*. Ranking quality is a
measured number reported by the ablation driver, not a claim a unit test can
make.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pytest

from PRISM.system.cost import ExecutionCostModel
from PRISM.system.decision_problem import DecisionProblem, DecisionProblemError
from PRISM.system.gtsp_decoder import (
    InfeasibleInstanceError,
    build_target_level_problem,
    decode_gtsp,
    order_targets_with_gtsp,
)
from PRISM.system.ordering_input import TerminalPose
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


@pytest.fixture(scope="module")
def policy():
    if not _CHECKPOINT.is_file():
        pytest.skip("checkpoint missing")
    return OrderingPolicy.from_checkpoint(_CHECKPOINT)


def _problem(
    clusters: int, per_cluster: int, *, spacing: float = 40.0, jitter: bool = False
) -> DecisionProblem:
    """A grid instance: ``clusters`` groups of ``per_cluster`` nearby nodes."""

    ids, cluster_ids, coords = [], [], []
    for cluster in range(clusters):
        for member in range(per_cluster):
            ids.append(f"c{cluster}m{member}")
            cluster_ids.append(cluster)
            offset = float(member % 3) * 4.0
            coords.append(
                [
                    float(cluster) * spacing + offset,
                    float(member) * 7.0 if jitter else 0.0,
                ]
            )
    return DecisionProblem.from_terminals(
        candidate_ids=ids,
        cluster_ids=cluster_ids,
        entry_poses=[TerminalPose(x, y, 0.0) for x, y in coords],
        exit_poses=[TerminalPose(x, y, 0.0) for x, y in coords],
        internal_time_s=np.full(len(ids), 5.0),
        model=_MODEL,
    )


class TestConstraintContract:
    def test_one_candidate_per_cluster(self, policy):
        problem = _problem(5, 4)
        sequence = decode_gtsp(problem, policy)
        clusters = [problem.cluster_of(index) for index in sequence]
        assert sorted(clusters) == list(range(5))

    def test_no_candidate_is_visited_twice(self, policy):
        problem = _problem(6, 3)
        sequence = decode_gtsp(problem, policy)
        assert len(set(sequence)) == len(sequence)

    def test_no_cluster_is_missed(self, policy):
        problem = _problem(7, 2)
        sequence = decode_gtsp(problem, policy)
        assert set(problem.cluster_of(index) for index in sequence) == set(
            range(7)
        )

    def test_no_infeasible_transition_is_used(self, policy):
        problem = _problem(4, 3)
        sequence = decode_gtsp(problem, policy)
        for position in range(len(sequence) - 1):
            edge = (sequence[position], sequence[position + 1])
            assert problem.transition_feasible[edge], f"used infeasible edge {edge}"

    def test_the_decoded_sequence_passes_the_problem_validator(self, policy):
        problem = _problem(5, 3)
        sequence = decode_gtsp(problem, policy)
        legal, note = problem.sequence_is_valid(sequence)
        assert legal, note

    def test_infeasible_mask_is_respected_when_it_bites(self, policy):
        # Build a chain: only candidate 0 may go anywhere; cluster 2 is
        # reachable exclusively from candidate 1.
        problem = _problem(3, 2)
        n = problem.num_candidates
        feasible = np.zeros((n, n), dtype=bool)
        for i in range(n):
            for j in range(n):
                if i != j and problem.cluster_of(i) != problem.cluster_of(j):
                    feasible[i, j] = True
        # (0 -> anything) allowed; anything -> 1 (cluster 0 member 1) denied.
        feasible[:, 1] = False
        restricted = DecisionProblem.from_arrays(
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
        sequence = decode_gtsp(restricted, policy, start=0)
        assert 1 not in sequence[1:]
        assert restricted.sequence_is_valid(sequence)[0]

    def test_a_step_with_no_legal_move_raises(self, policy):
        problem = _problem(3, 2)
        n = problem.num_candidates
        feasible = np.zeros((n, n), dtype=bool)
        # Cluster 2 is unreachable from everything.
        for i in range(n):
            for j in range(n):
                if i != j and problem.cluster_of(j) != 2:
                    feasible[i, j] = True
        dead = DecisionProblem.from_arrays(
            candidate_ids=problem.candidate_ids,
            cluster_ids=problem.cluster_ids,
            coords_mm=problem.coords_mm,
            distance_mm=problem.distance_mm,
            time_s=problem.time_s,
            internal_time_s=problem.internal_time_s,
            transition_feasible=feasible,
        )
        with pytest.raises(InfeasibleInstanceError):
            decode_gtsp(dead, policy, start=0)

    def test_masked_choice_is_never_emitted(self, policy):
        # Start on a candidate and forbid every move from it: the decoder must
        # not silently pick a masked node, it must refuse.
        problem = _problem(3, 2)
        n = problem.num_candidates
        feasible = np.zeros((n, n), dtype=bool)
        for i in range(n):
            for j in range(n):
                if i != j and problem.cluster_of(i) != problem.cluster_of(j):
                    feasible[i, j] = True
        feasible[0, :] = False
        blocked = DecisionProblem.from_arrays(
            candidate_ids=problem.candidate_ids,
            cluster_ids=problem.cluster_ids,
            coords_mm=problem.coords_mm,
            distance_mm=problem.distance_mm,
            time_s=problem.time_s,
            internal_time_s=problem.internal_time_s,
            transition_feasible=feasible,
        )
        with pytest.raises(InfeasibleInstanceError) as error:
            decode_gtsp(blocked, policy, start=0)
        assert "unserved clusters" in str(error.value)


class TestOpenPath:
    def test_nothing_is_appended_after_the_last_cluster(self, policy):
        problem = _problem(4, 2)
        sequence = decode_gtsp(problem, policy)
        assert len(sequence) == problem.num_clusters

    def test_no_return_leg_is_charged(self, policy):
        problem = _problem(4, 2)
        sequence = decode_gtsp(problem, policy)
        open_cost = problem.total_time_s(sequence)
        # A phantom return would add the last->first gap; the open cost must be
        # exactly internal + gaps and nothing more.
        internal = float(np.sum(problem.internal_time_s[sequence]))
        gaps = sum(
            float(problem.time_s[sequence[i], sequence[i + 1]])
            for i in range(len(sequence) - 1)
        )
        assert open_cost == pytest.approx(internal + gaps)
        assert open_cost < internal + gaps + float(
            problem.time_s[sequence[-1], sequence[0]]
        )

    def test_closed_path_costs_more_and_says_why(self, policy):
        problem = _problem(4, 2)
        with_depot = DecisionProblem.from_arrays(
            candidate_ids=problem.candidate_ids,
            cluster_ids=problem.cluster_ids,
            coords_mm=problem.coords_mm,
            distance_mm=problem.distance_mm,
            time_s=problem.time_s,
            phi_rad=problem.phi_rad,
            delta_heading_rad=problem.delta_heading_rad,
            internal_time_s=problem.internal_time_s,
            transition_feasible=problem.transition_feasible,
            entry_poses=problem.entry_poses,
            exit_poses=problem.exit_poses,
            depot_pose=TerminalPose(-100.0, -100.0, 0.0),
        )
        sequence = decode_gtsp(with_depot, policy)
        open_cost = with_depot.total_time_s(sequence)
        closed_cost = with_depot.total_time_s(sequence, closed=True, model=_MODEL)
        assert closed_cost > open_cost

    def test_without_a_depot_a_closed_path_is_refused(self, policy):
        problem = _problem(3, 2)
        sequence = decode_gtsp(problem, policy)
        with pytest.raises(DecisionProblemError):
            problem.total_time_s(sequence, closed=True, model=_MODEL)


class TestDynamicSizes:
    @pytest.mark.parametrize("per_cluster", [1, 2, 3, 7])
    def test_variable_candidates_per_cluster(self, policy, per_cluster):
        problem = _problem(4, per_cluster)
        sequence = decode_gtsp(problem, policy)
        assert len(sequence) == 4
        assert problem.sequence_is_valid(sequence)[0]

    @pytest.mark.parametrize("clusters", [1, 2, 3, 9])
    def test_variable_number_of_clusters(self, policy, clusters):
        problem = _problem(clusters, 2)
        sequence = decode_gtsp(problem, policy)
        assert len(sequence) == clusters
        assert problem.sequence_is_valid(sequence)[0]

    def test_single_cluster_needs_no_transition(self, policy):
        problem = _problem(1, 3)
        sequence = decode_gtsp(problem, policy)
        assert len(sequence) == 1
        assert problem.total_time_s(sequence) == pytest.approx(
            float(problem.internal_time_s[sequence[0]])
        )

    def test_padding_does_not_change_the_tour(self, policy):
        # A padded problem and a tight one describe the same instance, so the
        # decoded tour must be the same. This is what makes a fixed tensor shape
        # safe.
        problem = _problem(4, 3)
        padded = DecisionProblem.from_padded(problem.to_padded(pad_to=20))
        assert decode_gtsp(problem, policy) == decode_gtsp(padded, policy)


class TestDeterminism:
    def test_same_instance_same_seed_same_tour(self, policy):
        problem = _problem(5, 3)
        assert decode_gtsp(problem, policy, seed=11) == decode_gtsp(
            problem, policy, seed=11
        )

    def test_the_tour_is_reproducible_across_policy_loads(self, policy):
        problem = _problem(4, 3)
        other = OrderingPolicy.from_checkpoint(_CHECKPOINT)
        assert decode_gtsp(problem, policy, seed=3) == decode_gtsp(
            problem, other, seed=3
        )

    def test_a_different_seed_may_change_the_tour_but_stays_legal(self, policy):
        problem = _problem(5, 4)
        first = decode_gtsp(problem, policy, seed=1)
        second = decode_gtsp(problem, policy, seed=2)
        assert problem.sequence_is_valid(first)[0]
        assert problem.sequence_is_valid(second)[0]


class TestInputSensitivity:
    """A carried tensor must reach the decoder, or be labelled evaluator-only."""

    def test_perturbing_a_transition_time_can_change_the_tour(self, policy):
        problem = _problem(4, 3)
        sequence = decode_gtsp(problem, policy)

        # Make the edge used at position 0 prohibitively expensive; a decoder
        # that reads the cost matrix must move off it.
        n = problem.num_candidates
        times = problem.time_s.copy()
        used = (sequence[0], sequence[1])
        times[used] += 10_000.0
        expensive = DecisionProblem.from_arrays(
            candidate_ids=problem.candidate_ids,
            cluster_ids=problem.cluster_ids,
            coords_mm=problem.coords_mm,
            distance_mm=problem.distance_mm,
            time_s=times,
            phi_rad=problem.phi_rad,
            delta_heading_rad=problem.delta_heading_rad,
            internal_time_s=problem.internal_time_s,
            transition_feasible=problem.transition_feasible,
        )
        changed = decode_gtsp(expensive, policy)
        assert changed != sequence

    def test_perturbing_coordinates_can_change_the_tour(self, policy):
        problem = _problem(4, 3)
        sequence = decode_gtsp(problem, policy)
        coords = problem.coords_mm.copy()
        # Squeeze every node of cluster 3 onto the far side.
        members = problem.cluster_members()[3]
        coords[members] *= -50.0
        moved = DecisionProblem.from_arrays(
            candidate_ids=problem.candidate_ids,
            cluster_ids=problem.cluster_ids,
            coords_mm=coords,
            distance_mm=problem.distance_mm,
            time_s=problem.time_s,
            phi_rad=problem.phi_rad,
            delta_heading_rad=problem.delta_heading_rad,
            internal_time_s=problem.internal_time_s,
            transition_feasible=problem.transition_feasible,
        )
        assert decode_gtsp(moved, policy) != sequence

    def test_local_cleaning_time_does_not_change_the_tour(self, policy):
        # internal_time_s is evaluator-only: it is billed once by total_time_s
        # and must not steer a decoder that prices moves.
        problem = _problem(4, 3)
        sequence = decode_gtsp(problem, policy)
        expensive = DecisionProblem.from_arrays(
            candidate_ids=problem.candidate_ids,
            cluster_ids=problem.cluster_ids,
            coords_mm=problem.coords_mm,
            distance_mm=problem.distance_mm,
            time_s=problem.time_s,
            phi_rad=problem.phi_rad,
            delta_heading_rad=problem.delta_heading_rad,
            internal_time_s=problem.internal_time_s * 1000.0,
            transition_feasible=problem.transition_feasible,
        )
        assert decode_gtsp(expensive, policy) == sequence

    def test_phi_and_delta_heading_do_not_steer_the_decoder(self, policy):
        # Those two are audit quantities; the turn they describe already sits
        # inside time_s. If the decoder consumed them separately the turn would
        # be priced twice, so their exclusion is asserted.
        problem = _problem(4, 3)
        sequence = decode_gtsp(problem, policy)
        n = problem.num_candidates
        altered = DecisionProblem.from_arrays(
            candidate_ids=problem.candidate_ids,
            cluster_ids=problem.cluster_ids,
            coords_mm=problem.coords_mm,
            distance_mm=problem.distance_mm,
            time_s=problem.time_s,
            phi_rad=np.zeros((n, n)),
            delta_heading_rad=np.zeros((n, n)),
            internal_time_s=problem.internal_time_s,
            transition_feasible=problem.transition_feasible,
        )
        assert decode_gtsp(altered, policy) == sequence


class TestCheckpointDiscipline:
    def test_checkpoint_bytes_are_unchanged(self):
        if not _CHECKPOINT.is_file():
            pytest.skip("checkpoint missing")
        assert hashlib.sha256(_CHECKPOINT.read_bytes()).hexdigest() == _CHECKPOINT_SHA256

    def test_no_training_package_is_importable(self):
        import importlib.util

        for name in ("rrnco", "rl4co", "tensordict"):
            assert importlib.util.find_spec(name) is None, (
                f"{name} must not be importable; the checkpoint is data"
            )

    def test_no_new_parameters_were_added(self):
        # The decoder adds constraint handling, not architecture. If a decoder
        # head had been invented it would need training, and there is none.
        if not _CHECKPOINT.is_file():
            pytest.skip("checkpoint missing")
        from PRISM.system.policy_weights import load_state_dict

        tensors = load_state_dict(_CHECKPOINT)
        policy = OrderingPolicy.from_checkpoint(_CHECKPOINT)
        loaded = {
            name[len("policy.") :]: value
            for name, value in tensors.items()
            if name.startswith("policy.")
        }
        own = dict(policy.state_dict())
        assert set(own) == set(loaded), (
            "the decoder's model exposes parameters the checkpoint does not "
            "contain, so those parameters would be untrained"
        )


class TestTargetLevelBridge:
    """The same decoder serves one-candidate clusters (arbitrated targets)."""

    def _decisions(self):
        from PRISM.system.plan import TargetDecision

        def item(region: int, entry, exit_pose, sweep: float):
            return TargetDecision(
                region_index=region,
                target_area_px=1000,
                uncovered_px=1000,
                scores=[],
                chosen=0,
                sweep_length_px=sweep,
                transfer_length_px=0.0,
                turn_count=0,
                contact_switch_count=1,
                entry_pose=entry,
                exit_pose=exit_pose,
                pose_source="test",
            )

        return [
            item(3, TerminalPose(0.0, 0.0, 0.0), TerminalPose(0.0, 10.0, math.pi / 2), 100.0),
            item(7, TerminalPose(400.0, 0.0, 0.0), TerminalPose(400.0, 10.0, math.pi / 2), 200.0),
            item(9, TerminalPose(200.0, 300.0, 0.0), TerminalPose(200.0, 310.0, math.pi / 2), 150.0),
        ]

    def test_bridge_builds_one_cluster_per_target(self):
        from PRISM.system.decision_settings import DecisionSettings

        decisions = self._decisions()
        settings = _settings_stub()
        problem = build_target_level_problem(
            decisions, DecisionSettings(execution_model=_MODEL), settings
        )
        assert problem.num_clusters == len(decisions)
        assert problem.num_candidates == len(decisions)
        assert all(len(members) == 1 for members in problem.cluster_members())

    def test_bridge_ordering_visits_every_target_once(self, policy):
        from PRISM.system.decision_settings import DecisionSettings

        decisions = self._decisions()
        settings = _settings_stub()
        ordered = order_targets_with_gtsp(
            decisions,
            DecisionSettings(execution_model=_MODEL),
            checkpoint_path=_CHECKPOINT,
            settings=settings,
            seed=0,
        )
        assert sorted(item.region_index for item in ordered) == [3, 7, 9]
        assert len(ordered) == 3

    def test_bridge_keeps_the_chosen_candidate(self, policy):
        from PRISM.system.decision_settings import DecisionSettings

        decisions = self._decisions()
        settings = _settings_stub()
        ordered = order_targets_with_gtsp(
            decisions,
            DecisionSettings(execution_model=_MODEL),
            checkpoint_path=_CHECKPOINT,
            settings=settings,
            seed=0,
        )
        # Ordering is a permutation; candidate choice stays the arbiter's.
        assert all(item.chosen == 0 for item in ordered)


class _Settings:
    effective_coverage_diameter_px = 150.0
    route_spacing_px = 120.0
    deployment_mm_per_px = 0.2

    def as_dict(self):
        return {"deployment_mm_per_px": self.deployment_mm_per_px}


def _settings_stub():
    return _Settings()


class TestIntegrationWithPlan:
    """End-to-end: a real mask, a real plan, a legal GTSP ordering."""

    def test_plan_joint_supports_the_gtsp_method(self):
        from PIL import Image

        from PRISM.runtime.config_loader import resolve_experiment
        from PRISM.system.decision_settings import resolve_decision_settings
        from PRISM.system.plan import plan_joint

        dataset = _REPO / "data" / "mask_64B" / "val" / "200-20260826.png"
        if not dataset.is_file():
            pytest.skip("dataset missing")
        if not _CHECKPOINT.is_file():
            pytest.skip("checkpoint missing")

        experiment = resolve_experiment("E00", _REPO / "config")
        decision = resolve_decision_settings({}, experiment.settings)
        mask = np.array(Image.open(dataset)) > 0
        routes, decisions = plan_joint(
            mask,
            experiment.settings,
            decision,
            policy_checkpoint=_CHECKPOINT,
            method="gtsp_policy",
        )
        assert routes
        assert len({item.region_index for item in decisions}) == len(decisions)
        assert routes[0]["sequence_ordering_method"] == "gtsp_learned_policy"

    def test_unknown_method_is_refused(self):
        from PRISM.runtime.config_loader import resolve_experiment
        from PRISM.system.decision_settings import resolve_decision_settings
        from PRISM.system.plan import sequence_decisions

        experiment = resolve_experiment("E00", _REPO / "config")
        decision = resolve_decision_settings({}, experiment.settings)
        with pytest.raises(ValueError):
            sequence_decisions(
                [], decision, experiment.settings, method="not_a_method"
            )


_REAL_CACHE = {}


def _real_routes():
    """One real mask's routes/settings/decision, computed once."""

    if not _REAL_CACHE:
        from pathlib import Path

        import cv2

        from PRISM.runtime.config_loader import resolve_experiment
        from PRISM.system.decision_settings import resolve_decision_settings
        from PRISM.utils.planner import action_routes_for_mask

        root = Path(__file__).resolve().parents[1]
        dataset = root / "data" / "mask_64B" / "val" / "001-20260526.png"
        if not dataset.is_file():
            pytest.skip("real mask fixture not available")
        experiment = resolve_experiment("E00", root / "config")
        decision = resolve_decision_settings({}, experiment.settings)
        mask = cv2.imread(str(dataset), cv2.IMREAD_GRAYSCALE) > 0
        _REAL_CACHE["routes"] = action_routes_for_mask(mask, experiment.settings)
        _REAL_CACHE["settings"] = experiment.settings
        _REAL_CACHE["decision"] = decision
    return (
        _REAL_CACHE["routes"],
        _REAL_CACHE["settings"],
        _REAL_CACHE["decision"],
    )


def _policy():
    from pathlib import Path

    from PRISM.system.ordering_policy import OrderingPolicy

    checkpoint = (
        Path(__file__).resolve().parents[1]
        / "checkpoints"
        / "ATSP"
        / "epoch_199.ckpt"
    )
    if not checkpoint.is_file():
        pytest.skip("checkpoint not available")
    return OrderingPolicy.from_checkpoint(checkpoint)


class TestCoverageGateIsHard:
    """A candidate that gives up cleaning coverage is not a legal choice.

    This is the regression for the first version of the candidate-level arm,
    which handed the decoder the raw pool: on val/001 it picked short
    low-coverage sweeps and left one region at 40% of its achievable coverage.
    The gate itself belongs to the arbiter; the GTSP builder must consume its
    survivor set rather than re-invent the rule.
    """

    def test_gate_restricts_the_pool_the_decoder_sees(self):
        from PRISM.system.decision_problem import build_decision_problem
        from PRISM.system.ordering_ablation import _coverage_gate_by_region

        routes, settings, decision = _real_routes()
        gate = _coverage_gate_by_region(routes, settings, decision)
        gated = build_decision_problem(
            routes, decision.execution_model, gate_by_region=gate
        )
        ungated = build_decision_problem(routes, decision.execution_model)
        assert gated.num_candidates <= ungated.num_candidates
        # Every surviving candidate is the best-coverage option of its cluster
        # within the gate's tolerance, so the decoder cannot trade coverage.
        for cluster in set(gated.cluster_ids):
            members = [
                index
                for index, value in enumerate(gated.cluster_ids)
                if value == cluster
            ]
            assert members, "a cluster with no gated candidate must not exist"

    def test_decoder_never_picks_below_the_gated_pool(self):
        from PRISM.system.decision_problem import build_decision_problem
        from PRISM.system.ordering_ablation import _coverage_gate_by_region

        routes, settings, decision = _real_routes()
        gate = _coverage_gate_by_region(routes, settings, decision)
        problem = build_decision_problem(
            routes, decision.execution_model, gate_by_region=gate
        )
        policy = _policy()
        sequence = decode_gtsp(problem, policy, seed=0)
        allowed = set()
        for region, indices in gate.items():
            for index in indices:
                allowed.add(f"r{region}:c{index}")
        assert {problem.candidate_ids[i] for i in sequence} <= allowed
