"""Closed-loop system tests: decontamination semantics, loop protocol,
method ablations. All fixtures are small synthetic masks; the loop is
exercised end to end through ``run_loop`` with the primary decon model
unless stated otherwise.
"""

from __future__ import annotations

import numpy as np
import pytest

from PRISM.runtime.config_loader import resolve_experiment
from PRISM.system.decon import (
    PRIMARY_DECON_MODEL,
    SENSITIVITY_DECON_MODEL,
    DecontaminationModel,
    dirty_pixels,
    execute_route,
)
from PRISM.system.feedback import (
    LoopMethod,
    loop_method_registry,
    run_loop,
)
from PRISM.system.feedback import _history_settings
from PRISM.system.ledger import LoopState
from PRISM.system.shape_rules import morphology_bucket
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _settings(experiment: str = "E00"):
    return resolve_experiment(experiment, _REPO_ROOT / "config").settings


def _disk_mask(shape, center, radius):
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    return ((yy - center[0]) ** 2 + (xx - center[1]) ** 2) <= radius**2


def _rect_mask(shape, y1, y2, x1, x2):
    mask = np.zeros(shape, dtype=bool)
    mask[y1:y2, x1:x2] = True
    return mask


class TestDecontaminationSemantics:
    def test_core_only_contact_leaves_annulus_residue(self):
        # A single vertical sweep through a wide dirt band must clean the
        # core corridor but leave the band's edges (outside the effective
        # core radius) dirty -- the plan's "residue after contact".
        dirt = np.zeros((600, 600), dtype=np.float32)
        dirt[250:350, 50:550] = 1.0
        contact = np.zeros_like(dirt, dtype=np.uint8)
        route = {
            "planned_sweep_segments": [
                {"action_points_xy": [[300.0, 60.0], [300.0, 540.0]]}
            ]
        }
        stats = execute_route(
            route, dirt, contact, PRIMARY_DECON_MODEL, 75.0
        )
        assert stats["contacted_px"] > 0
        assert stats["cleaned_px"] > 0
        residual = dirty_pixels(dirt).sum()
        assert residual > 0  # the annulus survives the pass
        # The cleaned corridor is the core width (2 * 0.8 * 75 = 120 px).
        cleaned = np.logical_and(
            np.logical_not(dirty_pixels(dirt)), dirt >= 0
        )
        column_counts = cleaned[:, 240:360].sum(axis=0)
        assert column_counts.max() >= 118  # ~120 px core corridor height

    def test_second_round_through_residue_converges(self):
        dirt = np.zeros((600, 600), dtype=np.float32)
        dirt[250:350, 50:550] = 1.0
        contact = np.zeros_like(dirt, dtype=np.uint8)
        route = {
            "planned_sweep_segments": [
                {"action_points_xy": [[300.0, 60.0], [300.0, 540.0]]}
            ]
        }
        for _ in range(6):
            execute_route(route, dirt, contact, PRIMARY_DECON_MODEL, 75.0)
        # Re-sweeping the same line cannot clean the band edges: the
        # corridor is already clean, the annulus is outside the core.
        assert dirty_pixels(dirt).sum() > 0

    def test_partial_removal_decays_geometrically(self):
        dirt = np.zeros((400, 400), dtype=np.float32)
        dirt[150:250, 100:300] = 1.0
        contact = np.zeros_like(dirt, dtype=np.uint8)
        route = {
            "planned_sweep_segments": [
                {"action_points_xy": [[200.0, 60.0], [200.0, 340.0]]}
            ]
        }
        amounts = []
        for _ in range(4):
            execute_route(
                route, dirt, contact, SENSITIVITY_DECON_MODEL, 75.0
            )
            amounts.append(float(dirt[200, 200]))
        assert amounts[0] < 1.0
        assert all(b < a for a, b in zip(amounts, amounts[1:]))
        assert amounts[-1] > 0.0  # never fully clean: the 7.4 signal

    def test_required_passes_blocks_single_pass(self):
        dirt = np.zeros((400, 400), dtype=np.float32)
        dirt[150:250, 100:300] = 1.0
        contact = np.zeros_like(dirt, dtype=np.uint8)
        route = {
            "planned_sweep_segments": [
                {"action_points_xy": [[200.0, 60.0], [200.0, 340.0]]}
            ]
        }
        model = DecontaminationModel(required_passes=2)
        execute_route(route, dirt, contact, model, 75.0)
        assert float(dirt[200, 200]) == pytest.approx(1.0)
        execute_route(route, dirt, contact, model, 75.0)
        assert float(dirt[200, 200]) == pytest.approx(0.0)


class TestLoopProtocol:
    def test_stop_threshold_acceptance_and_error_completion(self):
        # A compact blob the loop can fully clean: accepted, no error.
        mask = _disk_mask((900, 900), (450, 450), 200)
        result = run_loop(
            mask,
            _settings(),
            loop_method_registry()["I2"],
            PRIMARY_DECON_MODEL,
            budget_s=1e9,
            stop_px=15000.0,
            accept_px=15000.0,
        )
        assert result["accepted"] is True
        assert result["error_completion"] is False
        assert result["final_true_residual_px"] <= 15000.0
        assert result["rounds"] >= 2  # core pass then residue passes

    def test_budget_stops_further_rounds(self):
        mask = _disk_mask((900, 900), (450, 450), 200)
        method = loop_method_registry()["I2"]
        result = run_loop(
            mask,
            _settings(),
            method,
            PRIMARY_DECON_MODEL,
            budget_s=1.0,  # first round already exceeds it
            stop_px=15000.0,
            accept_px=15000.0,
        )
        assert result["stop_reason"] == "budget"
        assert result["rounds"] == 1

    def test_max_rounds_cap(self):
        # The cap must actually BOUND the loop: with max_rounds=1 the task
        # cannot reach its natural stop threshold (the core pass leaves
        # residue), so the only way the loop can end is the cap itself.
        # Asserting ``rounds <= 2`` on a task that stops at two rounds anyway
        # passed even with the cap deleted, which is why this is a
        # counterfactual rather than a bound.
        mask = _disk_mask((900, 900), (450, 450), 200)
        uncapped = run_loop(
            mask,
            _settings(),
            LoopMethod("uncapped", max_rounds=6),
            PRIMARY_DECON_MODEL,
            budget_s=1e9,
            stop_px=15000.0,
            accept_px=15000.0,
        )
        assert uncapped["rounds"] >= 2  # the task needs more than one round
        capped = run_loop(
            mask,
            _settings(),
            LoopMethod("capped", max_rounds=1),
            PRIMARY_DECON_MODEL,
            budget_s=1e9,
            stop_px=15000.0,
            accept_px=15000.0,
        )
        assert capped["rounds"] == 1
        assert capped["stop_reason"] == "max_rounds"
        assert capped["final_true_residual_px"] > 0.0
        assert capped["accepted"] is False

    def test_one_shot_method_runs_exactly_one_round(self):
        mask = _disk_mask((900, 900), (450, 450), 200)
        method = loop_method_registry()["A4"]
        result = run_loop(
            mask,
            _settings(),
            method,
            PRIMARY_DECON_MODEL,
            budget_s=1e9,
            stop_px=15000.0,
            accept_px=15000.0,
        )
        assert result["rounds"] == 1
        assert result["stop_reason"] == "one_shot"

    def test_empty_mask_is_accepted_without_rounds(self):
        mask = np.zeros((200, 200), dtype=bool)
        result = run_loop(
            mask,
            _settings(),
            loop_method_registry()["I2"],
            PRIMARY_DECON_MODEL,
            budget_s=100.0,
            stop_px=15000.0,
            accept_px=15000.0,
        )
        assert result["rounds"] == 0
        assert result["accepted"] is True
        assert result["stop_reason"] == "residual_empty"

    def test_loop_state_rejects_non_2d_mask(self):
        with pytest.raises(ValueError):
            LoopState(np.zeros((4, 4, 4), dtype=bool))


class TestLoopAblations:
    def test_registry_matches_plan_arms(self):
        registry = loop_method_registry()
        assert set(registry) == {
            "I1",
            "I2",
            "I3",
            "I4",
            "X2",
            "FULL",
            "A1",
            "A2",
            "A3",
            "A4",
            "A5",
        }
        assert registry["FULL"].use_history and registry["FULL"].local_correction
        assert registry["A2"].local_correction and not registry["A2"].use_history
        assert registry["A3"].use_history and not registry["A3"].local_correction
        # Arms differ in decision preferences only.
        assert registry["A1"].cost_model == "normalized_length"
        assert registry["FULL"].cost_model == "execution_time"
        assert registry["FULL"].ordering == "learned_policy"
        assert registry["A5"].ordering == "insertion_2opt"
        assert registry["I3"].pool == "skeleton_only"
        assert registry["X2"].planner == "bcd"

    def test_local_and_global_planning_both_converge(self):
        mask = np.zeros((1200, 1200), dtype=bool)
        mask[400:600, 300:500] = True  # one compact target
        mask[700:900, 700:1100] = True  # a second, separate target
        settings = _settings()
        results = {}
        for name in ("I2", "A3"):  # global vs local re-planning
            result = run_loop(
                mask,
                settings,
                loop_method_registry()[name],
                PRIMARY_DECON_MODEL,
                budget_s=1e9,
                stop_px=15000.0,
                accept_px=15000.0,
            )
            results[name] = result
            assert result["accepted"] is True
        # Both reach acceptance; the arms are distinct mechanisms, so the
        # round counts need not match, but neither may be worse than one
        # round on two targets.
        assert results["I2"]["rounds"] >= 1
        assert results["A3"]["rounds"] >= 1

    def test_skeleton_only_pool_runs(self):
        mask = _rect_mask((900, 900), 350, 550, 200, 700)
        result = run_loop(
            mask,
            _settings(),
            loop_method_registry()["I3"],
            PRIMARY_DECON_MODEL,
            budget_s=1e9,
            stop_px=15000.0,
            accept_px=15000.0,
        )
        assert result["rounds"] >= 1
        assert result["cumulative_time_s"] > 0.0

    def test_bcd_feedback_loop_runs(self):
        mask = _disk_mask((900, 900), (450, 450), 250)
        result = run_loop(
            mask,
            _settings(),
            loop_method_registry()["X2"],
            PRIMARY_DECON_MODEL,
            budget_s=1e9,
            stop_px=15000.0,
            accept_px=15000.0,
        )
        assert result["rounds"] >= 1
        assert result["final_true_residual_px"] <= float(mask.sum())

    def test_determinism(self):
        mask = _disk_mask((900, 900), (450, 450), 200)
        settings = _settings()
        method = loop_method_registry()["I2"]
        first = run_loop(
            mask,
            settings,
            method,
            PRIMARY_DECON_MODEL,
            budget_s=1e9,
            stop_px=15000.0,
            accept_px=15000.0,
        )
        second = run_loop(
            mask,
            settings,
            method,
            PRIMARY_DECON_MODEL,
            budget_s=1e9,
            stop_px=15000.0,
            accept_px=15000.0,
        )
        assert first["rounds"] == second["rounds"]
        assert first["final_true_residual_px"] == second["final_true_residual_px"]
        assert first["cumulative_time_s"] == pytest.approx(
            second["cumulative_time_s"]
        )


class TestLedgerAndRules:
    def test_target_ids_survive_residual_split(self):
        state = LoopState(_disk_mask((600, 600), (300, 300), 200))
        full = np.zeros((600, 600), dtype=bool)
        full[100:500, 100:500] = True
        left = full.copy()
        left[:, 300:] = False
        right = full.copy()
        right[:, :300] = False
        ids = state.register_round_targets(
            0, [full], [{"route": {}, "region_dirty_before_px": float(full.sum())}]
        )
        split_ids = state.register_round_targets(
            1,
            [left, right],
            [
                {"route": {}, "region_dirty_before_px": float(left.sum())},
                {"route": {}, "region_dirty_before_px": float(right.sum())},
            ],
        )
        assert split_ids == [ids[0], ids[0]]  # split keeps the parent's history

    def test_target_ids_survive_residual_merge(self):
        state = LoopState(np.zeros((600, 600), dtype=bool))
        left = np.zeros((600, 600), dtype=bool)
        left[100:300, 100:300] = True
        right = np.zeros((600, 600), dtype=bool)
        right[300:500, 300:500] = True
        merged = np.zeros((600, 600), dtype=bool)
        merged[100:500, 100:500] = True
        ids = state.register_round_targets(
            0,
            [left, right],
            [
                {"route": {}, "region_dirty_before_px": float(left.sum())},
                {"route": {}, "region_dirty_before_px": float(right.sum())},
            ],
        )
        merged_ids = state.register_round_targets(
            1, [merged], [{"route": {}, "region_dirty_before_px": float(merged.sum())}]
        )
        # The merged region inherits the parent it overlaps most (the left
        # target is the larger one here), so its history is not lost.
        assert merged_ids == [ids[0]]
        assert len(state.targets) == 2

    def test_morphology_buckets(self):
        blob = _disk_mask((400, 400), (200, 200), 100)
        assert morphology_bucket(blob) == "compact"
        thin = _rect_mask((400, 400), 190, 210, 20, 380)
        assert morphology_bucket(thin) == "thin"
        fragmented = np.zeros((400, 400), dtype=bool)
        for cx in (60, 140, 220, 300, 340):
            fragmented[cx - 6 : cx + 6, 180:220] = True
        assert morphology_bucket(fragmented) == "fragmented"


class TestPerturbationInterruption:
    """Plan 7.2 partial-action-failure scenario (time-defined cut)."""

    def test_cut_route_geometry(self):
        from PRISM.system.feedback import _cut_route_by_length_fraction

        route = {
            "planned_sweep_segments": [
                {"action_points_xy": [[0.0, 0.0], [100.0, 0.0]]},
                {"action_points_xy": [[100.0, 50.0], [0.0, 50.0]]},
            ]
        }
        full = _cut_route_by_length_fraction(route, 1.0)
        assert len(full["planned_sweep_segments"]) == 2
        half = _cut_route_by_length_fraction(route, 0.5)
        # 100 of 200 total length: first segment kept, second dropped.
        assert len(half["planned_sweep_segments"]) == 1
        assert half["planned_sweep_segments"][0]["action_points_xy"] == [
            [0.0, 0.0],
            [100.0, 0.0],
        ]
        quarter = _cut_route_by_length_fraction(route, 0.25)
        # 50 of 200: first segment truncated at 50.
        assert len(quarter["planned_sweep_segments"]) == 1
        pts = quarter["planned_sweep_segments"][0]["action_points_xy"]
        assert pts[0] == [0.0, 0.0]
        assert pts[1] == pytest.approx([50.0, 0.0])
        assert _cut_route_by_length_fraction(route, 0.0) is None

    def test_interruption_cuts_round_and_flags_failure(self):
        mask = _disk_mask((900, 900), (450, 450), 200)
        result = run_loop(
            mask,
            _settings(),
            loop_method_registry()["I2"],
            PRIMARY_DECON_MODEL,
            budget_s=1e9,
            stop_px=15000.0,
            accept_px=15000.0,
            execution_fraction=0.7,
        )
        assert result["execution_failure"] is True
        assert result["interrupted_rounds"] >= 1
        assert any(r["interrupted"] for r in result["per_round"])
        # every round's plan is cut, so the loop needs more rounds than
        # the unperturbed run (which converges in 2 on this fixture).
        assert result["rounds"] >= 2

    def test_one_shot_under_interruption_leaves_unexecuted_dirt(self):
        mask = _disk_mask((900, 900), (450, 450), 200)
        clean = run_loop(
            mask,
            _settings(),
            loop_method_registry()["A4"],
            PRIMARY_DECON_MODEL,
            budget_s=1e9,
            stop_px=15000.0,
            accept_px=15000.0,
        )
        cut = run_loop(
            mask,
            _settings(),
            loop_method_registry()["A4"],
            PRIMARY_DECON_MODEL,
            budget_s=1e9,
            stop_px=15000.0,
            accept_px=15000.0,
            execution_fraction=0.7,
        )
        assert cut["final_true_residual_px"] > clean["final_true_residual_px"]
        assert cut["execution_failure"] is True

    def test_feedback_recovers_from_interruption(self):
        # The scenario's claim: re-planning identifies and recovers the
        # unexecuted parts (plan 7.2 scenario table).
        mask = _disk_mask((900, 900), (450, 450), 200)
        result = run_loop(
            mask,
            _settings(),
            loop_method_registry()["I2"],
            PRIMARY_DECON_MODEL,
            budget_s=1e9,
            stop_px=15000.0,
            accept_px=15000.0,
            execution_fraction=0.7,
        )
        assert result["accepted"] is True

    def test_no_perturbation_unchanged_behaviour(self):
        mask = _disk_mask((900, 900), (450, 450), 200)
        base = run_loop(
            mask,
            _settings(),
            loop_method_registry()["I2"],
            PRIMARY_DECON_MODEL,
            budget_s=1e9,
            stop_px=15000.0,
            accept_px=15000.0,
            execution_fraction=1.0,
        )
        assert base["execution_failure"] is False
        assert base["interrupted_rounds"] == 0

    def test_route_with_no_time_left_is_not_executed(self):
        # Two identical components plan identical routes with identical
        # predicted times, so a 0.5 execution fraction leaves a budget that
        # covers the first route exactly and nothing of the second. The
        # second route must be recorded as not_executed -- and, crucially,
        # must leave NO history evidence, so a family is never disabled
        # because of dirt it was never given the chance to clean.
        mask = np.zeros((1200, 1200), dtype=bool)
        mask |= _disk_mask((1200, 1200), (300, 300), 200)
        mask |= _disk_mask((1200, 1200), (900, 900), 200)
        result = run_loop(
            mask,
            _settings(),
            loop_method_registry()["I2"],
            PRIMARY_DECON_MODEL,
            budget_s=1e9,
            stop_px=15000.0,
            accept_px=15000.0,
            execution_fraction=0.5,
        )
        assert result["execution_failure"] is True
        targets = result["_state"].targets
        entries = [
            entry
            for target in targets.values()
            for entry in target.entries
            if entry.get("round_index") == 0
        ]
        assert len(entries) == 1  # the skipped route left no evidence
        assert entries[0]["execution_status"] == "completed"
        # Only one target acted in round 0 (later rounds may register the
        # second component, which is exactly the recovery the scenario is
        # about).
        acted_in_round_zero = [
            target
            for target in targets.values()
            if any(entry.get("round_index") == 0 for entry in target.entries)
        ]
        assert len(acted_in_round_zero) == 1


class TestHistoryMechanism:
    """The effect-history must actually collect evidence and disable."""

    def test_history_collects_evidence_and_disables_family(self):
        from PRISM.system.feedback import _history_settings

        state = LoopState(_disk_mask((400, 400), (200, 200), 100))
        region = np.zeros((400, 400), dtype=bool)
        region[100:300, 100:300] = True
        route = {"trajectory_primitive_type": "contour_follow"}
        state.register_round_targets(
            0,
            [region],
            [
                {
                    "route": route,
                    "primitive": "contour_follow",
                    "execution_status": "completed",
                    "region_dirty_before_px": 1000.0,
                    "region_dirty_after_px": 600.0,  # 60% survived -> fire
                }
            ],
        )
        adjusted, disabled = _history_settings(state, _settings(), 0)
        assert disabled == ["contour_follow"]
        assert adjusted.candidate_contour_enabled is False
        assert adjusted.candidate_lawnmower_enabled is True  # area untouched
        # The skeleton family is the substrate and is never disableable.
        assert adjusted.candidate_skeleton_enabled is True

    def test_history_below_floor_does_not_disable(self):
        from PRISM.system.feedback import _history_settings

        state = LoopState(_disk_mask((400, 400), (200, 200), 100))
        region = np.zeros((400, 400), dtype=bool)
        region[100:300, 100:300] = True
        state.register_round_targets(
            0,
            [region],
            [
                {
                    "route": {"trajectory_primitive_type": "contour_follow"},
                    "primitive": "contour_follow",
                    "execution_status": "completed",
                    "region_dirty_before_px": 1000.0,
                    "region_dirty_after_px": 100.0,  # 10% survived -> keep
                }
            ],
        )
        adjusted, disabled = _history_settings(state, _settings(), 0)
        assert disabled == []
        assert adjusted.candidate_contour_enabled is True

    def test_history_ignores_interrupted_routes(self):
        from PRISM.system.feedback import _history_settings

        state = LoopState(_disk_mask((400, 400), (200, 200), 100))
        region = np.zeros((400, 400), dtype=bool)
        region[100:300, 100:300] = True
        state.register_round_targets(
            0,
            [region],
            [
                {
                    "route": {"trajectory_primitive_type": "area_sweep"},
                    "primitive": "area_sweep",
                    "execution_status": "interrupted",
                    "region_dirty_before_px": 1000.0,
                    "region_dirty_after_px": 900.0,
                }
            ],
        )
        adjusted, disabled = _history_settings(state, _settings(), 0)
        assert disabled == []
        assert adjusted.candidate_lawnmower_enabled is True

    def test_history_disables_area_family_whole(self):
        from PRISM.system.feedback import _history_settings

        state = LoopState(_disk_mask((400, 400), (200, 200), 100))
        region = np.zeros((400, 400), dtype=bool)
        region[100:300, 100:300] = True
        state.register_round_targets(
            0,
            [region],
            [
                {
                    "route": {"trajectory_primitive_type": "area_sweep"},
                    "primitive": "area_sweep",
                    "execution_status": "completed",
                    "region_dirty_before_px": 1000.0,
                    "region_dirty_after_px": 500.0,
                }
            ],
        )
        adjusted, disabled = _history_settings(state, _settings(), 0)
        assert disabled == ["area_sweep"]
        assert adjusted.candidate_lawnmower_enabled is False
        assert adjusted.candidate_spiral_enabled is False
        assert adjusted.candidate_contour_enabled is True
        assert adjusted.candidate_skeleton_enabled is True

    def test_history_uses_the_median_over_multiple_targets(self):
        # Effectiveness is the MEDIAN dirty share over the family's targets,
        # not the mean: one catastrophic target must not disable a family
        # that worked everywhere else.
        state = LoopState(_disk_mask((600, 600), (300, 300), 200))
        regions = []
        for index in range(3):
            region = np.zeros((600, 600), dtype=bool)
            region[100 + 120 * index : 200 + 120 * index, 100:500] = True
            regions.append(region)
        shares = (0.05, 0.05, 0.95)  # median 0.05 -> keep the family
        state.register_round_targets(
            0,
            regions,
            [
                {
                    "route": {"trajectory_primitive_type": "contour_follow"},
                    "primitive": "contour_follow",
                    "execution_status": "completed",
                    "region_dirty_before_px": 1000.0,
                    "region_dirty_after_px": 1000.0 * share,
                }
                for share in shares
            ],
        )
        adjusted, disabled = _history_settings(state, _settings(), 0)
        assert disabled == []
        assert adjusted.candidate_contour_enabled is True

    def test_history_skips_targets_with_no_prior_dirt(self):
        # A target that was already clean before the round has no evidence
        # to give (before <= 0): it must be skipped, not counted as a 0/0.
        state = LoopState(_disk_mask((400, 400), (200, 200), 100))
        region = np.zeros((400, 400), dtype=bool)
        region[100:300, 100:300] = True
        state.register_round_targets(
            0,
            [region],
            [
                {
                    "route": {"trajectory_primitive_type": "contour_follow"},
                    "primitive": "contour_follow",
                    "execution_status": "completed",
                    "region_dirty_before_px": 0.0,
                    "region_dirty_after_px": 0.0,
                }
            ],
        )
        adjusted, disabled = _history_settings(state, _settings(), 0)
        assert disabled == []
        assert adjusted.candidate_contour_enabled is True
