"""Direct tests of the decision layer's arbitration boundaries.

The candidate suite exercises arbitration only through end-to-end behaviour, so
the tie-break order, the cost epsilon and the coverage-gate shortfall rounding
had no direct guard: a flip in any of them silently changes the chosen
primitive without failing a test.

These tests live against ``PRISM.system`` because arbitration is the decision
layer's job now -- the representation layer deliberately has no opinion about
which candidate wins.
"""

from __future__ import annotations

import numpy as np
import pytest

from PRISM.system.cost import CandidateCostWeights
from PRISM.system.plan import TargetDecision, arbitrate_target, order_cost
from PRISM.system.decision_settings import DecisionSettings
from PRISM.system.policy_weights import checkpoint_metadata, load_state_dict


def _row(candidate_type: str, pattern: str, *, coverage: int, length: float) -> dict:
    return {
        "candidate_type": candidate_type,
        "pattern": pattern,
        "coverage_pixels": int(coverage),
        "footprint_pixels": int(coverage),
        "coverage_ratio": 1.0,
        "new_coverage_pixels": int(coverage),
        "length": float(length),
        "sweep_length": float(length),
        "transfer_length": 0.0,
        "turn_count": 0,
        "contact_switch_count": 1,
        "action_count": 10,
        "reposition_count": 0,
        "carried": False,
    }


def _route(rows, *, area: int = 10_000) -> dict:
    mask = np.zeros((16, 16), dtype=bool)
    mask[2:14, 2:14] = True
    return {
        "region_index": 1,
        "route_target_area_pixels": int(area),
        "trajectory_candidates": rows,
        "path_bbox_xyxy": [2, 2, 14, 14],
        "route_mask": mask,
    }


_SETTINGS = None


def _settings():
    """A minimal settings object exposing only what arbitration reads."""

    global _SETTINGS
    if _SETTINGS is None:
        class _S:
            route_spacing_px = 120.0
            effective_coverage_diameter_px = 150.0
            deployment_mm_per_px = 0.2

        _SETTINGS = _S()
    return _SETTINGS


class TestArbitrationTieBreak:
    def test_exact_tie_prefers_declared_family_order(self):
        # Preference order is branch_sweep, then contour_follow, then
        # area_sweep -- independent of the order inside the pool.
        rows = [
            _row("area_sweep", "lawnmower", coverage=10_000, length=100.0),
            _row("contour_follow", "contour_following", coverage=10_000, length=100.0),
            _row("branch_sweep", "skeleton_traversal", coverage=10_000, length=100.0),
        ]
        picked = arbitrate_target(_route(rows), _settings(), DecisionSettings())
        assert picked is not None
        assert rows[picked.chosen]["candidate_type"] == "branch_sweep"

    def test_cheaper_candidate_wins_when_coverage_ties(self):
        rows = [
            _row("branch_sweep", "skeleton_traversal", coverage=10_000, length=900.0),
            _row("contour_follow", "contour_following", coverage=10_000, length=90.0),
        ]
        picked = arbitrate_target(_route(rows), _settings(), DecisionSettings())
        assert picked is not None
        assert rows[picked.chosen]["candidate_type"] == "contour_follow"


class TestCoverageGate:
    def test_lower_coverage_candidate_is_not_eligible(self):
        # A much cheaper candidate that covers noticeably less must lose: the
        # cost may never trade coverage away.
        rows = [
            _row("branch_sweep", "skeleton_traversal", coverage=10_000, length=900.0),
            _row("area_sweep", "lawnmower", coverage=5_000, length=1.0),
        ]
        picked = arbitrate_target(_route(rows), _settings(), DecisionSettings())
        assert picked is not None
        chosen = rows[picked.chosen]
        assert chosen["candidate_type"] == "branch_sweep"
        assert picked.scores[picked.chosen].feasible

    def test_gate_is_inclusive_within_tolerance(self):
        rows = [
            _row("branch_sweep", "skeleton_traversal", coverage=10_000, length=900.0),
            _row("area_sweep", "lawnmower", coverage=9_999, length=1.0),
        ]
        decision = DecisionSettings(coverage_sacrifice_tolerance=0.001)
        picked = arbitrate_target(_route(rows), _settings(), decision)
        assert picked is not None
        assert rows[picked.chosen]["candidate_type"] == "area_sweep"

    def test_empty_pool_returns_none(self):
        assert arbitrate_target(_route([]), _settings(), DecisionSettings()) is None


class TestOrderCost:
    def _decision(self, region: int, centroid):
        return TargetDecision(
            region_index=region,
            target_area_px=1000,
            uncovered_px=1000,
            scores=[],
            chosen=0,
            sweep_length_px=1000.0,
            transfer_length_px=0.0,
            turn_count=0,
            contact_switch_count=1,
            centroid_xy=centroid,
        )

    def test_transfer_between_targets_is_priced(self):
        from PRISM.system.cost import ExecutionCostModel

        decision = DecisionSettings(
            execution_model=ExecutionCostModel(
                sweep_speed_mm_s=50.0,
                transfer_speed_mm_s=120.0,
                turn_time_s=0.4,
                contact_switch_time_s=0.25,
                mm_per_px=0.2,
            )
        )
        near = [self._decision(0, (0.0, 0.0)), self._decision(1, (10.0, 0.0))]
        far = [self._decision(0, (0.0, 0.0)), self._decision(1, (1000.0, 0.0))]
        settings = _settings()
        assert order_cost(far, decision, settings) > order_cost(
            near, decision, settings
        )


class TestDecisionEdgeCases:
    """Regressions for the failure modes the layered split introduced."""

    def test_empty_pool_keeps_the_declared_carrier(self):
        # A single-family arm (E01/E05/E06, the closed-loop I3 arm) consists
        # almost entirely of targets whose pool is empty. Dropping them would
        # make the arm plan nothing at all.
        from PRISM.system.plan import declared_carrier_decision

        route = {
            "region_index": 3,
            "route_target_area_pixels": 1000,
            "bbox_xyxy": [10, 20, 110, 120],
            "points": [[50, 60]],
            "segments": [{"action_points_xy": [[50, 60]]}],
            "path_motion_breakdown": {
                "sweep_length_px": 10.0,
                "transfer_length_px": 2.0,
                "turn_count": 1,
                "contact_switch_count": 1,
            },
            "trajectory_candidates": [],
        }
        item = declared_carrier_decision(route, _settings(), DecisionSettings())
        assert item is not None
        assert item.declared_only is True
        assert item.chosen == 0
        assert item.region_index == 3

    def test_target_without_geometry_is_not_planned(self):
        from PRISM.system.plan import declared_carrier_decision

        route = {
            "region_index": 1,
            "route_target_area_pixels": 100,
            "points": [],
            "segments": [],
        }
        assert declared_carrier_decision(route, _settings(), DecisionSettings()) is None

    def test_default_decision_settings_does_not_crash(self):
        # ``DecisionSettings()`` leaves ``execution_model`` None; ordering must
        # fall back to the frozen defaults rather than asserting.
        from PRISM.system.plan import TargetDecision, order_cost

        item = TargetDecision(
            region_index=0,
            target_area_px=100,
            uncovered_px=100,
            scores=[],
            chosen=0,
            sweep_length_px=100.0,
            transfer_length_px=0.0,
            turn_count=0,
            contact_switch_count=1,
            centroid_xy=(0.0, 0.0),
        )
        assert order_cost([item], DecisionSettings(), _settings()) > 0.0

    def test_route_mask_is_reprojected_into_the_image_frame(self):
        from PRISM.system.plan import route_mask_in_image

        crop = np.zeros((5, 7), dtype=bool)
        crop[1:3, 2:4] = True
        route = {"route_mask": crop, "bbox_xyxy": [10, 20, 17, 25]}
        full = route_mask_in_image(route, (100, 100))
        assert full is not None
        assert full.shape == (100, 100)
        assert int(full.sum()) == 4
        assert full[21, 12] and not full[0, 0]

    def test_disruptive_checkpoint_classes_cannot_execute(self):
        import io

        from PRISM.system.policy_weights import _CheckpointUnpickler

        class _Archive:
            def read(self, key):
                raise KeyError(key)

        unpickler = _CheckpointUnpickler(io.BytesIO(b""), _Archive())
        for module, name in (
            ("builtins", "eval"),
            ("builtins", "exec"),
            ("builtins", "__import__"),
            ("os", "system"),
            ("subprocess", "call"),
        ):
            resolved = unpickler.find_class(module, name)
            assert resolved is not eval, f"{module}.{name} resolved to a real builtin"
        # Containers a checkpoint legitimately needs still work.
        assert unpickler.find_class("builtins", "dict") is dict


class TestPolicyWeights:
    """The learned ordering policy is consumed as weights, never as code."""

    def test_checkpoint_reads_without_the_training_package(self):
        import importlib.util

        assert importlib.util.find_spec("rrnco") is None, (
            "the training package must not be importable in this environment"
        )
        from pathlib import Path

        checkpoint = (
            Path(__file__).resolve().parents[1]
            / "checkpoints"
            / "ATSP"
            / "epoch_199.ckpt"
        )
        meta = checkpoint_metadata(checkpoint)
        assert meta["tensor_count"] > 0
        assert meta["parameter_count"] > 1_000_000

    def test_policy_weights_load_with_no_missing_or_unexpected_tensors(self):
        from PRISM.system.ordering_policy import OrderingPolicy

        from pathlib import Path

        checkpoint = (
            Path(__file__).resolve().parents[1]
            / "checkpoints"
            / "ATSP"
            / "epoch_199.ckpt"
        )
        policy = OrderingPolicy.from_checkpoint(checkpoint)
        assert policy.config.layers == 6
        assert policy.config.embed_dim == 128
