"""Tests for the execution system layer's common evaluator.

The load-bearing test is the runner cross-check: the evaluator's coverage
must be numerically identical to the recomputation ``runtime.runner``
records into per_image.csv -- same footprint geometry, same accounting
segments, same ratio. The runner's private recomputation cannot be imported
(the system layer may not depend on runtime), so it is restated here and the
two implementations are pinned against each other on the frozen golden
masks. The remaining tests cover the frozen execution cost model, external
baseline routes without a persisted decomposition, the reference/spill
measures, and degenerate inputs.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from PRISM.system.evaluate import evaluate_routes
from PRISM.system.expand import expand_route
from PRISM.utils.planner import action_routes_for_mask
from PRISM.utils.settings import resolve_action_point_settings
from PRISM.system.cost import ExecutionCostModel
from PRISM.utils.workspace import local_tool_coverage

_FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "golden_00c1387"
_MASK_ROOT = _FIXTURE_DIR / "masks"

# The exact config the golden fixtures were captured with (tool 30 mm at
# 0.2 mm/px -> 75 px footprint radius), so the cross-check runs on the same
# planning geometry the contract test pins.
_GOLDEN_SETTINGS_CONFIG = {
    "action_points": {
        "mode": "hardware_aware",
        "hardware_profile": "PROVISIONAL_SIMULATION_30MM_0P20MM_PER_PX",
        "tool_effective_coverage_diameter_mm": 30.0,
        "deployment_mm_per_px": 0.2,
        "route_overlap_ratio": 0.2,
        "min_actionable_dirt_area_mm2": 8.0,
        "route_processing_max_size": 1024,
    }
}


class _DottedConfig(dict):
    def get(self, key, default=None):
        return super().get(key, default)


def _settings(**overrides):
    payload = {
        "action_points.mode": "hardware_aware",
        "action_points.hardware_profile": "synthetic_candidate_calibration",
        "action_points.tool_effective_coverage_diameter_mm": 1.0,
        "action_points.deployment_mm_per_px": 0.1,
        "action_points.route_overlap_ratio": 0.2,
        "action_points.min_actionable_dirt_area_mm2": 0.01,
        "action_points.route_processing_max_size": 1024,
        "action_points.candidates_enabled": True,
    }
    payload.update(overrides)
    return resolve_action_point_settings(_DottedConfig(payload))


def _golden_settings():
    return resolve_action_point_settings(_GOLDEN_SETTINGS_CONFIG)


def _golden_mask_rels():
    index = json.loads((_FIXTURE_DIR / "INDEX.json").read_text(encoding="utf-8"))
    return [pick["mask_rel"] for pick in index["picks"]]


def _load_golden_mask(mask_rel: str) -> np.ndarray:
    return np.array(Image.open(_MASK_ROOT / mask_rel)) > 0


def _compact_disk(radius=40):
    mask = np.zeros((2 * radius + 20, 2 * radius + 20), dtype=np.uint8)
    center = radius + 10
    cv2.circle(mask, (center, center), radius, 1, -1)
    return mask.astype(bool)


def _runner_footprint(shape, segments, radius_px: float) -> np.ndarray:
    """Verbatim twin of ``runtime.runner._sweep_mask``.

    The system layer may not import ``runtime``, so the runner's private
    footprint recomputation is restated here for cross-checking. Any drift
    between the two is a contract break, not a rounding detail.
    """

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


def _runner_style_row(binary, routes, settings) -> dict:
    from PRISM.system.cost import default_execution_model

    model = default_execution_model(settings)
    """Unrounded restatement of the runner's per-image accounting.

    Mirrors ``runtime.runner.run_experiment``'s per-image loop field for
    field; the runner rounds only when it writes the CSV, so this comparison
    runs on the unrounded numbers.
    """

    radius_px = float(settings.effective_coverage_diameter_px) / 2.0
    swept = np.zeros(binary.shape, dtype=bool)
    points = 0
    exec_length = 0.0
    sweep_length = transfer_length = 0.0
    turn_count = switch_count = 0
    predicted_time_s = 0.0
    for route in routes:
        sweep_segments = route.get("planned_sweep_segments", []) or []
        swept |= np.logical_and(
            binary,
            _runner_footprint(binary.shape, sweep_segments, radius_px),
        )
        points += len(route.get("points", []) or [])
        exec_length += float(route.get("planned_path_length_px", 0.0) or 0.0)
        breakdown = route.get("path_motion_breakdown") or {}
        sweep_length += float(breakdown.get("sweep_length_px", 0.0) or 0.0)
        transfer_length += float(breakdown.get("transfer_length_px", 0.0) or 0.0)
        turn_count += int(breakdown.get("turn_count", 0) or 0)
        switch_count += int(breakdown.get("contact_switch_count", 0) or 0)
        predicted_time_s += float(
            model.time_s(
                sweep_length_px=float(breakdown.get("sweep_length_px", 0.0) or 0.0),
                transfer_length_px=float(
                    breakdown.get("transfer_length_px", 0.0) or 0.0
                ),
                turn_count=int(breakdown.get("turn_count", 0) or 0),
                contact_switch_count=int(
                    breakdown.get("contact_switch_count", 0) or 0
                ),
            )
        )
    dirt = int(binary.sum())
    covered = int(swept.sum())
    return {
        "route_count": len(routes),
        "action_points": points,
        "dirt_px": dirt,
        "covered_px": covered,
        "coverage": covered / max(1, dirt),
        "execution_length_px": exec_length,
        "sweep_length_px": sweep_length,
        "transfer_length_px": transfer_length,
        "turn_count": turn_count,
        "contact_switch_count": switch_count,
        "predicted_execution_time_s": predicted_time_s,
    }


def _external_route():
    """A hand-built external-baseline route: geometry only, no decomposition.

    What an adapter for BCD / Krupke / full-surface emits: planned sweep
    segments, a declared execution length and a cleaning primitive -- but no
    ``path_motion_breakdown``, so the evaluator must expand it geometrically
    through the shared expander.
    """

    return {
        "instance_id": "external-bcd-1",
        "trajectory_primitive_type": "boustrophedon",
        "cleaning_primitive": {
            "primitive": "boustrophedon",
            "execution_mode": "continuous",
        },
        "planned_sweep_segments": [
            {"action_points_xy": [[20, 30], [80, 30]]},
            {"action_points_xy": [[20, 50], [80, 50]]},
        ],
        "planned_path_length_px": 140.0,
    }


def _spill_scenario():
    """A mask strictly inside a larger reference, with sweeps past both.

    The sweeps span x 20..180 at y 80 and y 100; the reference is the
    120x120 square [40,160)^2 and the mask the 80x80 square [60,140)^2
    inside it, so the footprint reaches beyond the reference on both sides.
    """

    shape = (200, 200)
    reference = np.zeros(shape, dtype=bool)
    reference[40:160, 40:160] = True
    mask = np.zeros(shape, dtype=bool)
    mask[60:140, 60:140] = True
    route = {
        "instance_id": "spill-1",
        "trajectory_primitive_type": "area_sweep",
        "planned_sweep_segments": [
            {"action_points_xy": [[20, 100], [180, 100]]},
            {"action_points_xy": [[20, 80], [180, 80]]},
        ],
        "planned_path_length_px": 340.0,
    }
    return mask, reference, route


class TestRunnerAlignment:
    @pytest.mark.parametrize("mask_rel", _golden_mask_rels())
    def test_evaluation_matches_runner_recomputation(self, mask_rel):
        settings = _golden_settings()
        binary = _load_golden_mask(mask_rel)
        routes = action_routes_for_mask(binary, settings)
        if binary.any():
            # Every non-empty frozen fixture must plan to at least one
            # route, otherwise the cross-check below would be vacuous.
            assert routes

        produced = evaluate_routes(routes, binary, settings)
        expected = _runner_style_row(binary, routes, settings)

        for key in (
            "route_count",
            "action_points",
            "dirt_px",
            "covered_px",
            "turn_count",
            "contact_switch_count",
        ):
            assert produced[key] == expected[key], key
        for key in (
            "coverage",
            "execution_length_px",
            "sweep_length_px",
            "transfer_length_px",
            "predicted_execution_time_s",
        ):
            assert produced[key] == pytest.approx(expected[key], abs=1e-9), key

    def test_empty_golden_mask_matches_runner_zero_row(self):
        # The frozen set includes one empty mask (test/191-20260825.png, an
        # all-zero 4096x3072 frame): the runner short-circuits it to its
        # zero row, and the evaluator must report the same zeros.
        settings = _golden_settings()
        binary = _load_golden_mask("test/191-20260825.png")
        assert not binary.any()
        routes = action_routes_for_mask(binary, settings)
        assert routes == []
        produced = evaluate_routes(routes, binary, settings)
        expected = _runner_style_row(binary, routes, settings)
        for key, value in expected.items():
            assert produced[key] == value, key
        assert produced["dirt_px"] == 0
        assert produced["coverage"] == 0.0
        assert produced["predicted_execution_time_s"] == 0.0

    def test_coverage_is_the_recomputed_measure_not_the_planners_self_report(self):
        # The physical footprint also sweeps neighbouring dirt, so the
        # recomputed coverage is >= the planner's self-reported per-route
        # coverage. The two are different numbers answering different
        # questions; the evaluator must report the recomputed one.
        settings = _golden_settings()
        mask_rel = next(
            rel for rel in _golden_mask_rels() if _load_golden_mask(rel).any()
        )
        binary = _load_golden_mask(mask_rel)
        routes = action_routes_for_mask(binary, settings)
        produced = evaluate_routes(routes, binary, settings)
        self_reported = sum(
            float(route.get("route_covered_target_area_pixels", 0.0) or 0.0)
            for route in routes
        )
        assert produced["covered_px"] >= self_reported


class TestExecutionCostModel:
    def test_predicted_time_matches_frozen_model_arithmetic(self):
        from PRISM.system.cost import ExecutionCostModel

        settings = _settings()
        mask = _compact_disk(90)
        routes = action_routes_for_mask(mask, settings)
        # The controller constants are decision values; the evaluator takes
        # the model explicitly instead of reading them off representation
        # settings.
        model = ExecutionCostModel(
            sweep_speed_mm_s=10.0,
            transfer_speed_mm_s=20.0,
            turn_time_s=1.0,
            contact_switch_time_s=0.5,
            mm_per_px=0.1,
        )
        produced = evaluate_routes(routes, mask, settings, execution_model=model)

        # Hand-priced from the routes' own persisted components with the
        # model parameters written out: 0.1 mm/px, 10 mm/s sweep,
        # 20 mm/s transfer, 1.0 s per turn, 0.5 s per contact switch.
        mm_per_px = 0.1
        expected = 0.0
        for route in routes:
            breakdown = route["path_motion_breakdown"]
            expected += (
                breakdown["sweep_length_px"] * mm_per_px / 10.0
                + breakdown["transfer_length_px"] * mm_per_px / 20.0
                + breakdown["turn_count"] * 1.0
                + breakdown["contact_switch_count"] * 0.5
            )
        assert produced["predicted_execution_time_s"] == pytest.approx(
            expected, abs=1e-9
        )
        assert produced["predicted_execution_time_s"] > 0.0

        # The reported components are the routes' own, summed.
        assert produced["sweep_length_px"] == pytest.approx(
            sum(r["path_motion_breakdown"]["sweep_length_px"] for r in routes),
            abs=1e-9,
        )
        assert produced["transfer_length_px"] == pytest.approx(
            sum(r["path_motion_breakdown"]["transfer_length_px"] for r in routes),
            abs=1e-9,
        )
        assert produced["turn_count"] == sum(
            int(r["path_motion_breakdown"]["turn_count"]) for r in routes
        )
        assert produced["contact_switch_count"] == sum(
            int(r["path_motion_breakdown"]["contact_switch_count"]) for r in routes
        )

    def test_explicit_execution_model_overrides_settings(self):
        settings = _settings()
        mask = _compact_disk(40)
        routes = action_routes_for_mask(mask, settings)
        override = ExecutionCostModel(
            sweep_speed_mm_s=5.0,
            transfer_speed_mm_s=10.0,
            turn_time_s=2.0,
            contact_switch_time_s=1.0,
            mm_per_px=0.1,
        )
        produced = evaluate_routes(routes, mask, settings, execution_model=override)
        expected = 0.0
        for route in routes:
            breakdown = route["path_motion_breakdown"]
            expected += override.time_s(
                sweep_length_px=breakdown["sweep_length_px"],
                transfer_length_px=breakdown["transfer_length_px"],
                turn_count=int(breakdown["turn_count"]),
                contact_switch_count=int(breakdown["contact_switch_count"]),
            )
        assert produced["predicted_execution_time_s"] == pytest.approx(
            expected, abs=1e-9
        )
        # The override really replaced the settings model: every component is
        # priced slower, so the total must be strictly larger.
        baseline = evaluate_routes(routes, mask, settings)
        assert produced["predicted_execution_time_s"] > baseline[
            "predicted_execution_time_s"
        ]


class TestExternalRoute:
    def test_external_route_without_breakdown_is_evaluated(self):
        settings = _settings()
        radius = float(settings.effective_coverage_diameter_px) / 2.0
        mask = np.zeros((100, 120), dtype=bool)
        mask[20:60, 10:90] = True
        route = _external_route()

        produced = evaluate_routes([route], mask, settings)

        # Coverage is defined and uses the same footprint geometry as the
        # runner's recomputation, external route or not.
        footprint = _runner_footprint(
            mask.shape, route["planned_sweep_segments"], radius
        )
        covered = int(np.logical_and(mask, footprint).sum())
        assert produced["coverage"] == pytest.approx(
            covered / max(1, int(mask.sum())), abs=1e-9
        )
        assert 0.0 < produced["coverage"] <= 1.0
        assert produced["footprint_pixels"] == int(footprint.sum())
        assert produced["predicted_execution_time_s"] > 0.0
        assert produced["route_count"] == 1
        # No ``points`` list: the representation-scale count falls back to
        # the accounting segments' points.
        assert produced["action_points"] == 4
        assert produced["execution_length_px"] == 140.0

        # No persisted decomposition: the components come from the shared
        # expander, at the planner's own turn-measurement scale.
        components = expand_route(route, turn_run_px=radius).components()
        assert produced["sweep_length_px"] == pytest.approx(
            components["sweep_length_px"], abs=1e-9
        )
        assert produced["transfer_length_px"] == pytest.approx(
            components["transfer_length_px"], abs=1e-9
        )
        assert produced["turn_count"] == int(components["turn_count"])
        assert produced["contact_switch_count"] == int(
            components["contact_switch_count"]
        )

    def test_external_route_accepts_bare_point_list_segments(self):
        # External adapters may emit segments as bare point lists; the
        # footprint and the expansion both accept that shape.
        settings = _settings()
        route = _external_route()
        route["planned_sweep_segments"] = [
            [[20, 30], [80, 30]],
            [[20, 50], [80, 50]],
        ]
        mask = np.zeros((100, 120), dtype=bool)
        mask[20:60, 10:90] = True
        produced = evaluate_routes([route], mask, settings)
        assert produced["coverage"] > 0.0
        assert produced["predicted_execution_time_s"] > 0.0


class TestReferenceSpill:
    def test_spill_and_reference_coverage_follow_geometry(self):
        settings = _settings()
        radius = float(settings.effective_coverage_diameter_px) / 2.0
        mask, reference, route = _spill_scenario()
        produced = evaluate_routes(
            [route], mask, settings, reference_mask=reference
        )

        footprint = _runner_footprint(
            mask.shape, route["planned_sweep_segments"], radius
        )
        footprint_px = int(footprint.sum())
        reference_covered_px = int(np.logical_and(reference, footprint).sum())
        covered_px = int(np.logical_and(mask, footprint).sum())
        reference_px = int(reference.sum())
        spill_px = footprint_px - reference_covered_px

        assert produced["reference_px"] == reference_px
        assert produced["reference_coverage"] == pytest.approx(
            reference_covered_px / reference_px, abs=1e-9
        )
        assert produced["spill_pixels"] == spill_px
        assert produced["spill_ratio"] == pytest.approx(
            spill_px / footprint_px, abs=1e-9
        )
        assert produced["coverage"] == pytest.approx(
            covered_px / int(mask.sum()), abs=1e-9
        )
        # The sweeps run past the reference on both sides: real spill.
        assert produced["spill_pixels"] > 0
        assert 0.0 < produced["spill_ratio"] < 1.0
        # The reference strictly contains the mask, so the same footprint
        # covers a smaller fraction of it than of the mask.
        assert produced["reference_coverage"] < produced["coverage"]
        # With the mask inside the reference, the footprint decomposes
        # exactly into reference-covered plus spill.
        assert produced["footprint_pixels"] == reference_covered_px + spill_px

    def test_without_reference_spill_is_none(self):
        settings = _settings()
        mask, _, route = _spill_scenario()
        produced = evaluate_routes([route], mask, settings)
        assert produced["reference_px"] is None
        assert produced["reference_coverage"] is None
        assert produced["spill_pixels"] is None
        assert produced["spill_ratio"] is None
        assert produced["coverage"] > 0.0

    def test_reference_shape_mismatch_raises(self):
        settings = _settings()
        with pytest.raises(ValueError):
            evaluate_routes(
                [],
                np.zeros((10, 10), dtype=bool),
                settings,
                reference_mask=np.zeros((12, 10), dtype=bool),
            )


class TestDegenerateInput:
    def test_empty_routes_yield_zero_metrics(self):
        settings = _settings()
        mask = _compact_disk(40)
        produced = evaluate_routes([], mask, settings)
        assert produced["route_count"] == 0
        assert produced["action_points"] == 0
        assert produced["dirt_px"] == int(mask.sum())
        assert produced["covered_px"] == 0
        assert produced["coverage"] == 0.0
        assert produced["footprint_pixels"] == 0
        assert produced["sweep_length_px"] == 0.0
        assert produced["transfer_length_px"] == 0.0
        assert produced["turn_count"] == 0
        assert produced["contact_switch_count"] == 0
        assert produced["execution_length_px"] == 0.0
        assert produced["predicted_execution_time_s"] == 0.0
        assert produced["reference_coverage"] is None
        assert produced["spill_pixels"] is None

    def test_empty_mask_and_empty_routes_yield_zero_metrics(self):
        settings = _settings()
        produced = evaluate_routes([], np.zeros((30, 30), dtype=bool), settings)
        assert produced["coverage"] == 0.0
        assert produced["dirt_px"] == 0
        assert produced["covered_px"] == 0
        assert produced["footprint_pixels"] == 0
        assert produced["predicted_execution_time_s"] == 0.0

    def test_clean_scene_reports_wasted_motion_with_zero_coverage(self):
        # Plan 6.3: a clean scene's wasted motion is data, so an empty mask
        # zeroes the coverage ratio (zero denominator) while the motion
        # metrics still measure what the routes swept.
        settings = _settings()
        mask = np.zeros((60, 60), dtype=bool)
        produced = evaluate_routes([_external_route()], mask, settings)
        assert produced["dirt_px"] == 0
        assert produced["covered_px"] == 0
        assert produced["coverage"] == 0.0
        assert produced["footprint_pixels"] > 0
        assert produced["predicted_execution_time_s"] > 0.0

    def test_non_2d_mask_raises(self):
        settings = _settings()
        with pytest.raises(ValueError):
            evaluate_routes([], np.zeros((4, 4, 3), dtype=np.uint8), settings)

    def test_uint8_mask_is_accepted(self):
        settings = _settings()
        mask = np.zeros((60, 60), dtype=np.uint8)
        mask[10:50, 10:50] = 255
        produced = evaluate_routes([_external_route()], mask, settings)
        assert produced["dirt_px"] == 1600
        assert produced["coverage"] > 0.0
