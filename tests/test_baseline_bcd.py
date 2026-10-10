"""Tests for external baseline X1 (BCD decomposition + boustrophedon coverage).

The tests pin what the shared evaluator and the frozen execution cost model
rely on: the route-dict contract on the frozen golden masks, the footprint
coverage of the input mask, the sweep+transfer length identity, determinism,
and the degenerate-input guarantees. The decomposition itself is pinned on
synthetic shapes with known geometry -- an obstacle-free component is one
cell, a hole is cut into its own cell and is never swept, and the pass
spacing never exceeds the calibrated coverage diameter.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import numpy as np
import pytest
from PIL import Image

from PRISM.system.baselines.bcd import SCAN_COLUMNS, SCAN_ROWS, plan_boustrophedon
from PRISM.utils.settings import resolve_action_point_settings
from PRISM.utils.workspace import coverage_for_route_segments, local_tool_coverage

_FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "golden_00c1387"
_MASK_ROOT = _FIXTURE_DIR / "masks"

# The exact config the golden fixtures were captured with (tool 30 mm at
# 0.2 mm/px -> 150 px coverage diameter, 75 px radius, 120 px pass spacing),
# so the baseline is measured on the same planning geometry the contract
# test pins.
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


def _golden_settings():
    return resolve_action_point_settings(_GOLDEN_SETTINGS_CONFIG)


def _synthetic_settings(**overrides):
    """A small synthetic tool (10 px diameter, 8 px spacing) for fast tests."""

    payload = {
        "action_points.mode": "hardware_aware",
        "action_points.hardware_profile": "synthetic_bcd_calibration",
        "action_points.tool_effective_coverage_diameter_mm": 1.0,
        "action_points.deployment_mm_per_px": 0.1,
        "action_points.route_overlap_ratio": 0.2,
        "action_points.min_actionable_dirt_area_mm2": 0.01,
        "action_points.route_processing_max_size": 1024,
    }
    payload.update(overrides)
    return resolve_action_point_settings(_DottedConfig(payload))


def _load_mask(mask_rel: str) -> np.ndarray:
    return np.array(Image.open(_MASK_ROOT / mask_rel)) > 0


def _picks():
    index = json.loads((_FIXTURE_DIR / "INDEX.json").read_text(encoding="utf-8"))
    return index["picks"]


def _coverage(mask: np.ndarray, routes, radius_px: float) -> float:
    """Footprint ∩ mask over Σmask, the evaluator's planning-input measure."""

    segments = [
        segment
        for route in routes
        for segment in (route.get("planned_sweep_segments") or [])
    ]
    if not segments:
        return 0.0
    covered, _ = coverage_for_route_segments(mask.shape, segments, radius_px)
    return float(np.logical_and(mask, covered).sum()) / max(1, int(mask.sum()))


def _footprint(mask: np.ndarray, routes, radius_px: float) -> np.ndarray:
    footprint = np.zeros(mask.shape, dtype=bool)
    for route in routes:
        for segment in route.get("planned_sweep_segments") or []:
            points = segment.get("action_points_xy") or []
            if not points:
                continue
            bounds, local = local_tool_coverage(mask.shape, points, radius_px)
            x1, x2, y1, y2 = bounds
            if x2 <= x1 or y2 <= y1:
                continue
            footprint[y1:y2, x1:x2] |= local
    return footprint


def _pass_lines(route) -> List[int]:
    """Distinct pass-line coordinates of one route, along the sweep axis.

    The sweep runs perpendicular to the scan axis: a column scan sweeps
    horizontal passes identified by their row, a row scan sweeps vertical
    passes identified by their column.
    """

    axis_is_x = route["cleaning_primitive"]["scan_direction"] == SCAN_COLUMNS
    index = 1 if axis_is_x else 0
    return sorted(
        {
            int(segment["action_points_xy"][0][index])
            for segment in route["planned_sweep_segments"]
        }
    )


def _rectangle(height=300, width=500, y=50, x=50):
    mask = np.zeros((400, 600), dtype=bool)
    mask[y : y + height, x : x + width] = True
    return mask


class TestFrozenMaskContract:
    """The route contract and the coverage measure on the 12 frozen masks."""

    @pytest.mark.parametrize("pick", _picks(), ids=lambda p: p["mask_rel"])
    def test_route_contract_fields(self, pick):
        mask = _load_mask(pick["mask_rel"])
        settings = _golden_settings()
        routes = plan_boustrophedon(mask, settings)
        if not mask.any():
            assert routes == []
            return

        height, width = mask.shape
        assert routes, "a non-empty mask must produce at least one route"
        for route in routes:
            segments = route["planned_sweep_segments"]
            assert isinstance(segments, list) and segments
            flattened: List[List[int]] = []
            for segment in segments:
                points = segment["action_points_xy"]
                assert len(points) >= 1
                for point in points:
                    assert len(point) == 2
                    x, y = int(point[0]), int(point[1])
                    assert 0 <= x < width and 0 <= y < height
                    flattened.append([x, y])
            assert route["action_points_xy"] == flattened
            assert isinstance(route["planned_path_length_px"], float)
            # A one-pixel target exports a single-point pass, whose sweep
            # length is zero by construction (the footprint still cleans it),
            # so the bound is zero rather than strictly positive.
            assert route["planned_path_length_px"] >= 0.0
            assert route["trajectory_primitive_type"] == "boustrophedon"
            assert route["trajectory_pattern"] == "boustrophedon_cells"
            assert route["empty_pool_fallback"] is False

            primitive = route["cleaning_primitive"]
            assert primitive["primitive_type"] == "boustrophedon"
            assert primitive["pattern"] == "boustrophedon"
            assert primitive["spacing_px"] == pytest.approx(
                settings.route_spacing_px
            )
            assert primitive["tool_radius_px"] == pytest.approx(
                settings.effective_coverage_diameter_px / 2.0
            )
            assert primitive["scan_direction"] in (SCAN_COLUMNS, SCAN_ROWS)
            assert primitive["cell_count"] == len(primitive["cell_scan_ranges"])

            breakdown = route["path_motion_breakdown"]
            assert set(breakdown) == {
                "sweep_length_px",
                "transfer_length_px",
                "turn_count",
                "contact_switch_count",
            }
            assert isinstance(breakdown["sweep_length_px"], float)
            assert isinstance(breakdown["transfer_length_px"], float)
            assert isinstance(breakdown["turn_count"], int)
            assert isinstance(breakdown["contact_switch_count"], int)
            assert breakdown["contact_switch_count"] == len(segments)

    @pytest.mark.parametrize("pick", _picks(), ids=lambda p: p["mask_rel"])
    def test_footprint_covers_input_mask(self, pick):
        """Tool footprint ∩ dirt over Σdirt, recomputed independently.

        The pre-registered threshold is 0.90; the measured floor over the
        frozen masks is reported in the run log, so a regression that eats
        into the boundary slivers fails here rather than in the paper.
        """

        mask = _load_mask(pick["mask_rel"])
        if not mask.any():
            pytest.skip("empty mask")
        settings = _golden_settings()
        routes = plan_boustrophedon(mask, settings)
        coverage = _coverage(mask, routes, settings.effective_coverage_diameter_px / 2)
        assert coverage >= 0.90, f"{pick['mask_rel']} coverage {coverage:.4f} < 0.90"

    @pytest.mark.parametrize("pick", _picks(), ids=lambda p: p["mask_rel"])
    def test_sweep_plus_transfer_is_planned_length(self, pick):
        mask = _load_mask(pick["mask_rel"])
        if not mask.any():
            pytest.skip("empty mask")
        settings = _golden_settings()
        for route in plan_boustrophedon(mask, settings):
            breakdown = route["path_motion_breakdown"]
            assert (
                breakdown["sweep_length_px"] + breakdown["transfer_length_px"]
                == pytest.approx(route["planned_path_length_px"], abs=1e-6)
            )

    @pytest.mark.parametrize(
        "mask_rel", ["test/354-Generate-20260902.png", "test/050-20260604.png"]
    )
    def test_replanning_is_deterministic(self, mask_rel):
        mask = _load_mask(mask_rel)
        settings = _golden_settings()
        assert plan_boustrophedon(mask, settings) == plan_boustrophedon(mask, settings)


class TestDegenerateInputs:
    def test_empty_mask_returns_no_routes(self):
        settings = _synthetic_settings()
        assert plan_boustrophedon(np.zeros((40, 60), dtype=bool), settings) == []
        assert plan_boustrophedon(np.zeros((40, 60), dtype=np.uint8), settings) == []

    def test_mask_must_be_two_dimensional(self):
        settings = _synthetic_settings()
        with pytest.raises(ValueError):
            plan_boustrophedon(np.zeros((4, 4, 3), dtype=bool), settings)

    def test_noise_only_mask_plans_without_crashing(self):
        settings = _synthetic_settings()
        mask = np.zeros((80, 90), dtype=bool)
        mask[3, 3] = True
        mask[70, 84] = True
        mask[40, 45] = True
        routes = plan_boustrophedon(mask, settings)
        assert len(routes) == 3
        for route in routes:
            assert route["planned_sweep_segments"]
            for segment in route["planned_sweep_segments"]:
                for x, y in segment["action_points_xy"]:
                    assert 0 <= x < 90 and 0 <= y < 80
            breakdown = route["path_motion_breakdown"]
            assert (
                breakdown["sweep_length_px"] + breakdown["transfer_length_px"]
                == pytest.approx(route["planned_path_length_px"], abs=1e-6)
            )
        # Every noise pixel is inside its own pass footprint.
        assert _coverage(mask, routes, settings.effective_coverage_diameter_px / 2) == (
            pytest.approx(1.0)
        )


class TestDecompositionGeometry:
    """BCD structure and coverage guarantees on shapes with known geometry."""

    def test_obstacle_free_component_is_a_single_cell(self):
        settings = _synthetic_settings()
        mask = _rectangle(height=200, width=400)
        routes = plan_boustrophedon(mask, settings)
        assert len(routes) == 1
        route = routes[0]
        primitive = route["cleaning_primitive"]
        assert primitive["cell_count"] == 1
        assert primitive["cell_scan_ranges"] == [[50, 449]]

        spacing = float(settings.route_spacing_px)
        diameter = float(settings.effective_coverage_diameter_px)
        pass_lines = _pass_lines(route)
        assert len(pass_lines) >= 2
        # First and last dirt rows are always scanned, and consecutive pass
        # lines never sit further apart than the calibrated spacing.
        assert pass_lines[0] == 50 and pass_lines[-1] == 249
        gaps = [b - a for a, b in zip(pass_lines, pass_lines[1:])]
        assert max(gaps) <= max(1.0, spacing)
        assert max(gaps) <= diameter

    def test_hole_is_cut_into_its_own_cell_and_never_swept(self):
        settings = _synthetic_settings()
        radius_px = settings.effective_coverage_diameter_px / 2.0
        mask = _rectangle(height=200, width=200)
        hole_x1, hole_x2, hole_y1, hole_y2 = 120, 180, 120, 180
        mask[hole_y1:hole_y2, hole_x1:hole_x2] = False
        routes = plan_boustrophedon(mask, settings)
        assert len(routes) == 1
        route = routes[0]
        primitive = route["cleaning_primitive"]

        # The hole's extent along the scan axis is exactly one cell: the
        # decomposition treats it as an obstacle, not as background.
        axis_is_x = primitive["scan_direction"] == SCAN_COLUMNS
        hole_range = (
            [hole_x1, hole_x2 - 1] if axis_is_x else [hole_y1, hole_y2 - 1]
        )
        assert hole_range in primitive["cell_scan_ranges"]
        assert primitive["cell_count"] >= 3

        # No sweep centreline enters the hole.
        for segment in route["planned_sweep_segments"]:
            for x, y in segment["action_points_xy"]:
                inside = (
                    hole_x1 <= x < hole_x2 and hole_y1 <= y < hole_y2
                )
                assert not inside

        # The hole's deep interior -- further than the tool radius from any
        # dirt -- stays untouched by the footprint; only the rim the brush
        # unavoidably hangs over is reached.
        footprint = _footprint(mask, routes, radius_px)
        deep = np.zeros(mask.shape, dtype=bool)
        margin = int(radius_px) + 1
        deep[
            hole_y1 + margin : hole_y2 - margin,
            hole_x1 + margin : hole_x2 - margin,
        ] = True
        assert deep.any()
        assert not np.logical_and(footprint, deep).any()

        coverage = _coverage(mask, routes, radius_px)
        assert coverage >= 0.98, f"rectangle-with-hole coverage {coverage:.4f}"

    def test_pass_spacing_never_exceeds_coverage_diameter(self):
        settings = _synthetic_settings()
        diameter = float(settings.effective_coverage_diameter_px)
        mask = np.zeros((600, 200), dtype=bool)
        mask[100:500, 60:140] = True
        routes = plan_boustrophedon(mask, settings)
        assert len(routes) == 1
        pass_lines = _pass_lines(routes[0])
        gaps = [b - a for a, b in zip(pass_lines, pass_lines[1:])]
        assert gaps and max(gaps) <= diameter

    def test_one_route_per_component_ordered_by_bounding_box(self):
        settings = _synthetic_settings()
        mask = np.zeros((300, 400), dtype=bool)
        mask[200:260, 250:350] = True
        mask[20:90, 30:150] = True
        mask[120:180, 180:280] = True
        routes = plan_boustrophedon(mask, settings)
        assert len(routes) == 3
        first_points = [
            min(
                (int(point[1]), int(point[0]))
                for segment in route["planned_sweep_segments"]
                for point in segment["action_points_xy"]
            )
            for route in routes
        ]
        assert first_points == sorted(first_points)

    def test_tool_geometry_is_read_from_settings_not_hardcoded(self):
        mask = np.zeros((500, 120), dtype=bool)
        mask[100:400, 40:80] = True
        calibrations = [
            {
                "action_points.tool_effective_coverage_diameter_mm": 30.0,
                "action_points.deployment_mm_per_px": 0.2,
                "action_points.route_overlap_ratio": 0.2,
            },
            {
                "action_points.tool_effective_coverage_diameter_mm": 20.0,
                "action_points.deployment_mm_per_px": 0.2,
                "action_points.route_overlap_ratio": 0.4,
            },
        ]
        for overrides in calibrations:
            settings = _synthetic_settings(**overrides)
            routes = plan_boustrophedon(mask, settings)
            assert len(routes) == 1
            primitive = routes[0]["cleaning_primitive"]
            assert primitive["tool_radius_px"] == pytest.approx(
                settings.effective_coverage_diameter_px / 2.0
            )
            assert primitive["spacing_px"] == pytest.approx(settings.route_spacing_px)
            diameter = float(settings.effective_coverage_diameter_px)
            pass_lines = _pass_lines(routes[0])
            gaps = [b - a for a, b in zip(pass_lines, pass_lines[1:])]
            assert gaps and max(gaps) <= diameter
