"""Tests for external baseline X4 (full-basin boustrophedon coverage).

X4 sweeps the whole allowed region Ω with the calibrated tool. These tests
pin the route-dict contract the shared evaluator relies on, the coverage and
boundary behaviour on real region masks and on synthetic shapes with known
geometry, the sweep+transfer length identity, and the determinism and
empty-input guarantees an external adapter must keep.
"""

import time
import unittest
from pathlib import Path
from typing import List

import numpy as np

from PRISM.runtime.config_loader import resolve_experiment
from PRISM.system.baselines.full_basin import (
    load_allowed_region_mask,
    plan_full_basin,
    plan_full_basin_from_path,
)
from PRISM.utils.settings import resolve_action_point_settings
from PRISM.utils.workspace import coverage_for_route_segments

_REPO_ROOT = Path(__file__).resolve().parents[1]
_REGION_DIR = _REPO_ROOT / "data" / "allowed_region_64B"


class _DottedConfig(dict):
    def get(self, key, default=None):
        return super().get(key, default)


def _synthetic_settings(**overrides):
    """A small synthetic tool (10 px diameter, 8 px spacing) for fast tests."""

    payload = {
        "action_points.mode": "hardware_aware",
        "action_points.hardware_profile": "synthetic_full_basin_calibration",
        "action_points.tool_effective_coverage_diameter_mm": 1.0,
        "action_points.deployment_mm_per_px": 0.1,
        "action_points.route_overlap_ratio": 0.2,
        "action_points.min_actionable_dirt_area_mm2": 0.01,
        "action_points.route_processing_max_size": 1024,
    }
    payload.update(overrides)
    return resolve_action_point_settings(_DottedConfig(payload))


def _deployment_settings():
    """The real deployment calibration the region masks were captured with."""

    return resolve_experiment("E00", _REPO_ROOT / "config").settings


def _real_region_paths() -> List[Path]:
    """Five region masks spread across the val split (deterministic pick)."""

    directory = _REGION_DIR / "val"
    if not directory.is_dir():
        raise FileNotFoundError(f"allowed region split missing: {directory}")
    paths = sorted(directory.glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"no allowed region masks under {directory}")
    step = max(1, len(paths) // 5)
    return paths[::step][:5]


def _rectangle(height=400, width=600):
    mask = np.zeros((height, width), dtype=bool)
    mask[:, :] = True
    return mask


def _l_shape(height=200, width=600):
    mask = np.zeros((height, width), dtype=bool)
    mask[: height // 2, :] = True
    mask[height // 2 :, : width // 5] = True
    return mask


def _disk(radius=200):
    size = 2 * radius + 40
    yy, xx = np.mgrid[0:size, 0:size]
    mask = (yy - (size - 1) / 2) ** 2 + (xx - (size - 1) / 2) ** 2 <= radius**2
    return mask


def _ring(outer=300, inner=150):
    size = 2 * outer + 40
    yy, xx = np.mgrid[0:size, 0:size]
    distance = (yy - (size - 1) / 2) ** 2 + (xx - (size - 1) / 2) ** 2
    return (distance <= outer**2) & (distance > inner**2)


def _two_bars():
    """Wide top bar and narrow bottom bar: the bbox is wider than the bottom."""

    mask = np.zeros((200, 600), dtype=bool)
    mask[:60, :] = True
    mask[120:, :120] = True
    return mask


def _omega_coverage(mask, routes, radius_px):
    coverage, _ = coverage_for_route_segments(
        mask.shape, routes[0]["planned_sweep_segments"], radius_px
    )
    covered = np.logical_and(coverage, mask).sum()
    return float(covered) / float(mask.sum())


def _inside_ratio(mask, routes):
    points = routes[0]["action_points_xy"]
    inside = sum(1 for x, y in points if mask[y, x])
    return inside / max(1, len(points))


class RouteContractTests(unittest.TestCase):
    """The route dict must be the planner's shape, field for field."""

    def test_route_dict_matches_the_planner_contract(self):
        settings = _synthetic_settings()
        routes = plan_full_basin(_rectangle(), settings)
        self.assertEqual(len(routes), 1)
        route = routes[0]
        segments = route["planned_sweep_segments"]
        self.assertIsInstance(segments, list)
        self.assertGreater(len(segments), 1)
        for segment in segments:
            self.assertEqual(set(segment), {"action_points_xy"})
            points = segment["action_points_xy"]
            self.assertGreaterEqual(len(points), 1)
            for point in points:
                self.assertIsInstance(point, list)
                self.assertEqual(len(point), 2)
                self.assertIsInstance(point[0], int)
                self.assertIsInstance(point[1], int)
        self.assertEqual(
            route["action_points_xy"],
            [list(point) for segment in segments for point in segment["action_points_xy"]],
        )
        self.assertIsInstance(route["planned_path_length_px"], float)
        self.assertGreater(route["planned_path_length_px"], 0.0)
        self.assertEqual(
            route["trajectory_primitive_type"], "full_basin_boustrophedon"
        )
        self.assertEqual(
            route["trajectory_pattern"], "full_basin_boustrophedon"
        )
        self.assertIs(route["empty_pool_fallback"], False)
        primitive = route["cleaning_primitive"]
        self.assertEqual(primitive["primitive_type"], "full_basin_boustrophedon")
        self.assertEqual(primitive["pattern"], "boustrophedon")
        self.assertEqual(primitive["spacing_px"], settings.route_spacing_px)
        self.assertEqual(
            primitive["tool_radius_px"],
            settings.effective_coverage_diameter_px / 2.0,
        )
        breakdown = route["path_motion_breakdown"]
        self.assertEqual(
            set(breakdown),
            {
                "sweep_length_px",
                "transfer_length_px",
                "turn_count",
                "contact_switch_count",
            },
        )
        self.assertEqual(breakdown["contact_switch_count"], len(segments))
        self.assertEqual(breakdown["turn_count"], 0)
        self.assertGreater(breakdown["sweep_length_px"], 0.0)

    def test_tool_parameters_are_read_from_settings(self):
        # Two calibrations of the same synthetic tool: every spacing-derived
        # quantity must follow the settings, never a hardcoded constant.
        coarse = _synthetic_settings(**{"action_points.deployment_mm_per_px": 0.1})
        fine = _synthetic_settings(**{"action_points.deployment_mm_per_px": 0.2})
        coarse_routes = plan_full_basin(_rectangle(), coarse)
        fine_routes = plan_full_basin(_rectangle(), fine)
        for routes, settings in ((coarse_routes, coarse), (fine_routes, fine)):
            primitive = routes[0]["cleaning_primitive"]
            self.assertEqual(primitive["spacing_px"], settings.route_spacing_px)
            self.assertEqual(
                primitive["tool_radius_px"],
                settings.effective_coverage_diameter_px / 2.0,
            )
        self.assertGreater(coarse.route_spacing_px, fine.route_spacing_px)
        self.assertGreater(
            len(fine_routes[0]["planned_sweep_segments"]),
            len(coarse_routes[0]["planned_sweep_segments"]),
        )

    def test_scanline_rows_step_at_the_calibrated_spacing_and_pin_the_extent(self):
        settings = _synthetic_settings()
        spacing = int(round(settings.route_spacing_px))
        mask = _rectangle(height=400, width=600)
        routes = plan_full_basin(mask, settings)
        rows = sorted({y for _, y in routes[0]["action_points_xy"]})
        self.assertEqual(rows, list(range(0, 400, spacing)) + [399])

    def test_consecutive_passes_alternate_direction(self):
        settings = _synthetic_settings()
        routes = plan_full_basin(_rectangle(), settings)
        segments = routes[0]["planned_sweep_segments"]
        directions = []
        for segment in segments:
            points = segment["action_points_xy"]
            directions.append(points[-1][0] > points[0][0])
        self.assertTrue(directions[0])
        for first, second in zip(directions, directions[1:]):
            self.assertNotEqual(first, second)
        # A serpentine over a full rectangle repositions across exactly one
        # row gap between consecutive passes.
        spacing = float(settings.route_spacing_px)
        passes = [segment["action_points_xy"] for segment in segments]
        transfers = [
            float(np.hypot(second[0][0] - first[-1][0], second[0][1] - first[-1][1]))
            for first, second in zip(passes, passes[1:])
        ]
        self.assertTrue(transfers)
        self.assertLessEqual(max(transfers), spacing + 1e-9)

    def test_action_points_flatten_the_sweep_segments(self):
        settings = _synthetic_settings()
        routes = plan_full_basin(_l_shape(), settings)
        flattened = [
            list(point)
            for segment in routes[0]["planned_sweep_segments"]
            for point in segment["action_points_xy"]
        ]
        self.assertEqual(routes[0]["action_points_xy"], flattened)


class RegionCoverageTests(unittest.TestCase):
    """Coverage and boundary respect, on real region masks and synthetics."""

    def test_real_region_masks_are_almost_fully_covered(self):
        settings = _deployment_settings()
        radius_px = settings.effective_coverage_diameter_px / 2.0
        paths = _real_region_paths()
        self.assertGreaterEqual(len(paths), 3)
        for path in paths:
            with self.subTest(region=path.name):
                mask = load_allowed_region_mask(path)
                self.assertIsNotNone(mask)
                routes = plan_full_basin(mask, settings)
                self.assertEqual(len(routes), 1)
                coverage = _omega_coverage(mask, routes, radius_px)
                self.assertGreaterEqual(
                    coverage,
                    0.95,
                    f"{path.name}: Ω coverage {coverage:.4f} below 0.95",
                )

    def test_segment_points_stay_inside_omega_on_real_region_masks(self):
        settings = _deployment_settings()
        for path in _real_region_paths():
            with self.subTest(region=path.name):
                mask = load_allowed_region_mask(path)
                routes = plan_full_basin(mask, settings)
                inside = _inside_ratio(mask, routes)
                self.assertGreaterEqual(
                    inside,
                    0.99,
                    f"{path.name}: {inside:.4f} of sweep points outside Ω",
                )

    def test_synthetic_shapes_keep_every_point_inside_omega(self):
        settings = _synthetic_settings()
        radius_px = settings.effective_coverage_diameter_px / 2.0
        for name, mask in (
            ("rectangle", _rectangle()),
            ("l_shape", _l_shape()),
            ("disk", _disk()),
            ("ring", _ring()),
            ("two_bars", _two_bars()),
        ):
            with self.subTest(shape=name):
                routes = plan_full_basin(mask, settings)
                self.assertEqual(len(routes), 1)
                self.assertEqual(_inside_ratio(mask, routes), 1.0)
                self.assertGreaterEqual(
                    _omega_coverage(mask, routes, radius_px), 0.95
                )

    def test_runs_are_clipped_per_row_not_per_bounding_box(self):
        # The bottom bar is a fifth of the width of the top bar: a bbox-wide
        # sweep would drag the tool across clean surface below the top bar.
        settings = _synthetic_settings()
        mask = _two_bars()
        routes = plan_full_basin(mask, settings)
        for x, y in routes[0]["action_points_xy"]:
            self.assertTrue(mask[y, x], f"point ({x}, {y}) is outside Ω")
            if y >= 120:
                self.assertLess(x, 120, "bottom-bar pass escaped its own run")

    def test_disconnected_components_are_all_swept(self):
        settings = _synthetic_settings()
        mask = np.zeros((400, 800), dtype=bool)
        mask[50:150, 50:250] = True
        mask[250:350, 550:750] = True
        routes = plan_full_basin(mask, settings)
        points = routes[0]["action_points_xy"]
        self.assertTrue(any(50 <= x < 250 and 50 <= y < 150 for x, y in points))
        self.assertTrue(any(550 <= x < 750 and 250 <= y < 350 for x, y in points))
        self.assertEqual(_inside_ratio(mask, routes), 1.0)

    def test_single_row_and_sub_spacing_regions_are_swept(self):
        settings = _synthetic_settings()
        single_row = np.zeros((1, 300), dtype=bool)
        single_row[0, 20:280] = True
        routes = plan_full_basin(single_row, settings)
        self.assertEqual(len(routes), 1)
        self.assertTrue(
            all(y == 0 for _, y in routes[0]["action_points_xy"])
        )
        self.assertGreaterEqual(
            routes[0]["planned_path_length_px"], 259.0
        )

        small = np.zeros((20, 30), dtype=bool)
        small[5:15, 5:25] = True
        routes = plan_full_basin(small, settings)
        self.assertEqual(len(routes), 1)
        self.assertEqual(_inside_ratio(small, routes), 1.0)
        rows = sorted({y for _, y in routes[0]["action_points_xy"]})
        self.assertEqual(rows, [5, 13, 14])


class LengthIdentityTests(unittest.TestCase):
    """The exported decomposition must re-add to the exported length."""

    def test_sweep_plus_transfer_equals_planned_path_length(self):
        settings = _synthetic_settings()
        for name, mask in (
            ("rectangle", _rectangle()),
            ("l_shape", _l_shape()),
            ("disk", _disk()),
            ("ring", _ring()),
        ):
            with self.subTest(shape=name):
                route = plan_full_basin(mask, settings)[0]
                breakdown = route["path_motion_breakdown"]
                self.assertAlmostEqual(
                    breakdown["sweep_length_px"] + breakdown["transfer_length_px"],
                    route["planned_path_length_px"],
                    places=6,
                )

    def test_transfer_length_counts_inter_pass_moves(self):
        settings = _synthetic_settings()
        route = plan_full_basin(_rectangle(), settings)[0]
        breakdown = route["path_motion_breakdown"]
        spacing = settings.route_spacing_px
        passes = len(route["planned_sweep_segments"])
        self.assertGreater(breakdown["transfer_length_px"], 0.0)
        self.assertLessEqual(
            breakdown["transfer_length_px"], spacing * (passes - 1) + 1e-6
        )
        route = plan_full_basin(_l_shape(), settings)[0]
        self.assertGreater(
            route["path_motion_breakdown"]["transfer_length_px"], 0.0
        )


class RobustnessTests(unittest.TestCase):
    """Empty inputs, missing files, determinism, large-image performance."""

    def test_empty_and_missing_regions_return_no_routes(self):
        settings = _synthetic_settings()
        empty_masks = (
            None,
            np.zeros((64, 96), dtype=np.uint8),
            np.zeros((64, 96), dtype=bool),
            np.zeros((1, 1), dtype=np.uint8),
            np.zeros((0, 0), dtype=bool),
        )
        for mask in empty_masks:
            with self.subTest(mask=repr(mask)):
                self.assertEqual(plan_full_basin(mask, settings), [])

    def test_missing_region_file_is_not_an_error(self):
        settings = _synthetic_settings()
        missing = _REGION_DIR / "val" / "188-20260825.png"
        self.assertFalse(missing.exists())
        self.assertIsNone(load_allowed_region_mask(missing))
        self.assertEqual(plan_full_basin_from_path(missing, settings), [])
        self.assertEqual(
            plan_full_basin(load_allowed_region_mask(missing), settings), []
        )

    def test_non_2d_region_is_rejected(self):
        settings = _synthetic_settings()
        with self.assertRaisesRegex(ValueError, "2D"):
            plan_full_basin(np.zeros((8, 8, 3), dtype=np.uint8), settings)

    def test_planning_is_deterministic(self):
        settings = _deployment_settings()
        for name, mask in (
            ("l_shape", _l_shape()),
            ("disk", _disk()),
        ):
            with self.subTest(shape=name):
                first = plan_full_basin(mask, settings)
                second = plan_full_basin(mask, settings)
                self.assertEqual(first, second)
        path = _real_region_paths()[0]
        mask = load_allowed_region_mask(path)
        self.assertEqual(
            plan_full_basin(mask, settings), plan_full_basin(mask, settings)
        )

    def test_full_frame_region_plans_in_seconds(self):
        settings = _deployment_settings()
        path = _real_region_paths()[0]
        mask = load_allowed_region_mask(path)
        self.assertEqual(mask.shape, (4096, 3072))
        started = time.time()
        routes = plan_full_basin(mask, settings)
        elapsed = time.time() - started
        self.assertEqual(len(routes), 1)
        self.assertGreater(len(routes[0]["planned_sweep_segments"]), 5)
        self.assertLess(elapsed, 20.0, f"planning one region took {elapsed:.1f}s")


if __name__ == "__main__":
    unittest.main()
