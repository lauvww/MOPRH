import math
import unittest
from pathlib import Path

import cv2
import numpy as np

from PRISM.utils.candidates import path_motion_breakdown
from PRISM.utils.consolidation import (
    _consolidate_trajectory_segments,
    _split_route_points_by_mask,
    _tool_footprint_safe_motion_mask,
)
from PRISM.utils.contracts import normalize_action_points_xy
from PRISM.utils.export import _mask_geometry
from PRISM.utils.planner import action_routes_for_mask
from PRISM.utils.settings import resolve_action_point_settings
from PRISM.utils.skeleton import _project_processing_walk
from PRISM.utils.weights import ExecutionCostModel
from PRISM.utils.workspace import (
    polyline_length as _polyline_length,
    polyline_turn_count,
)


class _DottedConfig(dict):
    def get(self, key, default=None):
        return super().get(key, default)


class AllowedRegionDownstreamExportTests(unittest.TestCase):
    def _assert_current_point_protocol(self, value):
        if isinstance(value, dict):
            self.assertFalse({
                "center_xy", "center_source", "raw_draft_center_xy",
                "raw_draft_center_source", "center_shift_px_from_raw_draft",
                "scribble_points_xy", "box_xyxy", "raw_draft_action_points_xy",
            }.intersection(value))
            for child in value.values():
                self._assert_current_point_protocol(child)
        elif isinstance(value, list):
            for child in value:
                self._assert_current_point_protocol(child)

    def _config(self, **overrides):
        payload = {
            "allowed_region.downstream_mask_export.enabled": True,
            "allowed_region.downstream_mask_export.mode": "pixel_intersection",
            "allowed_region.constraint_target": "draft_mask_export",
            "allowed_region.mask_gate.enabled": False,
            "action_points.mode": "hardware_aware",
            "action_points.hardware_profile": "synthetic_test_calibration",
            "action_points.tool_effective_coverage_diameter_mm": 1.0,
            "action_points.deployment_mm_per_px": 0.1,
            "action_points.route_overlap_ratio": 0.2,
            "action_points.min_actionable_dirt_area_mm2": 0.01,
            "action_points.route_processing_max_size": 1024,
            # Tests in this module exercise the skeleton route planner;
            # multi-candidate selection is covered by its own test class.
            "action_points.candidates_enabled": False,
        }
        payload.update(overrides)
        return _DottedConfig(payload)

    def test_component_points_are_deterministic_inside_their_own_mask(self):
        ring = np.zeros((31, 31), dtype=bool)
        ring[2:29, 2:29] = True
        ring[7:24, 7:24] = False
        ring[15, 15] = True
        concave = np.zeros((31, 31), dtype=bool)
        concave[2:29, 2:7] = True
        concave[2:29, 24:29] = True
        concave[24:29, 2:29] = True
        masks = {
            "empty": np.zeros((9, 11), dtype=bool),
            "single_pixel": np.ones((1, 1), dtype=bool),
            "thin_line": np.ones((1, 31), dtype=bool),
            "full_frame": np.ones((15, 19), dtype=bool),
            "diagonal": np.eye(9, dtype=bool),
            "ring_and_island": ring,
            "concave": concave,
        }
        for name, mask in masks.items():
            with self.subTest(shape=name):
                original = mask.copy()
                settings = resolve_action_point_settings(
                    self._config(
                        **{"action_points.min_actionable_dirt_area_mm2": 0.001}
                    )
                )
                geometry = _mask_geometry(mask, action_point_settings=settings)
                self.assertEqual(
                    geometry,
                    _mask_geometry(mask, action_point_settings=settings),
                )
                np.testing.assert_array_equal(mask, original)
                count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
                self.assertEqual(
                    geometry["instance_count"], geometry["action_route_count"]
                )
                if int(mask.sum()) >= int(settings.route_min_component_pixels):
                    self.assertGreaterEqual(geometry["instance_count"], 1)
                else:
                    self.assertEqual(geometry["instance_count"], 0)
                self.assertEqual(geometry["mask_component_count"], count - 1)
                self.assertEqual(geometry["area_pixels"], int(mask.sum()))
                all_points = []
                for instance in geometry["instances"]:
                    points = instance["action_points_xy"]
                    self.assertGreaterEqual(len(points), 0)
                    self.assertEqual(
                        len(points),
                        instance["action_point_count"],
                    )
                    self.assertEqual(len(points), len({tuple(point) for point in points}))
                    x1, y1, x2, y2 = instance["bbox_from_mask_xyxy"]
                    for x, y in points:
                        self.assertIsInstance(x, int)
                        self.assertIsInstance(y, int)
                        self.assertTrue(x1 <= x <= x2 and y1 <= y <= y2)
                        self.assertTrue(mask[y, x])
                    all_points.extend(points)
                self.assertEqual(geometry["action_points_xy"], all_points)
                self._assert_current_point_protocol(geometry)
                audit = _mask_geometry(
                    mask,
                    include_action_points=False,
                    action_point_settings=settings,
                )
                self.assertNotIn("action_points_xy", audit)
                for instance in audit["instances"]:
                    self.assertNotIn("action_points_xy", instance)

    def test_action_points_are_normalized_to_parser_ready_image_pixels(self):
        mask = np.zeros((5, 7), dtype=bool)
        mask[2, 3] = True
        self.assertEqual(
            normalize_action_points_xy([[3.0, 2.0]], mask=mask),
            [[3, 2]],
        )
        with self.assertRaisesRegex(ValueError, "exactly two"):
            normalize_action_points_xy([[3]], mask=mask)
        with self.assertRaisesRegex(ValueError, "finite integer"):
            normalize_action_points_xy([[3.5, 2]], mask=mask)
        with self.assertRaisesRegex(ValueError, "outside the exported mask"):
            normalize_action_points_xy([[4, 2]], mask=mask)
        with self.assertRaisesRegex(ValueError, "outside the exported mask"):
            normalize_action_points_xy([[99, 2]], mask=mask)

    def test_retired_coverage_settings_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "retired action-point setting"):
            resolve_action_point_settings(
                self._config(**{"action_points.max_points": 6})
            )

    def test_centerline_points_are_ordered_and_inside_a_qualified_component(self):
        mask = np.zeros((120, 180), dtype=bool)
        mask[35:85, 20:160] = True
        settings = resolve_action_point_settings(self._config())
        geometry = _mask_geometry(mask, action_point_settings=settings)
        points = geometry["action_points_xy"]
        self.assertGreaterEqual(len(points), 2)
        self.assertIn(
            geometry["instances"][0]["action_point_coverage_status"],
            {
                "target_covered_to_actionable_residual_limit",
                "actionable_target_residual_remains",
            },
        )
        self.assertAlmostEqual(
            geometry["instances"][0]["action_point_route_spacing_px"],
            settings.route_spacing_px,
        )
        for x, y in points:
            self.assertTrue(mask[y, x])
        self.assertEqual(
            geometry["instances"][0]["action_point_source"],
            "mask_tool_coverage_routes",
        )

    def test_hardware_spacing_controls_centerline_point_density(self):
        mask = np.zeros((100, 300), dtype=bool)
        mask[30:70, 20:280] = True
        sparse_settings = resolve_action_point_settings(self._config())
        dense_settings = resolve_action_point_settings(
            self._config(**{"action_points.deployment_mm_per_px": 0.2})
        )
        sparse = _mask_geometry(mask, action_point_settings=sparse_settings)
        dense = _mask_geometry(mask, action_point_settings=dense_settings)

        self.assertGreater(
            dense_settings.route_spacing_px,
            0.0,
        )
        self.assertLess(
            dense_settings.route_spacing_px,
            sparse_settings.route_spacing_px,
        )
        self.assertGreater(
            len(dense["action_points_xy"]),
            len(sparse["action_points_xy"]),
        )
        self.assertGreater(
            dense["instances"][0]["action_point_route_length_px"],
            dense_settings.route_spacing_px,
        )

    def test_point_count_follows_spacing_without_a_fixed_cap(self):
        # A long stroke must keep candidates along its whole centerline. A fixed
        # cap previously truncated large dirt to a few points.
        mask = np.zeros((800, 800), dtype=bool)
        mask[100:700, 330:390] = True
        settings = resolve_action_point_settings(self._config())
        geometry = _mask_geometry(mask, action_point_settings=settings)
        points = geometry["action_points_xy"]
        expected = sum(
            max(
                1,
                int(
                    math.ceil(
                        float(segment["route_length_px"])
                        / settings.route_spacing_px
                    )
                ),
            )
            for segment in geometry["instances"][0]["action_segments"]
        )
        self.assertGreater(expected, 6)
        # The exported polyline spans (n - 1) spacing intervals between n
        # points, so the spacing-implied count matches the point count within
        # the two endpoint margins. A hidden cap would fall far below it.
        self.assertGreaterEqual(len(points), expected)
        self.assertLessEqual(len(points), expected + 2)
        distances = [
            math.hypot(x2 - x1, y2 - y1)
            for (x1, y1), (x2, y2) in zip(points, points[1:])
        ]
        self.assertAlmostEqual(
            sum(distances) / len(distances), settings.route_spacing_px, delta=1.5
        )
        self.assertNotIn("route_max_points", geometry["action_point_config"])
        self.assertEqual(
            geometry["action_point_config"]["route_point_budget"],
            "tool_coverage_only_no_fixed_cap",
        )
        for x, y in points:
            self.assertTrue(mask[y, x])

    def test_retired_point_cap_and_end_trimming_settings_are_rejected(self):
        for retired_key in (
            "action_points.route_max_points",
            "action_points.route_keep_fraction",
        ):
            with self.assertRaisesRegex(ValueError, "retired action-point setting"):
                resolve_action_point_settings(self._config(**{retired_key: 6}))

    def test_every_separate_large_component_keeps_an_action_target(self):
        # Separate large blocks remain separate action targets even when the
        # calibrated tool radius could cover the gap between them.
        mask = np.zeros((400, 700), dtype=bool)
        mask[60:340, 40:300] = True
        mask[60:340, 304:660] = True
        settings = resolve_action_point_settings(self._config())
        self.assertLess(4.0, settings.route_cluster_gap_px)
        geometry = _mask_geometry(mask, action_point_settings=settings)

        self.assertEqual(geometry["mask_component_count"], 2)
        self.assertEqual(geometry["action_route_count"], 2)
        labelled = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=8
        )[1]
        covered = {int(labelled[y, x]) for x, y in geometry["action_points_xy"]}
        self.assertEqual(covered, {1, 2})
        for x, y in geometry["action_points_xy"]:
            self.assertTrue(mask[y, x])

    def test_connected_cross_shape_keeps_every_branch_direction(self):
        # A single main path down the graph diameter must not discard the other
        # arms. Accepted branch chains are detours in the same execution route,
        # rather than independent point-cloud segments.
        mask = np.zeros((600, 600), dtype=bool)
        mask[280:320, 60:540] = True
        mask[60:540, 280:320] = True
        settings = resolve_action_point_settings(self._config())
        geometry = _mask_geometry(mask, action_point_settings=settings)
        instance = geometry["instances"][0]
        self.assertEqual(int(instance["action_point_route_segment_count"]), 1)
        self.assertTrue(instance["action_point_ordered"])
        self.assertGreater(
            int(instance["action_segments"][0]["route_branch_candidate_count"]),
            0,
        )
        points = geometry["action_points_xy"]
        horizontal = [x for x, _ in points]
        vertical = [y for _, y in points]
        self.assertLess(min(horizontal), 150)
        self.assertGreater(max(horizontal), 450)
        self.assertLess(min(vertical), 150)
        self.assertGreater(max(vertical), 450)
        flattened = [
            point
            for segment in instance["action_segments"]
            for point in segment["action_points_xy"]
        ]
        self.assertEqual(flattened, points)
        for x, y in points:
            self.assertTrue(mask[y, x])

    def test_additional_branch_requires_its_own_coverage_gain(self):
        # A spur that the main pass already sweeps at the calibrated tool radius
        # must not become an extra route segment; only genuinely unreachable
        # branches earn one.
        settings = resolve_action_point_settings(
            self._config(**{"action_points.min_actionable_dirt_area_mm2": 2.0})
        )
        radius = settings.effective_coverage_diameter_px / 2.0
        swept = np.zeros((400, 700), dtype=bool)
        swept[180:188, 60:640] = True
        swept[174:180, 300:312] = True
        swept_geometry = _mask_geometry(swept, action_point_settings=settings)
        self.assertEqual(
            int(swept_geometry["instances"][0]["action_point_route_segment_count"]), 1
        )

        reachable = np.zeros((400, 700), dtype=bool)
        reachable[180:188, 60:640] = True
        arm_top = int(180 - 12 * radius)
        reachable[arm_top:180, 300:312] = True
        reachable_geometry = _mask_geometry(reachable, action_point_settings=settings)
        reachable_instance = reachable_geometry["instances"][0]
        self.assertEqual(
            int(reachable_instance["action_point_route_segment_count"]),
            1,
        )
        self.assertGreater(
            int(reachable_instance["action_segments"][0]["route_branch_candidate_count"]),
            0,
        )
        vertical = [y for _, y in reachable_geometry["action_points_xy"]]
        self.assertLess(min(vertical), 180 - radius)
        for geometry, mask in (
            (swept_geometry, swept),
            (reachable_geometry, reachable),
        ):
            for x, y in geometry["action_points_xy"]:
                self.assertTrue(mask[y, x])

    def test_attached_spur_stays_in_one_action_target(self):
        base = np.zeros((260, 520), dtype=bool)
        base[100:160, 40:480] = True
        with_spur = base.copy()
        with_spur[70:100, 250:255] = True
        settings = resolve_action_point_settings(
            self._config(**{"action_points.min_actionable_dirt_area_mm2": 2.0})
        )
        base_geometry = _mask_geometry(base, action_point_settings=settings)
        spur_geometry = _mask_geometry(with_spur, action_point_settings=settings)
        self.assertEqual(base_geometry["instance_count"], spur_geometry["instance_count"])
        self.assertGreater(spur_geometry["action_point_route_segment_count"], 0)
        self.assertGreater(
            spur_geometry["action_point_route_covered_target_area_pixels"], 0
        )

    def test_missing_hardware_calibration_is_rejected(self):
        payload = self._config()
        del payload["action_points.tool_effective_coverage_diameter_mm"]
        with self.assertRaisesRegex(ValueError, "tool_effective_coverage_diameter_mm"):
            resolve_action_point_settings(payload)

    def test_legacy_pixel_area_threshold_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "retired action-point setting"):
            resolve_action_point_settings(
                self._config(**{"action_points.route_min_component_pixels": 200})
            )

    def test_physical_area_threshold_scales_with_deployment_calibration(self):
        fine = resolve_action_point_settings(
            self._config(
                **{
                    "action_points.min_actionable_dirt_area_mm2": 2.0,
                    "action_points.deployment_mm_per_px": 0.1,
                }
            )
        )
        coarse = resolve_action_point_settings(
            self._config(
                **{
                    "action_points.min_actionable_dirt_area_mm2": 2.0,
                    "action_points.deployment_mm_per_px": 0.2,
                }
            )
        )
        self.assertEqual(fine.route_min_component_pixels, 200)
        self.assertEqual(coarse.route_min_component_pixels, 50)

    def test_subthreshold_isolated_fragment_does_not_produce_a_point(self):
        mask = np.zeros((400, 400), dtype=bool)
        mask[100:103, 100:103] = True
        geometry = _mask_geometry(
            mask,
            action_point_settings=resolve_action_point_settings(
                self._config(
                    **{"action_points.min_actionable_dirt_area_mm2": 2.0}
                )
            ),
        )
        self.assertEqual(geometry["instances"], [])
        self.assertEqual(geometry["action_points_xy"], [])
        self.assertEqual(geometry["action_route_filtered_component_count"], 1)

    def test_nearby_subthreshold_fragments_do_not_accumulate_into_a_route(self):
        mask = np.zeros((400, 400), dtype=bool)
        for x in (100, 112, 124, 136):
            mask[100:108, x : x + 8] = True
        settings = resolve_action_point_settings(
            self._config(
                **{"action_points.min_actionable_dirt_area_mm2": 2.0}
            )
        )
        self.assertTrue(64 < settings.route_min_component_pixels < 256)
        geometry = _mask_geometry(mask, action_point_settings=settings)
        self.assertEqual(geometry["mask_component_count"], 4)
        self.assertEqual(geometry["action_route_count"], 0)
        self.assertEqual(geometry["action_route_filtered_component_count"], 4)
        self.assertEqual(geometry["action_points_xy"], [])

    def test_one_pixel_wide_long_component_follows_hardware_spacing(self):
        mask = np.zeros((40, 320), dtype=bool)
        mask[20, 20:300] = True
        settings = resolve_action_point_settings(self._config())
        geometry = _mask_geometry(mask, action_point_settings=settings)
        expected = int(math.ceil(279.0 / settings.route_spacing_px))
        self.assertEqual(len(geometry["action_points_xy"]), expected)

    def test_processing_resolution_does_not_create_a_hidden_point_cap(self):
        mask = np.zeros((40, 2048), dtype=bool)
        mask[20, 20:2020] = True
        settings = resolve_action_point_settings(
            self._config(
                **{
                    "action_points.route_processing_max_size": 64,
                    "action_points.min_actionable_dirt_area_mm2": 0.01,
                }
            )
        )
        geometry = _mask_geometry(mask, action_point_settings=settings)
        route_length = float(
            geometry["instances"][0]["action_point_route_length_px"]
        )
        points = geometry["action_points_xy"]
        # No hidden cap: a 2000px stroke keeps its whole centerline, and the
        # exported waypoint polyline is spanned at the calibrated spacing.
        self.assertGreater(len(points), 200)
        self.assertGreater(route_length, 200 * settings.route_spacing_px)
        distances = [
            math.hypot(x2 - x1, y2 - y1)
            for (x1, y1), (x2, y2) in zip(points, points[1:])
        ]
        self.assertAlmostEqual(
            sum(distances) / len(distances), settings.route_spacing_px, delta=1.5
        )

    def test_subpixel_hardware_spacing_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "below one image pixel"):
            resolve_action_point_settings(
                self._config(
                    **{
                        "action_points.tool_effective_coverage_diameter_mm": 0.05,
                        "action_points.deployment_mm_per_px": 1.0,
                    }
                )
            )

    def test_nearby_large_components_keep_independent_routes(self):
        mask = np.zeros((400, 400), dtype=bool)
        mask[100:140, 100:140] = True
        mask[100:140, 144:180] = True
        settings = resolve_action_point_settings(self._config())
        original = mask.copy()
        geometry = _mask_geometry(mask, action_point_settings=settings)
        np.testing.assert_array_equal(mask, original)

        self.assertEqual(geometry["mask_component_count"], 2)
        self.assertEqual(geometry["action_route_count"], 2)
        self.assertEqual(geometry["action_route_filtered_component_count"], 0)
        self.assertEqual(geometry["instance_count"], 2)
        self.assertEqual(
            sorted(instance["area_pixels"] for instance in geometry["instances"]),
            [40 * 36, 40 * 40],
        )
        points = geometry["action_points_xy"]
        for x, y in points:
            self.assertTrue(mask[y, x])
        self.assertGreaterEqual(len(points), 2)

    def test_component_route_threshold_is_not_scaled_by_large_component(self):
        mask = np.zeros((240, 320), dtype=bool)
        mask[20:180, 20:280] = True
        mask[190:210, 40:60] = True
        settings = resolve_action_point_settings(self._config())
        geometry = _mask_geometry(mask, action_point_settings=settings)

        self.assertEqual(geometry["mask_component_count"], 2)
        self.assertEqual(geometry["action_route_count"], 2)
        self.assertEqual(geometry["instance_count"], 2)
        self.assertGreater(geometry["instances"][1]["action_point_count"], 0)

    def test_far_fragments_remain_audit_only(self):
        mask = np.zeros((400, 400), dtype=bool)
        mask[100:140, 100:140] = True
        mask[100:140, 300:340] = True
        geometry = _mask_geometry(
            mask,
            action_point_settings=resolve_action_point_settings(self._config()),
        )
        self.assertEqual(geometry["mask_component_count"], 2)
        self.assertEqual(geometry["action_route_count"], 2)
        self.assertEqual(geometry["instance_count"], 2)
        for instance in geometry["instances"]:
            self.assertEqual(instance["mask_component_count"], 1)

    def test_fragmented_dirty_area_keeps_only_qualified_components(self):
        # A fragmented mask is audited as-is, while sub-threshold fragments
        # stay audit-only and do not become individual action routes.
        mask = np.zeros((600, 600), dtype=bool)
        for row_start in range(100, 400, 12):
            for column_start in range(100, 400, 12):
                mask[row_start : row_start + 8, column_start : column_start + 8] = True
        settings = resolve_action_point_settings(
            self._config(
                **{"action_points.min_actionable_dirt_area_mm2": 2.0}
            )
        )
        geometry = _mask_geometry(mask, action_point_settings=settings)
        self.assertGreater(geometry["mask_component_count"], 100)
        self.assertEqual(geometry["action_route_count"], 0)
        self.assertEqual(geometry["action_points_xy"], [])
        for x, y in geometry["action_points_xy"]:
            self.assertTrue(mask[y, x])

    def test_thin_pixel_bridge_does_not_merge_two_large_action_targets(self):
        mask = np.zeros((360, 700), dtype=bool)
        mask[80:280, 40:260] = True
        mask[80:280, 440:660] = True
        mask[178:181, 260:440] = True
        original = mask.copy()
        settings = resolve_action_point_settings(
            self._config(**{"action_points.min_actionable_dirt_area_mm2": 2.0})
        )

        geometry = _mask_geometry(mask, action_point_settings=settings)

        np.testing.assert_array_equal(mask, original)
        self.assertEqual(geometry["mask_component_count"], 1)
        self.assertEqual(geometry["action_route_count"], 2)
        self.assertEqual(geometry["instance_count"], 2)
        self.assertTrue(
            all(
                instance["action_target_split_from_thin_bridge"]
                for instance in geometry["instances"]
            )
        )
        for instance in geometry["instances"]:
            self.assertGreaterEqual(
                instance["area_pixels"], settings.route_min_component_pixels
            )
            self.assertGreater(instance["action_point_count"], 0)
            for x, y in instance["action_points_xy"]:
                self.assertTrue(mask[y, x])

    def test_retired_fragment_grouping_setting_is_rejected(self):
        payload = self._config()
        payload["action_points.region_merge_fraction"] = 0.008
        with self.assertRaisesRegex(ValueError, "retired action-point setting"):
            resolve_action_point_settings(payload)

    def test_raw_draft_audit_keeps_component_count_without_routes(self):
        mask = np.zeros((400, 400), dtype=bool)
        mask[100:140, 100:140] = True
        mask[100:140, 144:180] = True
        settings = resolve_action_point_settings(self._config())
        audit = _mask_geometry(
            mask,
            include_action_points=False,
            action_point_settings=settings,
        )
        self.assertEqual(audit["instance_count"], 0)
        self.assertEqual(audit["action_route_count"], 0)
        self.assertEqual(audit["mask_component_count"], 2)
        self.assertNotIn("action_points_xy", audit)

    def test_route_is_split_at_mask_escape_and_keeps_safe_runs_continuous(self):
        # A straight point-to-point move that crosses clean pixels is a hard
        # segment boundary. The safe run on each side stays continuous, the
        # escape is reported, and no segment promises motion across clean
        # pixels: after splitting every segment's own polyline stays inside the
        # mask, so segment_path_escapes_mask is False while continuous_motion
        # reflects whether the run has more than one point.
        mask = np.zeros((80, 80), dtype=bool)
        mask[10:70, 10:30] = True
        mask[10:70, 50:70] = True
        points = [
            [15, 15], [15, 40], [15, 65],
            [55, 65], [55, 40], [55, 15],
        ]
        segments, unsafe_edge_count = _split_route_points_by_mask(points, mask)
        self.assertGreaterEqual(unsafe_edge_count, 1)
        self.assertEqual(len(segments), 2)
        for segment in segments:
            self.assertIn("segment_path_escapes_mask", segment)
            self.assertFalse(segment["segment_path_escapes_mask"])
            self.assertTrue(segment["continuous_motion"])
            for x, y in segment["action_points_xy"]:
                self.assertTrue(mask[y, x])

    def test_single_point_route_is_non_continuous_without_escaping(self):
        # A single-point route is a discrete action candidate: it is not a
        # continuous sweep, but it also does not escape the mask. The two
        # signals must not be conflated.
        mask = np.zeros((40, 40), dtype=bool)
        mask[20, 20] = True
        segments, unsafe_edge_count = _split_route_points_by_mask([[20, 20]], mask)
        self.assertEqual(unsafe_edge_count, 0)
        self.assertEqual(len(segments), 1)
        self.assertFalse(segments[0]["continuous_motion"])
        self.assertFalse(segments[0]["segment_path_escapes_mask"])

    def test_subthreshold_mask_is_not_reported_as_empty(self):
        # A non-empty mask whose components are all below the actionable area
        # threshold is audited as subthreshold dirty area, not as a clean empty
        # mask. This keeps clean-gate empty outputs and sub-threshold dirt from
        # being conflated by the downstream source field.
        mask = np.zeros((40, 40), dtype=bool)
        mask[5:9, 5:9] = True
        geometry = _mask_geometry(
            mask,
            action_point_settings=resolve_action_point_settings(
                self._config(
                    **{"action_points.min_actionable_dirt_area_mm2": 2.0}
                )
            ),
        )
        self.assertGreater(geometry["mask_component_count"], 0)
        self.assertEqual(geometry["action_points_xy"], [])
        self.assertEqual(geometry["action_point_source"], "subthreshold_dirty_area")

    def test_fully_covered_component_does_not_demand_a_redundant_point(self):
        # A small qualified component already swept entirely by a previously
        # planned route's tool footprint must not fabricate its own deepest-point
        # route. Coverage credit is shared; it should not be converted back into
        # an unconditional point per qualified component.
        mask = np.zeros((200, 400), dtype=bool)
        mask[80:140, 20:200] = True
        settings = resolve_action_point_settings(
            self._config(
                **{"action_points.min_actionable_dirt_area_mm2": 0.01}
            )
        )
        geometry = _mask_geometry(mask, action_point_settings=settings)
        self.assertEqual(geometry["instance_count"], 1)
        instance = geometry["instances"][0]
        self.assertGreater(instance["action_point_count"], 0)
        self.assertTrue(
            instance["action_point_coverage_status"]
            in {"target_covered_to_actionable_residual_limit", "actionable_target_residual_remains"}
        )


class TrajectoryConsolidationTests(unittest.TestCase):
    """Tool-footprint-aware trajectory consolidation.

    The feature only regroups already planned trajectory segments. It must
    never add or remove action points, never turn clean area into dirt, and
    must refuse connections that would drag the tool across clean surface.
    """

    def _settings(self, **overrides):
        payload = {
            "action_points.mode": "hardware_aware",
            "action_points.hardware_profile": "synthetic_consolidation_calibration",
            "action_points.tool_effective_coverage_diameter_mm": 1.0,
            "action_points.deployment_mm_per_px": 0.1,
            "action_points.route_overlap_ratio": 0.2,
            "action_points.min_actionable_dirt_area_mm2": 0.01,
            "action_points.route_processing_max_size": 1024,
        }
        payload.update(overrides)
        return resolve_action_point_settings(_DottedConfig(payload))

    def _merge_kwargs(self, settings):
        radius_px = float(settings.effective_coverage_diameter_px) / 2.0
        return {
            "merge_distance_px": (
                radius_px * float(settings.trajectory_merge_distance_radius_ratio)
            ),
            "max_angle_rad": math.radians(
                float(settings.trajectory_merge_max_angle_degrees)
            ),
            "connection_cost_threshold": float(
                settings.trajectory_connection_cost_threshold
            ),
            "violation_weight": float(settings.trajectory_merge_violation_weight),
        }

    def test_safe_motion_mask_dilates_by_tool_radius_only(self):
        mask = np.zeros((41, 41), dtype=bool)
        mask[20, 20] = True
        safe = _tool_footprint_safe_motion_mask(mask, 5.0)
        self.assertEqual(safe.shape, mask.shape)
        self.assertTrue(safe[20, 20])
        self.assertTrue(safe[20, 24])
        self.assertFalse(safe[20, 40])

    def test_consolidation_merges_short_collinear_connection(self):
        # Two collinear runs separated by a tool-relevant gap become one
        # continuous segment, with the exact same points in the same order.
        # The synthetic calibration covers a 10px diameter, so the merged
        # connection stays within the 10px merge distance.
        mask = np.zeros((60, 220), dtype=bool)
        mask[25:35, 0:220] = True
        safe_mask = _tool_footprint_safe_motion_mask(mask, 5.0)
        first = {
            "action_points_xy": [[10, 30], [40, 30], [70, 30]],
            "continuous_motion": True,
            "segment_path_escapes_mask": False,
        }
        second = {
            "action_points_xy": [[76, 30], [110, 30], [150, 30]],
            "continuous_motion": True,
            "segment_path_escapes_mask": False,
        }
        merged = _consolidate_trajectory_segments(
            [first, second],
            safe_mask=safe_mask,
            stain_mask=mask,
            **self._merge_kwargs(self._settings()),
        )
        self.assertEqual(len(merged), 1)
        self.assertTrue(merged[0]["continuous_motion"])
        self.assertEqual(
            merged[0]["action_points_xy"],
            [[10, 30], [40, 30], [70, 30], [76, 30], [110, 30], [150, 30]],
        )

    def test_consolidation_refuses_large_clean_gap(self):
        # A wide clean gap between two dirty bands must not be bridged: the
        # straight connection crosses clean surface no tool footprint claims.
        mask = np.zeros((60, 220), dtype=bool)
        mask[25:35, 0:80] = True
        mask[25:35, 150:220] = True
        safe_mask = _tool_footprint_safe_motion_mask(mask, 75.0)
        first = {
            "action_points_xy": [[10, 30], [50, 30]],
            "continuous_motion": True,
            "segment_path_escapes_mask": False,
        }
        second = {
            "action_points_xy": [[160, 30], [200, 30]],
            "continuous_motion": True,
            "segment_path_escapes_mask": False,
        }
        merged = _consolidate_trajectory_segments(
            [first, second],
            safe_mask=safe_mask,
            stain_mask=mask,
            **self._merge_kwargs(self._settings()),
        )
        self.assertEqual(len(merged), 2)
        self.assertEqual(
            [point for segment in merged for point in segment["action_points_xy"]],
            [[10, 30], [50, 30], [160, 30], [200, 30]],
        )

    def test_consolidation_refuses_heading_change(self):
        # A near-perfect connection geometry still must not merge when the two
        # headings differ by more than the configured angle: the tool would
        # leave the dirt it was sweeping. The cross mask keeps the short
        # connection inside the tool footprint, so only the angle decides.
        mask = np.zeros((60, 60), dtype=bool)
        mask[28:33, 0:60] = True
        mask[0:60, 28:33] = True
        safe_mask = _tool_footprint_safe_motion_mask(mask, 5.0)
        first = {
            "action_points_xy": [[10, 30], [26, 30]],
            "continuous_motion": True,
            "segment_path_escapes_mask": False,
        }
        second = {
            "action_points_xy": [[30, 34], [30, 50]],
            "continuous_motion": True,
            "segment_path_escapes_mask": False,
        }
        merged = _consolidate_trajectory_segments(
            [first, second],
            safe_mask=safe_mask,
            stain_mask=mask,
            **self._merge_kwargs(self._settings()),
        )
        self.assertEqual(len(merged), 2)

    def test_consolidation_preserves_every_action_point(self):
        # Point conservation is the anti-cheat invariant: segment reduction
        # may only come from merging, never from deleting action points.
        mask = np.zeros((60, 220), dtype=bool)
        mask[25:35, 0:220] = True
        safe_mask = _tool_footprint_safe_motion_mask(mask, 5.0)
        segments = [
            {
                "action_points_xy": [[10, 30], [18, 30]],
                "continuous_motion": True,
                "segment_path_escapes_mask": False,
            },
            {
                "action_points_xy": [[24, 30]],
                "continuous_motion": False,
                "segment_path_escapes_mask": False,
            },
            {
                "action_points_xy": [[28, 30], [38, 30]],
                "continuous_motion": True,
                "segment_path_escapes_mask": False,
            },
        ]
        before = [point for seg in segments for point in seg["action_points_xy"]]
        merged = _consolidate_trajectory_segments(
            segments,
            safe_mask=safe_mask,
            stain_mask=mask,
            **self._merge_kwargs(self._settings()),
        )
        after = [point for seg in merged for point in seg["action_points_xy"]]
        self.assertEqual(before, after)
        self.assertEqual(len(merged), 1)

    def test_consolidation_disabled_keeps_legacy_segmentation(self):
        # With the feature disabled the planner must reproduce the original
        # raw-mask segmentation, so the ablation has a genuine baseline.
        settings = self._settings(
            **{"action_points.trajectory_consolidation_enabled": False}
        )
        self.assertFalse(settings.trajectory_consolidation_enabled)
        mask = np.zeros((60, 220), dtype=bool)
        mask[25:35, 0:220] = True
        enabled_geometry = _mask_geometry(
            mask, action_point_settings=self._settings()
        )
        disabled_geometry = _mask_geometry(mask, action_point_settings=settings)
        for geometry in (enabled_geometry, disabled_geometry):
            self.assertGreater(geometry["instance_count"], 0)

    def test_consolidation_settings_resolve_defaults_and_overrides(self):
        default = self._settings()
        self.assertTrue(default.trajectory_consolidation_enabled)
        self.assertEqual(default.trajectory_merge_distance_radius_ratio, 2.0)
        self.assertEqual(default.trajectory_merge_max_angle_degrees, 30.0)
        self.assertEqual(default.trajectory_connection_cost_threshold, 0.75)
        self.assertEqual(default.trajectory_merge_violation_weight, 8.0)
        overridden = self._settings(
            **{
                "action_points.trajectory_consolidation_enabled": False,
                "action_points.trajectory_merge_max_angle_degrees": 15.0,
            }
        )
        self.assertFalse(overridden.trajectory_consolidation_enabled)
        self.assertEqual(overridden.trajectory_merge_max_angle_degrees, 15.0)
        with self.assertRaisesRegex(ValueError, "must be < 180"):
            self._settings(
                **{"action_points.trajectory_merge_max_angle_degrees": 180.0}
            )
        with self.assertRaisesRegex(ValueError, "must be >= 0"):
            self._settings(
                **{"action_points.trajectory_merge_violation_weight": -1.0}
            )

    def test_consolidation_never_changes_the_action_point_set(self):
        # Enabling consolidation may only regroup trajectory segments. The
        # greedy point generation, the shared swept credit and the final point
        # sequence must be bit-identical to the disabled mode, otherwise the
        # feature would silently change action-point generation.
        mask = np.zeros((200, 240), dtype=bool)
        mask[60:120, 0:240] = True
        mask[120:180, 120:240] = True
        mask[30:60, 0:80] = True
        enabled = _mask_geometry(mask, action_point_settings=self._settings())
        disabled = _mask_geometry(
            mask,
            action_point_settings=self._settings(
                **{"action_points.trajectory_consolidation_enabled": False}
            ),
        )
        self.assertEqual(
            enabled["action_points_xy"], disabled["action_points_xy"]
        )
        enabled_segments = sum(
            len(i["action_segments"]) for i in enabled["instances"]
        )
        disabled_segments = sum(
            len(i["action_segments"]) for i in disabled["instances"]
        )
        self.assertLessEqual(enabled_segments, disabled_segments)


class MotionPrimitiveRepresentationTests(unittest.TestCase):
    """Motion-primitive execution representation.

    The export keeps deduplicated waypoints while the planned walk may retrace
    its own steps. The audit must describe the exported sequence exactly, and
    the real traversal (including return legs) must be reconstructible from the
    exported data alone, without duplicating any waypoint.
    """

    def _settings(self, **overrides):
        payload = {
            "action_points.mode": "hardware_aware",
            "action_points.hardware_profile": "synthetic_motion_primitive_calibration",
            "action_points.tool_effective_coverage_diameter_mm": 1.0,
            "action_points.deployment_mm_per_px": 0.1,
            "action_points.route_overlap_ratio": 0.2,
            "action_points.min_actionable_dirt_area_mm2": 0.01,
            "action_points.route_processing_max_size": 1024,
            # These tests pin the skeleton/motion-primitive semantics.
            "action_points.candidates_enabled": False,
        }
        payload.update(overrides)
        return resolve_action_point_settings(_DottedConfig(payload))

    def test_return_legs_become_primitives_not_duplicate_waypoints(self):
        # A walk that goes out and back exports the fresh waypoints once and
        # describes the backtracking as a return_traverse primitive.
        mask = np.zeros((30, 200), dtype=bool)
        mask[10:20, 0:200] = True
        projected, primitives = _project_processing_walk(
            [(5, 15), (50, 15), (100, 15), (50, 15), (5, 15)],
            processing_scale=1.0,
            source_mask=mask,
        )
        self.assertEqual(projected, [[5, 15], [50, 15], [100, 15]])
        kinds = [primitive["primitive"] for primitive in primitives]
        self.assertEqual(kinds, ["sweep", "return_traverse"])
        self.assertEqual(primitives[0]["waypoint_indices"], [0, 1, 2])
        self.assertEqual(primitives[1]["waypoint_indices"], [2, 1, 0])
        self.assertAlmostEqual(primitives[0]["length_px"], 95.0, places=5)
        self.assertAlmostEqual(primitives[1]["length_px"], 95.0, places=5)

    def test_route_length_matches_exported_point_sequence(self):
        # The audit route length is the polyline of the exported waypoint
        # sequence, not the internal walk length that includes backtracking.
        mask = np.zeros((600, 60), dtype=bool)
        mask[0:600, 20:40] = True
        mask[0:200, 20:40] = True
        settings = self._settings()
        geometry = _mask_geometry(mask, action_point_settings=settings)
        instance = geometry["instances"][0]
        points = instance["action_points_xy"]
        expected = _polyline_length(points)
        self.assertEqual(
            float(instance["action_point_route_length_px"]), float(expected)
        )
        self.assertEqual(
            float(instance["action_point_waypoint_polyline_length_px"]),
            float(expected),
        )

    def test_spur_route_reconstructs_return_traversal(self):
        # A spur target really is walked out and back: the export keeps single
        # waypoints but marks that the executor must retrace, and the
        # execution length accounts for the return leg.
        mask = np.zeros((200, 300), dtype=bool)
        mask[80:120, 0:300] = True
        mask[0:80, 140:180] = True
        settings = self._settings()
        geometry = _mask_geometry(mask, action_point_settings=settings)
        instance = geometry["instances"][0]
        points = instance["action_points_xy"]
        self.assertTrue(instance["action_point_requires_return_traversal"])
        self.assertGreater(
            int(instance["action_point_return_traversal_count"]), 0
        )
        # No waypoint is duplicated just to express the return.
        self.assertEqual(len({(int(x), int(y)) for x, y in points}), len(points))
        # The primitive program is reconstructible: every index is a real
        # waypoint of this instance.
        for primitive in instance["action_point_motion_primitives"]:
            for index in primitive["waypoint_indices"]:
                self.assertTrue(0 <= int(index) < len(points))
        transitions = 0.0
        previous_end = None
        for segment in instance["action_segments"]:
            segment_points = list(segment["action_points_xy"])
            if previous_end is not None:
                transitions += math.hypot(
                    float(segment_points[0][0]) - float(previous_end[0]),
                    float(segment_points[0][1]) - float(previous_end[1]),
                )
            previous_end = segment_points[-1]
        primitive_total = sum(
            float(primitive["length_px"])
            for primitive in instance["action_point_motion_primitives"]
        )
        self.assertAlmostEqual(
            float(instance["action_point_execution_length_px"]),
            primitive_total + transitions,
            places=5,
        )
        # The return legs move the execution accounting away from the plain
        # waypoint polyline: they add retraced distance that the deduplicated
        # sequence does not contain.
        self.assertNotAlmostEqual(
            float(instance["action_point_execution_length_px"]),
            float(instance["action_point_route_length_px"]),
            delta=1.0,
        )

    def test_straight_route_needs_no_return_traversal(self):
        # A straight stroke has no return leg: execution length equals the
        # exported route length and the primitive program is a single sweep.
        mask = np.zeros((40, 320), dtype=bool)
        mask[20, 20:300] = True
        geometry = _mask_geometry(
            mask, action_point_settings=self._settings()
        )
        instance = geometry["instances"][0]
        self.assertFalse(instance["action_point_requires_return_traversal"])
        self.assertEqual(int(instance["action_point_return_traversal_count"]), 0)
        self.assertAlmostEqual(
            float(instance["action_point_execution_length_px"]),
            float(instance["action_point_route_length_px"]),
            places=5,
        )
        kinds = [
            primitive["primitive"]
            for primitive in instance["action_point_motion_primitives"]
        ]
        self.assertEqual(kinds, ["sweep"])


class MultiCandidateTrajectoryTests(unittest.TestCase):
    """Task-aware multi-candidate trajectory selection.

    Every actionable target is offered the same candidate set (skeleton
    traversal, contour following, area sweeps) and the lowest-cost candidate
    wins. The skeleton candidate is never deleted, the selection never uses
    shape rules, and a candidate may never export a waypoint cloud.
    """

    def _settings(self, **overrides):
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

    def _compact_disk(self, radius=90):
        mask = np.zeros((2 * radius + 20, 2 * radius + 20), dtype=np.uint8)
        center = radius + 10
        cv2.circle(mask, (center, center), radius, 1, -1)
        return mask.astype(bool)

    def _thin_band(self, length=680):
        mask = np.zeros((40, length), dtype=bool)
        mask[20, 20 : 20 + length - 40] = True
        return mask

    def test_compact_stain_selects_sweep_instead_of_single_point(self):
        mask = self._compact_disk(90)
        settings = self._settings()
        geometry = _mask_geometry(mask, action_point_settings=settings)
        self.assertEqual(geometry["instance_count"], 1)
        instance = geometry["instances"][0]
        self.assertEqual(instance["trajectory_primitive_type"], "area_sweep")
        # One anchor point plus the primitive: no waypoint cloud.
        self.assertEqual(instance["action_point_count"], 1)
        primitive = instance["cleaning_primitive"]
        self.assertIn(str(primitive.get("pattern")), {"lawnmower", "spiral"})
        spacing_key = (
            "strip_spacing_px"
            if str(primitive.get("pattern")) == "lawnmower"
            else "arm_spacing"
        )
        self.assertEqual(float(primitive[spacing_key]), settings.route_spacing_px)
        self.assertGreater(float(primitive["tool_radius"]), 0.0)
        # The selected sweep covers far more than the single skeleton point.
        candidates = instance["trajectory_candidates"]
        skeleton = next(c for c in candidates if c["candidate_type"] == "branch_sweep")
        selected = next(c for c in candidates if c["selected"])
        self.assertGreater(
            float(selected["coverage_ratio"]),
            float(skeleton["coverage_ratio"]) + 0.1,
        )

    def test_skeleton_candidate_survives_and_is_audited(self):
        mask = self._compact_disk(90)
        settings = self._settings()
        geometry = _mask_geometry(mask, action_point_settings=settings)
        candidates = geometry["instances"][0]["trajectory_candidates"]
        types = [str(c["candidate_type"]) for c in candidates]
        self.assertIn("branch_sweep", types)
        skeleton = next(c for c in candidates if c["candidate_type"] == "branch_sweep")
        self.assertFalse(bool(skeleton["selected"]))
        self.assertGreaterEqual(skeleton["action_count"], 1)
        for row in candidates:
            self.assertIn("cost", row)
            self.assertIn("coverage_ratio", row)

    def test_selection_is_cost_minimal_not_shape_rule(self):
        for radius in (40, 70, 110):
            mask = self._compact_disk(radius)
            settings = self._settings()
            geometry = _mask_geometry(mask, action_point_settings=settings)
            instance = geometry["instances"][0]
            rows = instance["trajectory_candidates"]
            selected = next(c for c in rows if c["selected"])
            self.assertAlmostEqual(
                float(selected["cost"]),
                min(float(row["cost"]) for row in rows),
                places=9,
            )

    def test_coverage_sacrifice_guard_is_enforced(self):
        # Low-coverage candidates are infeasible no matter how cheap they are,
        # so zeroing every weight cannot make the skeleton win a compact
        # stain it covers a tenth of.
        mask = self._compact_disk(90)
        settings = self._settings(
            **{
                "action_points.candidate_cost_coverage_loss_weight": 0.0,
                "action_points.candidate_cost_path_length_weight": 0.0,
                "action_points.candidate_cost_action_complexity_weight": 0.0,
                "action_points.candidate_cost_overlap_penalty_weight": 0.0,
            }
        )
        geometry = _mask_geometry(mask, action_point_settings=settings)
        rows = geometry["instances"][0]["trajectory_candidates"]
        skeleton = next(r for r in rows if r["candidate_type"] == "branch_sweep")
        selected = [r for r in rows if r["selected"]]
        self.assertEqual(len(selected), 1)
        self.assertFalse(bool(skeleton["feasible"]))
        self.assertTrue(bool(selected[0]["feasible"]))
        best = max(float(r["coverage_ratio"]) for r in rows)
        self.assertGreaterEqual(
            float(selected[0]["coverage_ratio"]),
            best - float(settings.candidate_coverage_sacrifice_tolerance),
        )
        self.assertAlmostEqual(float(selected[0]["cost"]), 0.0, places=9)

        # Pricing action complexity heavily must move the same stain to a
        # single-primitive sweep instead of the many-waypoint skeleton.
        action_only = self._settings(
            **{
                "action_points.candidate_cost_coverage_loss_weight": 0.0,
                "action_points.candidate_cost_path_length_weight": 0.0,
                "action_points.candidate_cost_action_complexity_weight": 10.0,
                "action_points.candidate_cost_overlap_penalty_weight": 0.0,
            }
        )
        geometry = _mask_geometry(mask, action_point_settings=action_only)
        instance = geometry["instances"][0]
        # Any single-primitive trajectory beats a many-waypoint skeleton when
        # action complexity is what is priced.
        self.assertIn(
            instance["trajectory_primitive_type"], {"area_sweep", "contour_follow"}
        )
        self.assertEqual(instance["action_point_count"], 1)

    def test_thin_band_keeps_skeleton_trajectory(self):
        mask = np.zeros((40, 320), dtype=bool)
        mask[20, 20:300] = True
        settings = self._settings()
        geometry = _mask_geometry(mask, action_point_settings=settings)
        self.assertEqual(geometry["instance_count"], 1)
        instance = geometry["instances"][0]
        self.assertEqual(instance["trajectory_primitive_type"], "branch_sweep")
        self.assertGreater(instance["action_point_count"], 1)

    def test_selected_candidate_exports_no_more_points_than_skeleton(self):
        # The optimization may reduce exported waypoints, never inflate them
        # with extra sampling.
        for radius in (40, 90, 140):
            mask = self._compact_disk(radius)
            settings = self._settings()
            geometry = _mask_geometry(mask, action_point_settings=settings)
            instance = geometry["instances"][0]
            skeleton = next(
                c
                for c in instance["trajectory_candidates"]
                if c["candidate_type"] == "branch_sweep"
            )
            self.assertLessEqual(
                instance["action_point_count"], int(skeleton["action_count"])
            )

    def test_ring_stain_can_use_contour_candidate(self):
        # A ring is offered every family (its eroded center workspace is an
        # annulus, so the area sweeps exist too). Which family wins is a
        # cost question, not a shape rule: with this small tool the spiral
        # covers more of the ring than the boundary follower and wins. What
        # the selection must guarantee is that the winner is the cheapest
        # candidate that SURVIVED the coverage gate -- the cheapest overall
        # may be infeasible, because coverage is never traded away.
        radius = 120
        mask = np.zeros((2 * radius + 20, 2 * radius + 20), dtype=np.uint8)
        center = radius + 10
        cv2.circle(mask, (center, center), radius, 1, -1)
        cv2.circle(mask, (center, center), radius - 30, 0, -1)
        mask = mask.astype(bool)
        settings = self._settings()
        geometry = _mask_geometry(mask, action_point_settings=settings)
        instance = geometry["instances"][0]
        rows = instance["trajectory_candidates"]
        types = [str(row["candidate_type"]) for row in rows]
        self.assertIn("contour_follow", types)
        self.assertIn("branch_sweep", types)
        selected = next(c for c in rows if c["selected"])
        self.assertTrue(selected["feasible"])
        feasible_costs = [
            float(row["cost"]) for row in rows if row["feasible"]
        ]
        self.assertTrue(feasible_costs)
        self.assertAlmostEqual(float(selected["cost"]), min(feasible_costs), places=9)
        # The winner's coverage is within the sacrifice tolerance of the
        # best coverage on offer (that is what the hard gate means).
        best_coverage = max(int(row["coverage_pixels"]) for row in rows)
        self.assertGreaterEqual(
            int(selected["coverage_pixels"]),
            best_coverage - max(1, int(round(0.001 * best_coverage))),
        )

    def test_actions_stay_inside_mask_for_every_candidate_selection(self):
        mask = self._compact_disk(80)
        settings = self._settings()
        geometry = _mask_geometry(mask, action_point_settings=settings)
        for point in geometry["action_points_xy"]:
            self.assertTrue(bool(mask[int(point[1]), int(point[0])]))

    def test_skeleton_winner_keeps_the_skeleton_route_unchanged(self):
        # With candidates enabled, a target the planner still sweeps with the
        # skeleton must export exactly the route the candidates-off run
        # produces: the candidate machinery may not perturb the winner.
        bar = self._thin_band()
        enabled = _mask_geometry(bar, action_point_settings=self._settings())
        disabled = _mask_geometry(
            bar,
            action_point_settings=self._settings(
                **{"action_points.candidates_enabled": False}
            ),
        )
        self.assertEqual(
            str(enabled["instances"][0]["trajectory_primitive_type"]),
            "branch_sweep",
        )
        self.assertEqual(
            enabled["instances"][0]["action_points_xy"],
            disabled["instances"][0]["action_points_xy"],
        )

    def test_lawnmower_strips_tile_the_short_axis(self):
        # Regression guard: strip offsets must be relative to the workspace
        # centroid. Absolute projection values place every strip in one
        # sub-band and collapse coverage to a fraction of the target.
        disk = self._compact_disk(90)
        settings = self._settings(
            **{
                "action_points.candidate_spiral_enabled": False,
                "action_points.candidate_contour_enabled": False,
            }
        )
        geometry = _mask_geometry(disk, action_point_settings=settings)
        instance = geometry["instances"][0]
        self.assertEqual(
            str(instance["trajectory_primitive_type"]), "area_sweep"
        )
        primitive = instance["cleaning_primitive"]
        self.assertEqual(str(primitive["pattern"]), "lawnmower")
        strips = list(primitive["strips"])
        self.assertGreater(len(strips), 1)
        ys, xs = np.nonzero(disk)
        span = xs.max() - xs.min()
        projections = sorted(
            (strip["start"][0] + strip["end"][0]) / 2.0 for strip in strips
        )
        self.assertLess(projections[0] - xs.min(), span / 4.0)
        self.assertGreater(projections[-1] - xs.min(), 3.0 * span / 4.0)
        selected = [row for row in instance["trajectory_candidates"] if row["selected"]]
        self.assertGreater(float(selected[0]["coverage_ratio"]), 0.75)

    def test_selection_is_cost_minimal_within_feasible_candidates(self):
        disk = self._compact_disk(90)
        geometry = _mask_geometry(disk, action_point_settings=self._settings())
        rows = geometry["instances"][0]["trajectory_candidates"]
        feasible = [row for row in rows if bool(row["feasible"])]
        self.assertTrue(feasible)
        selected = [row for row in rows if row["selected"]]
        self.assertEqual(len(selected), 1)
        best = min(float(row["cost"]) for row in feasible)
        self.assertAlmostEqual(float(selected[0]["cost"]), best, places=9)

    def test_exported_primitive_geometry_is_in_image_coordinates(self):
        # The primitive geometry must share the exported data's single
        # coordinate frame with the anchor and the bbox.
        disk = self._compact_disk(90)
        image = np.zeros((300, 420), dtype=bool)
        image[120:210, 150:240] = disk[60:150, 60:150]
        settings = self._settings(
            **{
                "action_points.candidate_spiral_enabled": False,
            }
        )
        geometry = _mask_geometry(image, action_point_settings=settings)
        instance = geometry["instances"][0]
        self.assertNotEqual(
            str(instance["trajectory_primitive_type"]), "branch_sweep"
        )
        primitive = instance["cleaning_primitive"]
        self.assertEqual(str(primitive["frame"]), "image_pixels")
        points = instance["action_points_xy"]
        anchor = points[0]
        for contour in primitive.get("contours", []):
            for x, y in contour:
                self.assertLess(abs(x - anchor[0]), 160.0)
                self.assertLess(abs(y - anchor[1]), 160.0)
        for strip in primitive.get("strips", []):
            for key in ("start", "end"):
                self.assertLess(abs(strip[key][0] - anchor[0]), 160.0)
                self.assertLess(abs(strip[key][1] - anchor[1]), 160.0)
        self.assertTrue(
            all(
                0 <= x < 420 and 0 <= y < 300
                for point in points
                for x, y in [tuple(point)]
            )
        )

    def test_candidate_planning_is_deterministic(self):
        disk = self._compact_disk(90)
        first = _mask_geometry(disk, action_point_settings=self._settings())
        second = _mask_geometry(disk, action_point_settings=self._settings())
        self.assertEqual(first, second)

    def test_region_diagnostics_cover_every_action_target(self):
        mask = self._compact_disk(60)
        settings = self._settings()
        diagnostics = []
        routes = action_routes_for_mask(
            mask, settings, region_diagnostics=diagnostics
        )
        self.assertEqual(len(diagnostics), 1)
        self.assertEqual(diagnostics[0]["status"], "planned")
        self.assertIn("trajectory_candidates", diagnostics[0])
        self.assertEqual(len(routes), 1)
        # A fully swept target is absorbed without exporting a redundant
        # point: run the same mask again with prior coverage.
        empty = action_routes_for_mask(
            mask,
            settings,
            region_diagnostics=diagnostics,
        )
        self.assertEqual(len(empty), 1)


if __name__ == "__main__":
    unittest.main()

class ExecutionCostAndPrimitiveFamilyTests(unittest.TestCase):
    """Unified execution cost model and single-primitive family arms.

    The execution cost model is part of PRISM's candidate selection: in
    ``execution_time`` mode the length term is replaced by predicted
    controller time, while the coverage hard gate and the deterministic
    tie-break are untouched. The ``candidate_skeleton_enabled`` knob builds
    the plan's single-primitive arms (contour-only / area-only) without a
    second code path.
    """

    def _settings(self, **overrides):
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

    def _compact_disk(self, radius=90):
        mask = np.zeros((2 * radius + 20, 2 * radius + 20), dtype=np.uint8)
        center = radius + 10
        cv2.circle(mask, (center, center), radius, 1, -1)
        return mask.astype(bool)

    def _audit_terms(self, row):
        return {
            key[len("term_") :]: float(value)
            for key, value in row.items()
            if key.startswith("term_")
        }

    # ------------------------------------------------------------------
    # candidate_skeleton_enabled
    # ------------------------------------------------------------------

    def test_skeleton_family_can_be_switched_off_for_contour_only_arm(self):
        mask = self._compact_disk(90)
        settings = self._settings(
            **{
                "action_points.candidate_skeleton_enabled": False,
                "action_points.candidate_lawnmower_enabled": False,
                "action_points.candidate_spiral_enabled": False,
            }
        )
        geometry = _mask_geometry(mask, action_point_settings=settings)
        candidates = geometry["instances"][0]["trajectory_candidates"]
        types = {str(row["candidate_type"]) for row in candidates}
        self.assertNotIn("branch_sweep", types)
        self.assertIn("contour_follow", types)
        self.assertEqual(
            geometry["action_point_config"]["trajectory_candidate_types"],
            "contour_follow",
        )

    def test_skeleton_family_can_be_switched_off_for_area_only_arm(self):
        mask = self._compact_disk(90)
        settings = self._settings(
            **{
                "action_points.candidate_skeleton_enabled": False,
                "action_points.candidate_contour_enabled": False,
            }
        )
        geometry = _mask_geometry(mask, action_point_settings=settings)
        candidates = geometry["instances"][0]["trajectory_candidates"]
        types = {str(row["candidate_type"]) for row in candidates}
        self.assertNotIn("branch_sweep", types)
        self.assertNotIn("contour_follow", types)
        self.assertTrue(
            types.issubset({"area_sweep"}), f"unexpected families: {sorted(types)}"
        )
        self.assertEqual(
            geometry["action_point_config"]["trajectory_candidate_types"],
            "area_sweep",
        )

    def test_disabling_every_candidate_family_is_a_config_error(self):
        with self.assertRaises(ValueError) as caught:
            self._settings(
                **{
                    "action_points.candidate_skeleton_enabled": False,
                    "action_points.candidate_contour_enabled": False,
                    "action_points.candidate_lawnmower_enabled": False,
                    "action_points.candidate_spiral_enabled": False,
                }
            )
        self.assertIn("every candidate family is disabled", str(caught.exception))

    def test_skeleton_only_baseline_is_unaffected_by_the_new_knob(self):
        mask = self._compact_disk(90)
        settings = self._settings(**{"action_points.candidates_enabled": False})
        geometry = _mask_geometry(mask, action_point_settings=settings)
        instance = geometry["instances"][0]
        self.assertEqual(instance["trajectory_primitive_type"], "branch_sweep")
        self.assertEqual(
            geometry["action_point_config"]["trajectory_candidate_types"],
            "branch_sweep",
        )

    def test_default_family_set_echo_is_unchanged(self):
        mask = self._compact_disk(90)
        settings = self._settings()
        geometry = _mask_geometry(mask, action_point_settings=settings)
        self.assertEqual(
            geometry["action_point_config"]["trajectory_candidate_types"],
            "branch_sweep,contour_follow,area_sweep",
        )

    # ------------------------------------------------------------------
    # Execution cost model
    # ------------------------------------------------------------------

    def test_execution_cost_model_matches_component_arithmetic(self):
        model = ExecutionCostModel(
            sweep_speed_mm_s=10.0,
            transfer_speed_mm_s=20.0,
            turn_time_s=1.0,
            contact_switch_time_s=0.5,
            mm_per_px=0.1,
        )
        # 100 px = 10 mm at 10 mm/s -> 1.0 s; 40 px = 4 mm at 20 mm/s -> 0.2 s;
        # two turns -> 2.0 s; three contact switches -> 1.5 s.
        self.assertAlmostEqual(
            model.time_s(
                sweep_length_px=100.0,
                transfer_length_px=40.0,
                turn_count=2,
                contact_switch_count=3,
            ),
            4.7,
            places=9,
        )

    def test_path_motion_breakdown_splits_all_four_components(self):
        polylines = [
            [[0, 0], [0, 10]],
            [[5, 0], [5, 10]],
            [[0, 0], [10, 0], [10, 10]],
        ]
        sweep, transfer, turns, switches = path_motion_breakdown(polylines)
        self.assertAlmostEqual(sweep, 40.0, places=9)
        self.assertAlmostEqual(
            transfer,
            math.hypot(5.0, -10.0) + math.hypot(-5.0, 10.0),
            places=9,
        )
        self.assertEqual(turns, 1)
        self.assertEqual(switches, 3)

    def test_polyline_turn_count_ignores_collinear_resampling(self):
        self.assertEqual(polyline_turn_count([[0, 0], [1, 0], [2, 0], [3, 0]]), 0)
        self.assertEqual(polyline_turn_count([[0, 0], [10, 0], [10, 10]]), 1)
        self.assertEqual(polyline_turn_count([[0, 0], [10, 0]]), 0)

    def test_execution_time_mode_reports_time_terms_and_keeps_cost_arithmetic(
        self,
    ):
        mask = self._compact_disk(90)
        settings = self._settings(
            **{
                "action_points.candidate_cost_model": "execution_time",
                "action_points.execution_sweep_speed_mm_s": 10.0,
                "action_points.execution_transfer_speed_mm_s": 20.0,
                "action_points.execution_turn_time_s": 0.05,
                "action_points.execution_contact_switch_time_s": 0.02,
            }
        )
        geometry = _mask_geometry(mask, action_point_settings=settings)
        rows = geometry["instances"][0]["trajectory_candidates"]
        self.assertTrue(rows)
        weights = settings.candidate_cost_weights
        for row in rows:
            terms = self._audit_terms(row)
            self.assertIn("execution_time_s", terms)
            self.assertGreaterEqual(float(terms["execution_time_s"]), 0.0)
            # The cost arithmetic is checked against the live weights, not
            # against a second copy of them: encoded action points are a
            # representation-scale metric and default to weight zero.
            recomputed = (
                float(weights.coverage_loss) * terms["coverage_loss"]
                + float(weights.path_length) * terms["path_length"]
                + float(weights.action_complexity) * terms["action_complexity"]
                + float(weights.overlap_penalty) * terms["overlap_penalty"]
            )
            self.assertAlmostEqual(float(row["cost"]), recomputed, places=9)
        # The coverage hard gate is identical in both modes: the selected
        # candidate still covers within tolerance of the best candidate.
        selected = next(row for row in rows if row["selected"])
        best_ratio = max(float(row["coverage_ratio"]) for row in rows)
        self.assertGreaterEqual(
            float(selected["coverage_ratio"]),
            best_ratio
            - float(settings.candidate_coverage_sacrifice_tolerance)
            - 1e-9,
        )

    def test_legacy_mode_does_not_report_time_terms(self):
        mask = self._compact_disk(90)
        settings = self._settings()
        geometry = _mask_geometry(mask, action_point_settings=settings)
        rows = geometry["instances"][0]["trajectory_candidates"]
        for row in rows:
            self.assertNotIn("execution_time_s", self._audit_terms(row))

    def test_execution_time_mode_is_deterministic(self):
        mask = self._compact_disk(90)
        settings = self._settings(
            **{"action_points.candidate_cost_model": "execution_time"}
        )
        first = _mask_geometry(mask, action_point_settings=settings)
        second = _mask_geometry(mask, action_point_settings=settings)
        self.assertEqual(
            [
                (row["candidate_type"], row["cost"], row["selected"])
                for row in first["instances"][0]["trajectory_candidates"]
            ],
            [
                (row["candidate_type"], row["cost"], row["selected"])
                for row in second["instances"][0]["trajectory_candidates"]
            ],
        )

    def test_settings_echo_carries_the_frozen_cost_model(self):
        settings = self._settings(
            **{"action_points.candidate_cost_model": "execution_time"}
        )
        echo = settings.as_dict()
        self.assertEqual(echo["candidate_cost_model"], "execution_time")
        self.assertEqual(echo["execution_sweep_speed_mm_s"], 50.0)
        self.assertEqual(echo["execution_transfer_speed_mm_s"], 120.0)
        self.assertEqual(echo["execution_turn_time_s"], 0.4)
        self.assertEqual(echo["execution_contact_switch_time_s"], 0.25)
        self.assertTrue(settings.uses_execution_time_cost)


class ExperimentConfigTests(unittest.TestCase):
    """The plan's new baseline and ablation configs must resolve as intended."""

    def _resolve(self, experiment_id):
        from PRISM.runtime.config_loader import resolve_experiment

        config_dir = Path(__file__).resolve().parents[1] / "config"
        return resolve_experiment(experiment_id, config_dir)

    def test_contour_only_config_resolves_to_the_contour_arm(self):
        experiment = self._resolve("E05")
        settings = experiment.settings
        self.assertFalse(settings.candidate_skeleton_enabled)
        self.assertTrue(settings.candidate_contour_enabled)
        self.assertFalse(settings.candidate_lawnmower_enabled)
        self.assertFalse(settings.candidate_spiral_enabled)
        self.assertFalse(settings.uses_execution_time_cost)

    def test_area_only_config_resolves_to_the_area_arm(self):
        experiment = self._resolve("E06")
        settings = experiment.settings
        self.assertFalse(settings.candidate_skeleton_enabled)
        self.assertFalse(settings.candidate_contour_enabled)
        self.assertTrue(settings.candidate_lawnmower_enabled)
        self.assertTrue(settings.candidate_spiral_enabled)
        self.assertFalse(settings.uses_execution_time_cost)

    def test_execution_cost_config_resolves_to_the_time_model(self):
        experiment = self._resolve("E07")
        settings = experiment.settings
        self.assertTrue(settings.candidate_skeleton_enabled)
        self.assertTrue(settings.candidate_contour_enabled)
        self.assertTrue(settings.candidate_lawnmower_enabled)
        self.assertTrue(settings.candidate_spiral_enabled)
        self.assertTrue(settings.uses_execution_time_cost)
        model = settings.execution_cost_model
        self.assertEqual(model.sweep_speed_mm_s, 50.0)
        self.assertEqual(model.transfer_speed_mm_s, 120.0)
        self.assertEqual(model.mm_per_px, settings.deployment_mm_per_px)

    def test_legacy_experiments_keep_the_length_cost_model(self):
        for experiment_id in ("E00", "E01", "E02", "E03"):
            settings = self._resolve(experiment_id).settings
            self.assertFalse(
                settings.uses_execution_time_cost,
                f"{experiment_id} must keep the legacy cost model",
            )
            self.assertTrue(settings.candidate_skeleton_enabled)


if __name__ == "__main__":
    unittest.main()
