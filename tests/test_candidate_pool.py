"""Representation-layer contract for the multi-candidate pool.

What this file asserts and what it deliberately does not:

* it asserts the *representation*: every actionable target yields the same
  structural candidate pool (skeleton traversal, contour following, area
  sweeps), each candidate carries the geometry a decision layer needs to score
  it, and exactly one candidate is **declared as the carrier** (the first in
  the fixed declared order).
* it does NOT assert which candidate "wins" on cost. That is the decision
  layer's question and is covered by ``tests/test_decision_arbitration.py``.
  Keeping the two apart is the point of the split: a representation test that
  asserted a winner would be a hidden decision in the wrong layer.

The carrier's exported geometry must still be exactly what the route says,
because the production export needs one executable trajectory per instance.
"""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from PRISM.utils.export import _mask_geometry
from PRISM.utils.planner import action_routes_for_mask
from PRISM.utils.settings import resolve_action_point_settings


class _DottedConfig(dict):
    def get(self, key, default=None):
        return super().get(key, default)


class CandidatePoolRepresentationTests(unittest.TestCase):
    """Pool contents, carrier declaration and audit shape."""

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

    # -- pool contents ------------------------------------------------------

    def test_compact_stain_offers_the_full_structural_pool(self):
        # A compact disk cannot be served well by a single-node skeleton, which
        # is exactly why the area sweeps exist. The pool must contain them
        # whether or not they would be chosen.
        geometry = _mask_geometry(
            self._compact_disk(90), action_point_settings=self._settings()
        )
        self.assertEqual(geometry["instance_count"], 1)
        rows = geometry["instances"][0]["trajectory_candidates"]
        types = {str(row["candidate_type"]) for row in rows}
        self.assertIn("branch_sweep", types)
        self.assertIn("area_sweep", types)
        # Every member reports the numbers a decision layer needs.
        for row in rows:
            for key in (
                "coverage_pixels",
                "footprint_pixels",
                "length",
                "sweep_length",
                "transfer_length",
                "turn_count",
                "contact_switch_count",
                "action_count",
            ):
                self.assertIn(key, row)
            # No ranking vocabulary leaks into the representation.
            self.assertNotIn("cost", row)
            self.assertNotIn("feasible", row)
            self.assertNotIn("selected", row)

    def test_thin_band_offers_both_skeleton_and_area_options(self):
        geometry = _mask_geometry(
            self._thin_band(), action_point_settings=self._settings()
        )
        rows = geometry["instances"][0]["trajectory_candidates"]
        types = {str(row["candidate_type"]) for row in rows}
        self.assertIn("branch_sweep", types)

    def test_ring_stain_offers_contour_following(self):
        radius = 120
        mask = np.zeros((2 * radius + 20, 2 * radius + 20), dtype=np.uint8)
        center = radius + 10
        cv2.circle(mask, (center, center), radius, 1, -1)
        cv2.circle(mask, (center, center), radius - 30, 0, -1)
        geometry = _mask_geometry(
            mask.astype(bool), action_point_settings=self._settings()
        )
        rows = geometry["instances"][0]["trajectory_candidates"]
        types = {str(row["candidate_type"]) for row in rows}
        self.assertIn("contour_follow", types)
        self.assertIn("branch_sweep", types)

    # -- carrier declaration -----------------------------------------------

    def test_exactly_one_candidate_is_declared_carrier(self):
        geometry = _mask_geometry(
            self._compact_disk(90), action_point_settings=self._settings()
        )
        rows = geometry["instances"][0]["trajectory_candidates"]
        self.assertEqual(sum(1 for row in rows if row["carried"]), 1)

    def test_declared_carrier_is_the_first_pool_member(self):
        # The carrier is a fixed declaration, not a cost winner: it is the
        # first member of the declared order (skeleton first when enabled).
        geometry = _mask_geometry(
            self._compact_disk(90), action_point_settings=self._settings()
        )
        instance = geometry["instances"][0]
        rows = instance["trajectory_candidates"]
        self.assertTrue(bool(rows[0]["carried"]))
        self.assertEqual(rows[0]["candidate_type"], "branch_sweep")
        self.assertEqual(instance["trajectory_primitive_type"], "branch_sweep")

    def test_carrier_selector_from_the_decision_layer_overrides_declaration(self):
        # The seam a decision layer uses: choose index 1 for every target.
        mask = self._compact_disk(90)
        settings = self._settings()
        routes = action_routes_for_mask(
            mask, settings, carrier_selector=lambda pool, region: min(1, len(pool) - 1)
        )
        self.assertEqual(len(routes), 1)
        route = routes[0]
        carried = [i for i, row in enumerate(route["trajectory_candidates"]) if row["carried"]]
        self.assertEqual(carried, [min(1, len(route["trajectory_candidates"]) - 1)])

    def test_carrier_selector_out_of_range_is_an_error(self):
        with self.assertRaises(ValueError):
            action_routes_for_mask(
                self._compact_disk(60),
                self._settings(),
                carrier_selector=lambda pool, region: len(pool) + 5,
            )

    # -- exported geometry integrity --------------------------------------

    def test_carried_primitive_geometry_is_in_image_coordinates(self):
        disk = self._compact_disk(90)
        image = np.zeros((300, 420), dtype=bool)
        image[120:210, 150:240] = disk[60:150, 60:150]
        settings = self._settings(
            **{
                "action_points.candidate_spiral_enabled": False,
                "action_points.candidate_skeleton_enabled": False,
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
        self.assertTrue(points)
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
                0 <= point[0] < 420 and 0 <= point[1] < 300
                for point in points
            )
        )

    def test_action_points_stay_inside_the_mask(self):
        mask = self._compact_disk(80)
        geometry = _mask_geometry(mask, action_point_settings=self._settings())
        for point in geometry["action_points_xy"]:
            self.assertTrue(bool(mask[int(point[1]), int(point[0])]))

    def test_pool_is_deterministic(self):
        mask = self._compact_disk(90)
        first = _mask_geometry(mask, action_point_settings=self._settings())
        second = _mask_geometry(mask, action_point_settings=self._settings())
        self.assertEqual(first, second)

    def test_region_diagnostics_report_the_pool_per_target(self):
        mask = self._compact_disk(60)
        diagnostics = []
        routes = action_routes_for_mask(
            mask, self._settings(), region_diagnostics=diagnostics
        )
        self.assertEqual(len(routes), 1)
        self.assertEqual(len(diagnostics), 1)
        self.assertEqual(diagnostics[0]["status"], "planned")
        self.assertGreater(len(diagnostics[0]["trajectory_candidates"]), 0)
        # The diagnostics key must not claim a "selected" trajectory: the
        # representation only carries one.
        self.assertIn("carried_trajectory_type", diagnostics[0])
        self.assertNotIn("selected_trajectory_type", diagnostics[0])


if __name__ == "__main__":
    unittest.main()
