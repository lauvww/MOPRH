"""Tests for the execution system layer's unified action representation.

The expander must read exactly the geometry the planner costed: the sweep
components of an expanded route have to reproduce the route's planned sweep
length, and the four components must re-cost to the same time the sequence
reports. These are the invariants the evaluator and every external baseline
adapter will rely on.
"""

import unittest

import cv2
import numpy as np

from PRISM.runtime.config_loader import resolve_experiment
from PRISM.system.actions import (
    CONTACT_SWITCH,
    SWEEP,
    TRANSFER,
    TURN,
    MotionAction,
    UnifiedActionSequence,
)
from PRISM.system.cost import ExecutionCostModel
from PRISM.system.expand import expand_route, expand_routes
from PRISM.utils.planner import action_routes_for_mask
from PRISM.utils.settings import resolve_action_point_settings
from PRISM.utils.workspace import polyline_length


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


def _compact_disk(radius=90):
    mask = np.zeros((2 * radius + 20, 2 * radius + 20), dtype=np.uint8)
    center = radius + 10
    cv2.circle(mask, (center, center), radius, 1, -1)
    return mask.astype(bool)


def _thin_band(length=680):
    mask = np.zeros((40, length), dtype=bool)
    mask[20, 20 : 20 + length - 40] = True
    return mask


def _fixture_masks():
    """The frozen golden-capture masks (00c1387), as real planning inputs."""

    from pathlib import Path

    from PIL import Image

    root = Path(__file__).resolve().parent / "fixtures" / "golden_00c1387" / "masks"
    masks = []
    for path in sorted(root.glob("*/*.png")):
        array = np.array(Image.open(path).convert("L"))
        if array.any():
            masks.append(array > 127)
    return masks


class MotionActionTests(unittest.TestCase):
    def test_unknown_kind_is_rejected(self):
        with self.assertRaises(ValueError):
            MotionAction(kind="teleport")

    def test_counts_by_kind_sums_action_counts(self):
        sequence = UnifiedActionSequence(
            actions=[
                MotionAction(kind=SWEEP, length_px=10.0),
                MotionAction(kind=TURN, count=3),
                MotionAction(kind=CONTACT_SWITCH),
                MotionAction(kind=TRANSFER, length_px=4.0),
            ]
        )
        self.assertEqual(
            sequence.counts_by_kind(),
            {"sweep": 1, "transfer": 1, "turn": 3, "contact_switch": 1},
        )

    def test_time_matches_component_arithmetic(self):
        sequence = UnifiedActionSequence(
            actions=[
                MotionAction(kind=SWEEP, length_px=100.0),
                MotionAction(kind=TRANSFER, length_px=40.0),
                MotionAction(kind=TURN, count=2),
                MotionAction(kind=CONTACT_SWITCH, count=3),
            ]
        )
        # The controller constants are decision-layer values now, so the model
        # is constructed directly instead of being resolved from
        # representation settings.
        model = ExecutionCostModel(
            sweep_speed_mm_s=10.0,
            transfer_speed_mm_s=20.0,
            turn_time_s=1.0,
            contact_switch_time_s=0.5,
            mm_per_px=0.1,
        )
        # 100 px = 10 mm at 10 mm/s -> 1.0 s; 40 px = 4 mm at 20 mm/s -> 0.2 s;
        # two turns -> 2.0 s; three contact switches -> 1.5 s.
        self.assertAlmostEqual(sequence.time_s(model), 4.7, places=9)


class ExpandRouteTests(unittest.TestCase):
    def test_area_sweep_route_expands_to_passes_with_switches(self):
        settings = _settings()
        routes = action_routes_for_mask(_compact_disk(90), settings)
        self.assertTrue(routes)
        # PRISM routes carry the persisted decomposition: the sequence is
        # built from those components, not from the accounting segments.
        sequence = expand_route(routes[0])
        breakdown = dict(routes[0]["path_motion_breakdown"])
        self.assertEqual(sequence.components(), breakdown)
        # The representation layer declares one carrier; the expander must
        # report exactly that carrier, never a cost-chosen winner.
        self.assertEqual(
            str(sequence.primitive_type),
            str(routes[0]["trajectory_primitive_type"]),
        )

    def test_geometric_fallback_expands_passes_with_switches(self):
        # An external adapter's route (no persisted decomposition) is
        # expanded geometrically: one sweep action and one contact switch
        # per pass, plus the gap transfers between passes.
        settings = _settings()
        routes = action_routes_for_mask(_compact_disk(90), settings)
        route = {
            key: value
            for key, value in routes[0].items()
            if key != "path_motion_breakdown"
        }
        sequence = expand_route(route)
        passes = [
            polyline
            for polyline in (route.get("planned_sweep_segments") or [])
            if polyline
        ]
        counts = sequence.counts_by_kind()
        self.assertEqual(counts[CONTACT_SWITCH], len(passes))
        self.assertEqual(counts[SWEEP], len(passes))
        self.assertGreaterEqual(counts[TRANSFER], len(passes) - 1)
        self.assertEqual(
            str(sequence.primitive_type),
            str(route["trajectory_primitive_type"]),
        )

    def test_expanded_sweep_length_reproduces_planned_sweep_length(self):
        settings = _settings()
        routes = action_routes_for_mask(_compact_disk(90), settings)
        sequence = expand_route(routes[0])
        breakdown = routes[0]["path_motion_breakdown"]
        # sweep + transfer reproduces the planned execution length exactly.
        self.assertAlmostEqual(
            breakdown["sweep_length_px"] + breakdown["transfer_length_px"],
            float(routes[0]["planned_path_length_px"]),
            places=6,
        )
        self.assertAlmostEqual(
            sequence.components()["sweep_length_px"],
            breakdown["sweep_length_px"],
            places=6,
        )

    def test_branch_sweep_route_bills_no_phantom_transfer(self):
        # A single-pass skeleton route with no return legs is one continuous
        # sweep: the 'sweep' motion primitive restates the pass as a waypoint
        # program, so it must NOT be billed again as a transfer. The expanded
        # components reproduce the route's planned execution length exactly.
        settings = _settings()
        routes = action_routes_for_mask(_thin_band(), settings)
        self.assertTrue(routes)
        route = routes[0]
        sequence = expand_route(route, turn_run_px=float(settings.effective_coverage_diameter_px) / 2.0)
        self.assertEqual(str(sequence.primitive_type), "branch_sweep")
        counts = sequence.counts_by_kind()
        self.assertGreaterEqual(counts[SWEEP], 1)
        self.assertGreaterEqual(counts[CONTACT_SWITCH], 1)
        self.assertEqual(counts[TRANSFER], 0)
        self.assertEqual(sequence.components()["transfer_length_px"], 0.0)
        self.assertAlmostEqual(
            sequence.components()["sweep_length_px"]
            + sequence.components()["transfer_length_px"],
            float(route["planned_path_length_px"]),
            places=6,
        )

    def test_branch_sweep_expansion_matches_persisted_route_breakdown(self):
        # The expander and the route's persisted execution-cost breakdown
        # must be the same numbers: one function, one geometry source. The
        # transfer component is a strict part of the planned execution
        # length -- the waypoint-program 'sweep' primitive is never billed
        # again as a transfer, which is what used to double the route.
        settings = _settings()
        radius = float(settings.effective_coverage_diameter_px) / 2.0
        checked = 0
        for mask in _fixture_masks():
            for route in action_routes_for_mask(mask, settings):
                if str(route["trajectory_primitive_type"]) != "branch_sweep":
                    continue
                components = expand_route(route, turn_run_px=radius).components()
                persisted = dict(route["path_motion_breakdown"])
                self.assertAlmostEqual(
                    components["sweep_length_px"],
                    persisted["sweep_length_px"],
                    places=6,
                )
                self.assertAlmostEqual(
                    components["transfer_length_px"],
                    persisted["transfer_length_px"],
                    places=6,
                )
                self.assertEqual(
                    int(components["turn_count"]), int(persisted["turn_count"])
                )
                self.assertEqual(
                    int(components["contact_switch_count"]),
                    int(persisted["contact_switch_count"]),
                )
                self.assertLessEqual(
                    components["transfer_length_px"],
                    float(route["planned_path_length_px"]) + 1e-6,
                )
                checked += 1
        self.assertGreater(checked, 0)

    def test_expand_routes_expands_every_route(self):
        settings = _settings()
        routes = action_routes_for_mask(_compact_disk(90), settings)
        sequences = expand_routes(routes)
        self.assertEqual(len(sequences), len(routes))
        for sequence, route in zip(sequences, routes):
            self.assertEqual(sequence.instance_id, str(route.get("instance_id", "")))

    def test_expansion_is_deterministic(self):
        settings = _settings()
        routes = action_routes_for_mask(_compact_disk(90), settings)
        first = expand_route(routes[0])
        second = expand_route(routes[0])
        self.assertEqual(
            [(a.kind, a.length_px, a.count) for a in first.actions],
            [(a.kind, a.length_px, a.count) for a in second.actions],
        )

    def test_expanded_route_costs_under_the_frozen_model(self):
        from PRISM.system.cost import default_execution_model

        settings = _settings()
        model = default_execution_model(settings)
        routes = action_routes_for_mask(_compact_disk(90), settings)
        sequence = expand_route(routes[0], execution_model=model)
        components = sequence.components()
        recomputed = model.time_s(
            sweep_length_px=components["sweep_length_px"],
            transfer_length_px=components["transfer_length_px"],
            turn_count=int(components["turn_count"]),
            contact_switch_count=int(components["contact_switch_count"]),
        )
        self.assertAlmostEqual(sequence.time_s(model), recomputed, places=9)


if __name__ == "__main__":
    unittest.main()
