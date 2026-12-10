"""Contract tests for the X3 (Krupke ALENEX24) external baseline adapter.

These tests pin the adapter's contract, not the authors' solver (whose own
unit tests live in the external tree and were verified during the port):
the route-dict shape the common evaluator prices, the sweep+transfer
identity, deterministic output, and the honest behaviour on empty and
sub-cell inputs. Runtimes are kept small with tiny masks (the real-scale
corpus timing is measured in the corpus sweep, not here).
"""

from __future__ import annotations

import sys
import unittest

import numpy as np
import pytest

sys.path.insert(0, "/070054")

from PRISM.runtime.config_loader import resolve_experiment
from PRISM.system.baselines.krupke import _EXTERNAL_ROOT, plan_krupke
from PRISM.system.evaluate import evaluate_routes
from PRISM.utils.workspace import coverage_for_route_segments
from pathlib import Path

# X3 depends on the ported authors' implementation, which is a workspace-level
# tool tree rather than part of this repository. When that tree is absent the
# adapter raises by design (a missing input is an error, never a silent
# degradation), so these contract tests are skipped rather than weakened.
pytestmark = pytest.mark.skipif(
    not _EXTERNAL_ROOT.is_dir(),
    reason=f"X3 external tree not present at {_EXTERNAL_ROOT}",
)

_SETTINGS = None


def _settings():
    global _SETTINGS
    if _SETTINGS is None:
        _SETTINGS = resolve_experiment(
            "E00", Path(__file__).resolve().parents[1] / "config"
        ).settings
    return _SETTINGS


def _rectangle_mask(width, height, value=True):
    mask = np.zeros((600, 900), dtype=bool)
    mask[100 : 100 + height, 200 : 200 + width] = value
    return mask


class KrupkeAdapterTests(unittest.TestCase):
    def test_compact_rectangle_is_covered_and_contract_holds(self):
        # A 600x450 block: rows 100-550 / cols 200-800 cross 4x5 tool-
        # diameter cells at the 150px grid step.
        mask = _rectangle_mask(600, 450)
        routes = plan_krupke(mask, _settings())
        self.assertEqual(len(routes), 1)
        route = routes[0]
        for key in (
            "planned_sweep_segments",
            "action_points_xy",
            "planned_path_length_px",
            "trajectory_primitive_type",
            "trajectory_pattern",
            "cleaning_primitive",
            "path_motion_breakdown",
            "empty_pool_fallback",
        ):
            self.assertIn(key, route)
        breakdown = route["path_motion_breakdown"]
        self.assertAlmostEqual(
            breakdown["sweep_length_px"] + breakdown["transfer_length_px"],
            float(route["planned_path_length_px"]),
            places=6,
        )
        # The evaluator scores it; footprint coverage of the block is the
        # honest measure of the tool-diameter discretisation (inter-pass
        # lens slivers are the method's real cost, measured not hidden).
        metrics = evaluate_routes(routes, mask, _settings())
        self.assertGreaterEqual(metrics["coverage"], 0.70)
        self.assertGreater(metrics["sweep_length_px"], 0.0)
        self.assertGreater(metrics["predicted_execution_time_s"], 0.0)
        primitive = route["cleaning_primitive"]
        self.assertEqual(primitive["mandatory_cells"], 20)
        self.assertEqual(primitive["cc_opt_steps"], 0)
        self.assertEqual(primitive["t_opt_steps"], 0)

    def test_deterministic(self):
        mask = _rectangle_mask(450, 300)
        first = plan_krupke(mask, _settings())
        second = plan_krupke(mask, _settings())
        self.assertEqual(
            [r["action_points_xy"] for r in first],
            [r["action_points_xy"] for r in second],
        )

    def test_empty_mask_yields_no_routes(self):
        self.assertEqual(plan_krupke(np.zeros((600, 900), bool), _settings()), [])

    def test_sub_cell_dirt_is_planned(self):
        # A speck far below one cell still makes its cell mandatory: the
        # classic coverage planner plans every region it is given (target
        # filtering is PRISM's consolidation business, not the baseline's).
        mask = np.zeros((600, 900), dtype=bool)
        mask[300:310, 400:410] = True
        routes = plan_krupke(mask, _settings())
        self.assertEqual(len(routes), 1)
        metrics = evaluate_routes(routes, mask, _settings())
        self.assertGreaterEqual(metrics["coverage"], 0.50)


if __name__ == "__main__":
    unittest.main()
