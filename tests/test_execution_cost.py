"""Regression tests for the execution-cost decomposition (audit D1/D2/D3).

These lock the three defects the readiness audit found in the execution
cost path, each with the evidence that made it a defect:

D1 turn counting billed rasterization jitter as controller turns -- a real
   contour route reported 10557 turns (91.9% of predicted time was turns);
D2 the skeleton route's sweep was billed twice -- once as the pass
   polylines and once as the waypoint-program 'sweep' primitive, so
   sweep == transfer == planned_path_length exactly;
D3 empty-pool fallback routes (single-primitive arms) were counted as
   branch_sweep selections, turning a single-primitive arm into a silent
   mixed arm.

Real frozen fixture masks are the inputs: the compact synthetic disks the
older tests use degenerate branch_sweep to a single point and cannot see
any of this.
"""

import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from PRISM.runtime.config_loader import resolve_experiment
from PRISM.runtime.runner import run_experiment
from PRISM.system.expand import expand_route
from PRISM.utils.planner import action_routes_for_mask
from PRISM.utils.workspace import polyline_turn_count

_REPO = Path(__file__).resolve().parent.parent
_FIXTURE_MASKS = _REPO / "tests" / "fixtures" / "golden_00c1387" / "masks"


def _fixture_masks():
    masks = []
    for path in sorted(_FIXTURE_MASKS.glob("*/*.png")):
        array = np.array(Image.open(path).convert("L"))
        if array.any():
            masks.append((path, array > 127))
    return masks


def _experiment(exp_id):
    return resolve_experiment(exp_id, _REPO / "config")


def _line(points):
    return [[float(x), float(y)] for x, y in points]


class TurnCountingTests(unittest.TestCase):
    """D1: turns are measured at the tool-radius run scale."""

    def test_dense_jitter_line_has_no_turns(self):
        # A straight 600px walk sampled every pixel, with sub-pixel
        # rasterization jitter, is not 100+ controller turns.
        xs = np.arange(0, 601, 1.0)
        rng = np.random.RandomState(7)
        ys = 100.0 + rng.uniform(-0.4, 0.4, size=xs.size)
        points = _line(zip(xs, ys))
        self.assertEqual(polyline_turn_count(points, min_run_px=75.0), 0)
        # The raw-sample count is what the defect looked like: nonzero.
        self.assertGreater(polyline_turn_count(points), 0)

    def test_genuine_corner_is_counted_once(self):
        points = _line([(0, 0), (300, 0), (300, 300)])
        self.assertEqual(polyline_turn_count(points, min_run_px=75.0), 1)

    def test_zigzag_below_run_horizon_is_not_billed(self):
        # 40px legs: the tool contact patch (radius 75px) covers both legs,
        # so there is no payable turn at this scale.
        points = _line([(0, 0), (40, 40), (80, 0), (120, 40), (160, 0)])
        self.assertEqual(polyline_turn_count(points, min_run_px=75.0), 0)
        self.assertGreater(polyline_turn_count(points), 0)

    def test_real_contour_routes_are_not_turn_dominated(self):
        from PRISM.system.cost import default_execution_model

        experiment = _experiment("E00")
        model = default_execution_model(experiment.settings)
        checked = 0
        for _, mask in _fixture_masks():
            for route in action_routes_for_mask(mask, experiment.settings):
                breakdown = route.get("path_motion_breakdown") or {}
                sweep = float(breakdown.get("sweep_length_px", 0.0))
                turns = int(breakdown.get("turn_count", 0))
                sweep_time = model.time_s(
                    sweep_length_px=sweep,
                    transfer_length_px=0.0,
                    turn_count=0,
                    contact_switch_count=0,
                )
                turn_time = turns * model.turn_time_s
                if sweep_time <= 0.0:
                    continue
                # Turns may matter, but they must not dominate the route:
                # the defect had a single contour route at 91.9% turns.
                self.assertLess(turn_time / (sweep_time + turn_time), 0.6)
                checked += 1
        self.assertGreater(checked, 0)


class SkeletonDecompositionTests(unittest.TestCase):
    """D2: the sweep is billed once; the candidate prices the route."""

    def test_branch_candidate_length_matches_exported_route_length(self):
        experiment = _experiment("E00")
        checked = 0
        for _, mask in _fixture_masks():
            for route in action_routes_for_mask(mask, experiment.settings):
                if str(route["trajectory_primitive_type"]) != "branch_sweep":
                    continue
                for row in route.get("trajectory_candidates") or []:
                    if row.get("candidate_type") != "branch_sweep":
                        continue
                    if not row.get("carried"):
                        continue
                    # The selected skeleton candidate is costed on exactly
                    # the length the route exports -- no second billing of
                    # the waypoint-program primitive.
                    self.assertAlmostEqual(
                        float(row["length"]),
                        float(route["planned_path_length_px"]),
                        places=6,
                    )
                    checked += 1
        self.assertGreater(checked, 0)

    def test_transfer_is_a_strict_part_of_the_route(self):
        experiment = _experiment("E00")
        radius = float(experiment.settings.effective_coverage_diameter_px) / 2.0
        for _, mask in _fixture_masks():
            for route in action_routes_for_mask(mask, experiment.settings):
                components = expand_route(route, turn_run_px=radius).components()
                self.assertLessEqual(
                    components["transfer_length_px"],
                    float(route["planned_path_length_px"]) + 1e-6,
                )


class EmptyPoolFallbackTests(unittest.TestCase):
    """D3: fallback routes are reported apart from selections."""

    def test_area_only_arm_marks_fallback_routes(self):
        full = _experiment("E00")
        area_only = _experiment("E06")
        fallback_seen = 0
        for _, mask in _fixture_masks():
            routes = action_routes_for_mask(mask, area_only.settings)
            for route in routes:
                pool = route.get("trajectory_candidates") or []
                if not pool:
                    # No candidate was generated: the skeleton traversal is
                    # exported by fallback and must say so.
                    self.assertTrue(route.get("empty_pool_fallback"))
                    self.assertEqual(
                        str(route["trajectory_primitive_type"]), "branch_sweep"
                    )
                    fallback_seen += 1
                else:
                    self.assertFalse(route.get("empty_pool_fallback"))
        self.assertGreater(fallback_seen, 0)

    def test_full_arm_never_marks_fback(self):
        experiment = _experiment("E00")
        for _, mask in _fixture_masks():
            for route in action_routes_for_mask(mask, experiment.settings):
                self.assertFalse(route.get("empty_pool_fallback"))

    def test_candidates_disabled_routes_keep_the_length_identity(self):
        # The candidates-disabled ablation (E01) never assigns
        # planned_path_length_px inside the candidate block; the recorded
        # decomposition must still price the exported route length, not a
        # zero placeholder.
        settings = _experiment("E01").settings
        checked = 0
        for _, mask in _fixture_masks():
            if not mask.any():
                continue
            for route in action_routes_for_mask(mask, settings):
                breakdown = route["path_motion_breakdown"]
                total = (
                    breakdown["sweep_length_px"] + breakdown["transfer_length_px"]
                )
                self.assertAlmostEqual(
                    total,
                    float(route["planned_path_length_px"]),
                    places=6,
                )
                if float(route["planned_path_length_px"]) > 0.0:
                    # Absorbed targets export a zero-length route by design;
                    # every route that moves must bill its sweep.
                    self.assertGreater(breakdown["sweep_length_px"], 0.0)
                checked += 1
        self.assertGreater(checked, 0)


class RunnerRecordingTests(unittest.TestCase):
    """The runner separates fallback routes and records the components."""

    def _mini_dataset(self, tmp_dir):
        data = tmp_dir / "data" / "val"
        data.mkdir(parents=True)
        for name in ("val__001-20260526", "test__191-20260825"):
            source = _FIXTURE_MASKS / name.replace("__", "/").replace(
                "test__191-20260825", "test/191-20260825"
            )
            source = _FIXTURE_MASKS / (
                "val/001-20260526.png"
                if name.startswith("val")
                else "test/191-20260825.png"
            )
            Image.open(source).save(data / f"{name.split('__')[1]}.png")
        return data

    def test_run_records_components_and_separates_fallback(self, tmp_dir=None):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset = self._mini_dataset(tmp_path)
            config_dir = tmp_path / "config"
            config_dir.mkdir()
            (config_dir / "base.yaml").write_text(
                (_REPO / "config" / "base.yaml").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            (config_dir / "config-E99-MiniCheck.yaml").write_text(
                "extends: base.yaml\n"
                "title: mini execution-cost check\n"
                "hypothesis: >\n"
                "  Regression harness for the execution-cost decomposition.\n"
                "settings:\n"
                "  candidate_skeleton_enabled: false\n"
                "  candidate_contour_enabled: false\n",
                encoding="utf-8",
            )
            # Point the dataset at the temporary copy.
            text = (config_dir / "config-E99-MiniCheck.yaml").read_text(encoding="utf-8")
            (config_dir / "config-E99-MiniCheck.yaml").write_text(
                text.replace(
                    "extends: base.yaml\n",
                    f"extends: base.yaml\ndataset:\n  path: {dataset.parent}\n  splits: [val]\n",
                ),
                encoding="utf-8",
            )
            run_dir = run_experiment(
                exp_id="E99",
                config_dir=config_dir,
                repo_root=tmp_path,
                run_id="mini",
                log_level="ERROR",
            )

            import csv
            import json

            rows = list(
                csv.DictReader((run_dir / "per_image.csv").open(encoding="utf-8"))
            )
            self.assertEqual(len(rows), 2)
            for column in (
                "sweep_length_px",
                "transfer_length_px",
                "turn_count",
                "contact_switch_count",
                "candidate_trajectories",
                "pool_reachable_px",
                "plan_time_s",
                "dropped_subthreshold_area_px",
                "dropped_subthreshold_component_count",
            ):
                self.assertIn(column, rows[0])
            # The representation recorder never prices execution: that is the
            # decision layer's job and has no column here.
            self.assertNotIn("predicted_execution_time_s", rows[0])
            summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            # The area-only arm falls back to the skeleton on thin targets;
            # those routes must not be reported as carried area sweeps.
            self.assertGreater(summary["empty_pool_fallback_routes"], 0)
            self.assertIn("carried_primitive_counts", summary)
            provenance = json.loads(
                (run_dir / "provenance.json").read_text(encoding="utf-8")
            )
            self.assertIn("prism_commit_dirty", provenance)
            self.assertIsInstance(provenance["prism_commit_dirty"], bool)


if __name__ == "__main__":
    unittest.main()
