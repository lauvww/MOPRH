"""Tests for the paired-difference interval in ``runtime.compare``.

The interval is a grouped (cluster) bootstrap: whole independent groups are
resampled, so within-group dependence is not silently treated as
independent scenes. These tests lock the grouping source (the dataset's
``scene_groups.json``), the determinism of the seeded resampling, and the
end-to-end table shape.
"""

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from PRISM.runtime.compare import (
    _bootstrap_interval,
    _scene_groups,
    compare_experiments,
)

_REPO = Path(__file__).resolve().parent.parent


def _write_run(root: Path, exp_id: str, run_id: str, per_image: list, summary: dict,
               dataset_path: str = ""):
    run_dir = root / "results" / exp_id / "runs" / run_id
    run_dir.mkdir(parents=True)
    if per_image:
        columns = list(per_image[0].keys())
        lines = [",".join(columns)]
        for row in per_image:
            lines.append(",".join(str(row[column]) for column in columns))
        (run_dir / "per_image.csv").write_text("\n".join(lines) + "\n")
    (run_dir / "config.yaml").write_text(
        f"dataset:\n  path: {dataset_path}\n" if dataset_path else "dataset: {}\n"
    )
    (run_dir / "summary.json").write_text(json.dumps(summary))
    return run_dir


def _rows(count, coverage, points):
    return [
        {"image_id": f"{'val' if index % 2 else 'test'}/{index:03d}-20260526",
         "coverage": coverage, "action_points": points,
         "execution_length_px": 1000.0, "sweep_length_px": 900.0,
         "transfer_length_px": 100.0, "turn_count": 3,
         "contact_switch_count": 4, "predicted_execution_time_s": 12.0,
         "plan_time_s": 0.5}
        for index in range(1, count + 1)
    ]


def _summary(title, coverage, points):
    return {"title": title, "corpus_coverage": coverage,
            "mean_image_coverage": coverage, "action_points": points,
            "segments": 8, "route_internal_breaks": 0,
            "execution_length_px": 8000.0, "selection_counts": {}}


class SceneGroupTests(unittest.TestCase):
    def test_groups_come_from_the_dataset_artifact(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "dataset"
            dataset.mkdir()
            (dataset / "scene_groups.json").write_text(json.dumps(
                {"provenance": {"threshold_iou": 0.45},
                 "groups": {"val/001-20260526": "g001",
                            "test/002-20260526": "g001",
                            "val/003-20260526": "g002"}}
            ))
            run_dir = _write_run(root, "E00", "r1", [], _summary("a", 0.8, 80),
                                 dataset_path=str(dataset))
            groups = _scene_groups(run_dir)
            self.assertEqual(groups["test/002-20260526"], "g001")

    def test_missing_grouping_returns_none(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = _write_run(root, "E00", "r1", [], _summary("a", 0.8, 80),
                                 dataset_path=str(root / "nowhere"))
            self.assertIsNone(_scene_groups(run_dir))


class BootstrapIntervalTests(unittest.TestCase):
    def test_deterministic_for_a_fixed_seed(self):
        diffs = [1.0, 2.0, 3.0, 4.0]
        groups = ["g1", "g1", "g2", "g2"]
        first = _bootstrap_interval(diffs, groups)
        second = _bootstrap_interval(diffs, groups)
        self.assertEqual(first, second)

    def test_interval_brackets_a_consistent_shift(self):
        diffs = [0.5] * 40
        groups = [f"g{index % 4}" for index in range(40)]
        low, high = _bootstrap_interval(diffs, groups)
        self.assertLessEqual(low, 0.5)
        self.assertGreaterEqual(high, 0.5)

    def test_single_group_interval_is_degenerate(self):
        low, high = _bootstrap_interval([2.0, 2.0], ["only", "only"])
        self.assertEqual((low, high), (2.0, 2.0))


class CompareOutputTests(unittest.TestCase):
    def _compare(self, root, exp_ids):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            compare_experiments(exp_ids=exp_ids, repo_root=root)
        return buffer.getvalue()

    def test_paired_table_uses_scene_groups(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "dataset"
            dataset.mkdir()
            groups = {
                f"{'val' if index % 2 else 'test'}/{index:03d}-20260526":
                    f"g{index // 2}"
                for index in range(1, 9)
            }
            (dataset / "scene_groups.json").write_text(
                json.dumps({"provenance": {}, "groups": groups})
            )
            _write_run(root, "E00", "r1", _rows(8, 0.80, 10),
                       _summary("a", 0.8, 80), str(dataset))
            _write_run(root, "E01", "r2", _rows(8, 0.85, 12),
                       _summary("b", 0.85, 96), str(dataset))
            out = self._compare(root, ["E00", "E01"])
            self.assertIn("paired per-image differences (E01 - E00)", out)
            self.assertIn("grouped-bootstrap 95% interval", out)
            self.assertIn("scene group (dataset scene_groups.json)", out)
            # 8 images mapped by index//2 yield 5 distinct groups.
            self.assertIn("groups=5", out)
            lines = [line for line in out.splitlines() if line.startswith("coverage")]
            self.assertTrue(lines)
            self.assertIn("8", lines[0])

    def test_paired_table_degrades_without_grouping(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_run(root, "E00", "r1", _rows(8, 0.80, 10),
                       _summary("a", 0.8, 80), str(root / "nowhere"))
            _write_run(root, "E01", "r2", _rows(8, 0.85, 12),
                       _summary("b", 0.85, 96), str(root / "nowhere"))
            out = self._compare(root, ["E00", "E01"])
            self.assertIn("no scene_groups.json", out)
            self.assertIn("single image", out)


if __name__ == "__main__":
    unittest.main()
