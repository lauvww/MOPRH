"""Runner <-> evaluator numerical anchor (audit finding I1/I8).

The common evaluator's cross-check used to be a source-code copy of the
runner's footprint logic living inside the test file: it could only catch
drift between the evaluator and the copy, never drift inside the runner
itself. These tests close that hole by running the REAL runner over a
miniature dataset and comparing every recorded number against the common
evaluator computed on the same routes, then recomputing the summary
aggregates independently from the recorded rows.
"""

from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from PRISM.runtime.config_loader import resolve_experiment
from PRISM.runtime.runner import run_experiment
from PRISM.system.evaluate import evaluate_routes
from PRISM.utils.planner import action_routes_for_mask

_CALIBRATION = {
}
def _write_mask(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((array * 255).astype(np.uint8)).save(path)


def _blob(size: int = 360, radius: int = 110):
    yy, xx = np.mgrid[:size, :size]
    return ((xx - size // 2) ** 2 + (yy - size // 2) ** 2) <= radius**2


def _band(size: int = 360):
    mask = np.zeros((size, size), dtype=bool)
    mask[150:210, 40:320] = True
    return mask


@pytest.fixture(scope="module")
def mini_run():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        dataset = root / "dataset"
        _write_mask(dataset / "val" / "001-A.png", _blob())
        _write_mask(dataset / "val" / "002-A.png", _band())
        _write_mask(dataset / "test" / "003-A.png", np.zeros((360, 360), bool))
        config_dir = root / "config"
        config_dir.mkdir(parents=True, exist_ok=True)
        (config_dir / "config-TESTANCHOR-anchor.yaml").write_text(
            "title: runner/evaluator anchor\n"
            "dataset:\n"
            f"  path: {dataset}\n"
            "  splits: [val, test]\n"
            "action_points:\n"
            "  mode: hardware_aware\n"
            "  hardware_profile: PROVISIONAL_SIMULATION_30MM_0P20MM_PER_PX\n"
            "  tool_effective_coverage_diameter_mm: 30.0\n"
            "  deployment_mm_per_px: 0.2\n"
            "  route_overlap_ratio: 0.2\n"
            "  min_actionable_dirt_area_mm2: 8.0\n"
            "  route_processing_max_size: 1024\n",
            encoding="utf-8",
        )
        run_dir = run_experiment(
            exp_id="TESTANCHOR",
            config_dir=config_dir,
            repo_root=root,
            run_id="anchor",
        )
        yield root, run_dir


def _rows(run_dir: Path):
    with (run_dir / "per_image.csv").open(newline="", encoding="utf-8") as handle:
        return {row["image_id"]: row for row in csv.DictReader(handle)}


class TestRunnerMatchesEvaluator:
    def test_recorded_numbers_equal_common_evaluator(self, mini_run):
        root, run_dir = mini_run
        settings = resolve_experiment("TESTANCHOR", root / "config").settings
        rows = _rows(run_dir)
        assert set(rows) == {"val/001-A", "val/002-A", "test/003-A"}
        for image_id, row in rows.items():
            mask = np.array(Image.open(root / "dataset" / f"{image_id}.png")) > 0
            routes = action_routes_for_mask(mask, settings)
            metrics = evaluate_routes(routes, mask, settings)
            assert int(row["routes"]) == metrics["route_count"]
            assert int(row["action_points"]) == metrics["action_points"]
            assert int(row["dirt_px"]) == metrics["dirt_px"]
            assert int(row["covered_px"]) == metrics["covered_px"]
            assert float(row["coverage"]) == pytest.approx(metrics["coverage"], abs=1e-6)
            assert float(row["execution_length_px"]) == pytest.approx(
                metrics["execution_length_px"], abs=1e-3
            )
            assert float(row["sweep_length_px"]) == pytest.approx(
                metrics["sweep_length_px"], abs=1e-3
            )
            assert float(row["transfer_length_px"]) == pytest.approx(
                metrics["transfer_length_px"], abs=1e-3
            )
            assert int(row["turn_count"]) == metrics["turn_count"]
            assert int(row["contact_switch_count"]) == metrics["contact_switch_count"]
            assert float(row["predicted_execution_time_s"]) == pytest.approx(
                metrics["predicted_execution_time_s"], abs=1e-6
            )

    def test_summary_aggregates_recomputed_from_rows(self, mini_run):
        _root, run_dir = mini_run
        rows = list(_rows(run_dir).values())
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        nonempty = [r for r in rows if int(r["dirt_px"]) > 0]
        assert summary["images"] == len(rows)
        assert summary["nonempty_images"] == len(nonempty)
        assert summary["action_points"] == sum(int(r["action_points"]) for r in rows)
        assert summary["segments"] == sum(int(r["segments"]) for r in rows)
        assert summary["route_internal_breaks"] == sum(
            int(r["route_internal_breaks"]) for r in rows
        )
        assert summary["turn_count"] == sum(int(r["turn_count"]) for r in rows)
        assert summary["contact_switch_count"] == sum(
            int(r["contact_switch_count"]) for r in rows
        )
        assert summary["dirt_px"] == sum(int(r["dirt_px"]) for r in rows)
        assert summary["covered_px"] == sum(int(r["covered_px"]) for r in rows)
        assert summary["corpus_coverage"] == pytest.approx(
            sum(int(r["covered_px"]) for r in rows)
            / max(1, sum(int(r["dirt_px"]) for r in rows)),
            abs=1e-6,
        )
        assert summary["mean_image_coverage"] == pytest.approx(
            float(np.mean([float(r["coverage"]) for r in nonempty])), abs=1e-6
        )
        assert summary["execution_length_px"] == pytest.approx(
            sum(float(r["execution_length_px"]) for r in rows), abs=1e-3
        )
        assert summary["predicted_execution_time_s"] == pytest.approx(
            sum(float(r["predicted_execution_time_s"]) for r in rows), abs=1e-6
        )
