"""Corpus-driver tests for the closed-loop arms (audit I7).

The budget table, its unknown-image fallback and the driver's error paths
had no direct guard, so a mistake in the budget source would only surface
as a wrong ``stop_reason`` column in the archived results.
"""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from PRISM.system.loop_corpus import _e00_budget_table, run_loop_corpus


def _write_mask(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((array * 255).astype(np.uint8)).save(path)


def _disk(size: int = 360, radius: int = 110):
    yy, xx = np.mgrid[:size, :size]
    return ((xx - size // 2) ** 2 + (yy - size // 2) ** 2) <= radius**2


def _large_disk(size: int = 1200, radius: int = 480):
    """Big enough that one core-only pass leaves far more than the stop
    threshold behind, so the budget (not the threshold) ends the loop."""

    yy, xx = np.mgrid[:size, :size]
    return ((xx - size // 2) ** 2 + (yy - size // 2) ** 2) <= radius**2


class BudgetTableTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.csv_path = self.root / "per_image.csv"
        with self.csv_path.open("w", newline="", encoding="utf-8") as handle:
            handle.write(
                "image_id,predicted_execution_time_s\n"
                "val/001-20260526,100.0\n"
                "test/050-20260604,50.0\n"
            )

    def tearDown(self):
        self._tmp.cleanup()

    def test_table_is_keyed_by_stem_with_the_multiplier(self):
        budgets = _e00_budget_table(self.csv_path)
        self.assertEqual(
            budgets, {"001-20260526": 200.0, "050-20260604": 100.0}
        )

    def test_empty_table_raises(self):
        empty = self.root / "empty.csv"
        empty.write_text("image_id,predicted_execution_time_s\n", encoding="utf-8")
        with self.assertRaises(FileNotFoundError):
            _e00_budget_table(empty)


class LoopCorpusDriverTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.dataset = self.root / "dataset"
        self.results = self.root / "results"
        _write_mask(self.dataset / "val" / "zzz-A.png", _large_disk())

    def tearDown(self):
        self._tmp.cleanup()

    def test_unknown_image_falls_back_to_twice_the_mean(self):
        # The image is absent from the injected table, so its budget is
        # twice the corpus mean (0.1 s here). Round 0 already costs more
        # than that, so the loop must stop on the budget -- the observable
        # signature of the fallback path.
        run_dir = run_loop_corpus(
            "I2",
            mask_root=self.dataset,
            splits="val",
            results_root=self.results,
            budget_table={"somebody-else": 0.1},
        )
        with (run_dir / "per_image.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["stop_reason"], "budget")
        self.assertEqual(int(rows[0]["rounds"]), 1)
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        protocol = summary["protocol"]
        self.assertEqual(protocol["budget_multiplier_of_e00_one_shot"], 2.0)
        self.assertEqual(protocol["max_rounds"], 6)

    def test_unknown_method_raises(self):
        with self.assertRaises(ValueError):
            run_loop_corpus("NOPE", results_root=self.results)


if __name__ == "__main__":
    unittest.main()
