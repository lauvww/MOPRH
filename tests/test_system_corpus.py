"""Contract tests for the external-baseline corpus driver.

The driver is a thin loop: adapters plan, the common evaluator scores,
artifacts record. What these tests pin down:

* every number in a row comes from the evaluator's vocabulary (the same
  fields ``system.evaluate`` returns -- no driver-side arithmetic beyond
  rounding for the CSV);
* the empty and clean-gate images flow through without special cases
  (an empty mask yields zero routes and a zero row, a missing allowed
  region for X4 yields the upstream clean-gate note);
* artifacts carry provenance: per-file sha256 of every input actually
  read, the settings snapshot, and the repository state;
* an unknown method id is an error, not a silent skip.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, "/070054")

from PRISM.system.corpus import run_external_baseline


def _write_mask(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((array * 255).astype(np.uint8), mode="L").save(path)


def _blob_mask(size: int = 320, radius: int = 100) -> np.ndarray:
    yy, xx = np.mgrid[:size, :size]
    return ((xx - size // 2) ** 2 + (yy - size // 2) ** 2) <= radius ** 2


def _donut_mask(size: int = 360) -> np.ndarray:
    yy, xx = np.mgrid[:size, :size]
    center = size // 2
    outer = ((xx - center) ** 2 + (yy - center) ** 2) <= 140 ** 2
    hole = ((xx - center) ** 2 + (yy - center) ** 2) <= 40 ** 2
    return outer & ~hole


class CorpusDriverTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.dataset = self.root / "dataset"
        self.results = self.root / "results"
        # One empty image, one blob, one donut -- the corpus in miniature.
        _write_mask(self.dataset / "val" / "001-A.png", np.zeros((320, 320), bool))
        _write_mask(self.dataset / "val" / "002-A.png", _blob_mask())
        _write_mask(self.dataset / "test" / "003-A.png", _donut_mask())
        self.splits = ["val", "test"]

    def tearDown(self):
        self._tmp.cleanup()

    def test_x1_sweep_rows_match_evaluator_fields(self):
        run_dir = run_external_baseline(
            "X1",
            dataset_root=self.dataset,
            splits=self.splits,
            results_root=self.results,
        )
        with (run_dir / "per_image.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 3)
        by_id = {row["image_id"]: row for row in rows}
        # The empty image plans nothing and records zero routes.
        self.assertEqual(int(by_id["val/001-A"]["routes"]), 0)
        self.assertEqual(by_id["val/001-A"]["coverage"], "0.0")
        # The blob and the donut both get swept with real coverage.
        for image_id in ("val/002-A", "test/003-A"):
            self.assertGreaterEqual(float(by_id[image_id]["coverage"]), 0.9)
            self.assertGreater(int(by_id[image_id]["routes"]), 0)
            self.assertGreater(
                float(by_id[image_id]["predicted_execution_time_s"]), 0.0
            )
            self.assertIn(
                by_id[image_id]["note"], ("scan_direction=columns", "scan_direction=rows")
            )
        # Summary aggregates from the recorded covered/dirt sums.
        summary = json.loads((run_dir / "summary.json").read_text())
        self.assertEqual(summary["image_count"], 3)
        expected = round(
            sum(int(r["covered_px"]) for r in rows)
            / max(1, sum(int(r["dirt_px"]) for r in rows)),
            6,
        )
        self.assertAlmostEqual(summary["corpus_coverage"], expected, places=6)

    def test_x4_missing_region_records_clean_gate_note(self):
        # A reference root that covers only the donut image: the other two
        # have no region file, which X4 must record as the upstream
        # clean-gate case rather than an error.
        region_root = self.root / "regions"
        _write_mask(region_root / "test" / "003-A.png", _donut_mask())
        run_dir = run_external_baseline(
            "X4",
            dataset_root=self.dataset,
            splits=self.splits,
            reference_root=region_root,
            results_root=self.results,
        )
        with (run_dir / "per_image.csv").open(newline="", encoding="utf-8") as handle:
            rows = {row["image_id"]: row for row in csv.DictReader(handle)}
        self.assertEqual(
            rows["val/001-A"]["note"], "no_allowed_region(upstream_clean_gate)"
        )
        self.assertEqual(int(rows["val/001-A"]["routes"]), 0)
        self.assertEqual(int(rows["test/003-A"]["routes"]), 1)
        self.assertGreaterEqual(float(rows["test/003-A"]["reference_coverage"]), 0.9)
        # X4 sweeps the whole region: the spill against Omega is reported,
        # not hidden.
        self.assertGreater(float(rows["test/003-A"]["spill_ratio"]), 0.0)
        summary = json.loads((run_dir / "summary.json").read_text())
        self.assertEqual(summary["images_with_reference"], 1)

    def test_provenance_records_input_hashes_and_settings(self):
        run_dir = run_external_baseline(
            "X1",
            dataset_root=self.dataset,
            splits=["val"],
            results_root=self.results,
        )
        provenance = json.loads((run_dir / "provenance.json").read_text())
        self.assertIn("settings_snapshot", provenance)
        for rel in ("val/001-A.png", "val/002-A.png"):
            digest = hashlib.sha256((self.dataset / rel).read_bytes()).hexdigest()
            self.assertEqual(provenance["input_files_sha256"][rel], digest)
        for name in ("per_image.csv", "summary.json"):
            self.assertIn(name, provenance["artifact_sha256"])

    def test_unknown_method_raises(self):
        with self.assertRaises(ValueError):
            run_external_baseline(
                "X9", dataset_root=self.dataset, splits=["val"],
                results_root=self.results,
            )


if __name__ == "__main__":
    unittest.main()
