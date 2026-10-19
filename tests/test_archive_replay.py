"""Archive-replay anchor: the recorded E00 numbers must be reproducible
from the current code and the current dataset (audit finding I2).

No test referenced ``results/`` at all, so "tests pass" and "the archived
numbers still reproduce" were two unrelated facts. This test closes that
gap the same way the golden contract test does: it freezes a few rows of a
real archived run together with the sha256 of the inputs that produced
them, replays those inputs through the REAL runner, and demands exact
equality. A deliberate behaviour change must regenerate this anchor (and
say so), exactly like the golden fixtures.

The pinned run is the E00 of record. It was first pinned to
``20261017-080541`` -- the first run produced after the spiral accounting
fix (candidates.py): the spiral family used to export a chord polygon
instead of its own sweep, which excluded it from the coverage gate. The
2026-10-18 keep-latest cleanup moved the pin to ``20261018-004126`` (the
behaviour-identical successor: identical on every per_image column and
every summary field except ``plan_time_s``) and removed the runs it
replaced, including the pre-spiral-fix ``20261009-080921``; the pre-fix
numbers remain quoted in docs/spiral_accounting_fix_20261017.md.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from PRISM.runtime.runner import run_experiment

_REPO_ROOT = Path(__file__).resolve().parents[1]
# The pinned run is the E00 of record (keep-latest cleanup, 2026-10-18:
# only the newest run per experiment is kept on disk). The runs it replaced
# -- 20261017-080541 (behaviour-identical to this one, only plan_time_s
# differs) and the pre-spiral-fix 20261009-080921 -- were removed; the
# pre-fix numbers remain quoted in docs/spiral_accounting_fix_20261017.md.
_RUN_ID = "20261018-004126"
_RUN_DIR = _REPO_ROOT / "results" / "E00" / "runs" / _RUN_ID
_DATASET = _REPO_ROOT / "data" / "mask_64B"

# (image_id, mask sha256 at run time, frozen per_image row)
_FROZEN = [
    (
        "val/179-20260811",
        "6a1e8289f1de8e9ea94dda75f3671d22300cdf3de73ea31784c5a678758ecd0e",
        {
            "routes": 2,
            "action_points": 2,
            "segments": 2,
            "route_internal_breaks": 0,
            "dirt_px": 1188719,
            "covered_px": 1180039,
            "coverage": 0.992698,
            "execution_length_px": 29752.455,
            "sweep_length_px": 29752.455,
            "transfer_length_px": 0.0,
            "turn_count": 15,
            "contact_switch_count": 2,
            "predicted_execution_time_s": 125.509821,
            "dropped_subthreshold_area_px": 410,
            "dropped_subthreshold_component_count": 6,
        },
    ),
    (
        "test/050-20260604",
        "03bf27ff9942ae8106756cac450b86ad11936531c4c2921a251064f1b56a9454",
        {
            "routes": 1,
            "action_points": 1,
            "segments": 1,
            "route_internal_breaks": 0,
            "dirt_px": 6225918,
            "covered_px": 6213047,
            "coverage": 0.997933,
            "execution_length_px": 89757.197,
            "sweep_length_px": 89757.197,
            "transfer_length_px": 0.0,
            "turn_count": 15,
            "contact_switch_count": 1,
            "predicted_execution_time_s": 365.278788,
            "dropped_subthreshold_area_px": 360,
            "dropped_subthreshold_component_count": 4,
        },
    ),
    (
        "val/001-20260526",
        "6cbc9819a37038de5f0d0ebc4e19cf45615ee896b143bf957f8d3f35f7b1b72f",
        {
            "routes": 1,
            "action_points": 1,
            "segments": 1,
            "route_internal_breaks": 0,
            "dirt_px": 2549782,
            "covered_px": 2510755,
            "coverage": 0.984694,
            "execution_length_px": 103550.941,
            "sweep_length_px": 103550.941,
            "transfer_length_px": 0.0,
            "turn_count": 50,
            "contact_switch_count": 1,
            "predicted_execution_time_s": 434.453765,
            "dropped_subthreshold_area_px": 1239,
            "dropped_subthreshold_component_count": 23,
        },
    ),
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


pytestmark = pytest.mark.skipif(
    not (_RUN_DIR / "per_image.csv").is_file() or not _DATASET.is_dir(),
    reason="pinned E00 run or dataset missing",
)


def test_pinned_run_inputs_are_unchanged():
    provenance = json.loads((_RUN_DIR / "provenance.json").read_text(encoding="utf-8"))
    recorded = provenance["input_sha256"]
    for image_id, sha, _row in _FROZEN:
        assert sha != "REPLACED", f"frozen sha256 missing for {image_id}"
        mask_path = _DATASET / f"{image_id}.png"
        assert mask_path.is_file(), f"dataset lost {image_id}"
        assert _sha256(mask_path) == sha, (
            f"{image_id} changed since the pinned run; the frozen rows no "
            "longer describe this dataset"
        )
        assert recorded.get(image_id) == sha


def test_archived_rows_reproduce_through_the_real_runner(tmp_path):
    # A miniature dataset holding exactly the pinned masks, so the REAL
    # runner (not a reimplementation) produces the numbers.
    dataset = tmp_path / "dataset"
    for image_id, _sha, _row in _FROZEN:
        split, stem = image_id.split("/")
        target = dataset / split / f"{stem}.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_DATASET / f"{image_id}.png", target)
    config_dir = tmp_path / "config"
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "config-REPLAY-anchor.yaml").write_text(
        "title: archive replay anchor\n"
        f"dataset:\n  path: {dataset}\n  splits: [val, test]\n"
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
        exp_id="REPLAY",
        config_dir=config_dir,
        repo_root=tmp_path,
        run_id="anchor",
    )
    with (run_dir / "per_image.csv").open(newline="", encoding="utf-8") as handle:
        rows = {row["image_id"]: row for row in csv.DictReader(handle)}
    for image_id, _sha, expected in _FROZEN:
        row = rows[image_id]
        for key, value in expected.items():
            recorded = row[key]
            if isinstance(value, float):
                assert float(recorded) == pytest.approx(value, abs=1e-6), (
                    f"{image_id}.{key}: {recorded} != frozen {value}"
                )
            else:
                assert int(recorded) == value, (
                    f"{image_id}.{key}: {recorded} != frozen {value}"
                )
