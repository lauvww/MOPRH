"""Archive-replay anchor for the **decision layer**.

What changed and why this file was re-pinned
--------------------------------------------
The old anchor froze rows from an E00 run produced by a monolithic planner that
both *represented* and *decided*. After the representation/decision split, the
runner records representation capacity only (targets, pool size, declared
carrier), and the numbers that used to live in ``per_image.csv`` — coverage,
execution length, transfer, contact switches — are produced by the decision
layer when it chooses a carrier and sequences targets.

Anchoring the runner against the old rows would therefore be pinning a
behaviour that intentionally no longer exists. Instead this test anchors the
layer that now owns those numbers: ``PRISM.system.plan.plan_joint``.

What is asserted
----------------
* the frozen input masks are unchanged (sha256), so the anchor describes this
  dataset and not a lost one;
* replaying those exact masks through the real decision layer reproduces the
  recorded numbers exactly.

The recorded numbers are regenerated deliberately when the decision layer's
behaviour changes; every regeneration must state the reason here.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from PRISM.runtime.config_loader import resolve_experiment
from PRISM.system.decision_settings import resolve_decision_settings
from PRISM.system.evaluate import evaluate_routes
from PRISM.system.plan import plan_joint

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DATASET = _REPO_ROOT / "data" / "mask_64B"

# Re-pinned 2026-12-09 (second time, same day) on the sequencing input change.
#
# The previous pin (this block, coverage 0.9927 / 0.9979 / 0.9847) was taken
# while sequencing priced a target transfer as "distance between bounding-box
# centroids + one contact engagement". Sequencing now uses the route's real
# entry/exit poses, prices the transfer with the frozen model (travel + one
# payable turn + engagement), bills each target's cleaning exactly once, and
# keeps the path open. Because the *order* changes, the absorption outcome
# changes: a target may be swept earlier by a neighbour's footprint and thus
# absorbed, so the number of surviving action points moves.
#
# What did NOT change is the point of this anchor: route count, dirt area and
# footprint coverage are byte-identical to the previous pin on all three masks
# (0.9927 / 0.9979 / 0.9847). Only `action_points` moved (19->2, 5->6), which is
# exactly the quantity absorption governs. If coverage had moved, this would be
# a representation or arbitration change, not a sequencing one -- and the note
# would have to say that instead.
_FROZEN = [
    (
        "val/179-20260811",
        "6a1e8289f1de8e9ea94dda75f3671d22300cdf3de73ea31784c5a678758ecd0e",
        {
            "routes": 8,
            "action_points": 6,
            "dirt_px": 1188719,
            "covered_px": 1180039,
        },
    ),
    (
        "test/050-20260604",
        "03bf27ff9942ae8106756cac450b86ad11936531c4c2921a251064f1b56a9454",
        {
            "routes": 1,
            "action_points": 1,
            "dirt_px": 6225918,
            "covered_px": 6213047,
        },
    ),
    (
        "val/001-20260526",
        "6cbc9819a37038de5f0d0ebc4e19cf45615ee896b143bf957f8d3f35f7b1b72f",
        {
            "routes": 21,
            "action_points": 2,
            "dirt_px": 2549782,
            "covered_px": 2510755,
        },
    ),
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load(image_id: str) -> np.ndarray:
    return np.array(Image.open(_DATASET / f"{image_id}.png")) > 0


pytestmark = pytest.mark.skipif(
    not _DATASET.is_dir(), reason="dataset missing"
)


def test_frozen_inputs_are_unchanged():
    for image_id, sha, _row in _FROZEN:
        mask_path = _DATASET / f"{image_id}.png"
        assert mask_path.is_file(), f"dataset lost {image_id}"
        assert _sha256(mask_path) == sha, (
            f"{image_id} changed since the anchor was recorded; the frozen rows "
            "no longer describe this dataset"
        )


@pytest.mark.parametrize("image_id,sha,expected", _FROZEN, ids=lambda v: str(v)[:24])
def test_decision_layer_reproduces_the_anchor(image_id, sha, expected):
    experiment = resolve_experiment("E00", _REPO_ROOT / "config")
    decision = resolve_decision_settings({}, experiment.settings)
    mask = _load(image_id)
    routes, _decisions = plan_joint(mask, experiment.settings, decision)

    metrics = evaluate_routes(
        routes,
        mask,
        experiment.settings,
        execution_model=decision.execution_model,
    )
    produced = {
        "routes": int(metrics["route_count"]),
        "action_points": int(metrics["action_points"]),
        "dirt_px": int(metrics["dirt_px"]),
        "covered_px": int(metrics["covered_px"]),
    }
    assert produced == expected, (
        f"{image_id}: decision layer drift; produced {produced}, frozen {expected}. "
        "A deliberate behaviour change must re-pin this anchor and say why."
    )


def test_anchor_records_come_from_the_decision_layer_not_the_runner():
    """The runner has no coverage column; the decision layer owns it."""

    experiment = resolve_experiment("E00", _REPO_ROOT / "config")
    mask = _load("test/050-20260604")
    decision = resolve_decision_settings({}, experiment.settings)
    routes, decisions = plan_joint(mask, experiment.settings, decision)
    assert routes, "decision layer produced no routes"
    assert decisions, "decision layer produced no per-target decisions"
    # Every target decision names a pool member it chose.
    for item in decisions:
        assert 0 <= item.chosen < max(1, len(item.scores))
        assert item.scores[item.chosen].feasible
