"""Corpus driver for the sequencing-input comparison (stage 1).

``main.py run`` remains the one runner for PRISM's own arms. The three-way
comparison in :mod:`PRISM.system.ordering_ablation` is not a configurable arm:
it swaps the *input representation* every arm is given, which no settings
override can express. Like the external-baseline driver in
``PRISM.system.corpus``, this module is therefore a thin loop that writes
artifacts in the runner's shape, and computes nothing itself -- every number
comes from ``ordering_ablation``, which in turn takes its costs from the frozen
execution model.

Artifacts under ``results/ordering_representation/<run_id>/``:

    per_image.csv     one row per image, one block of columns per arm
    per_arm.csv       one row per (image, arm): the full detail
    summary.json      per-arm aggregates plus the run's settings snapshot
    provenance.json   commit, code-dirty flag, input sha256, settings

Usage::

    python -m PRISM.system.ordering_corpus --images val/001-20260526,...

The driver reports; it never stamps a verdict.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
from PIL import Image

from PRISM.runtime.config_loader import resolve_experiment
from PRISM.system.decision_settings import resolve_decision_settings
from PRISM.system.ordering_ablation import (
    ARMS,
    CANDIDATE_LEVEL_ARM,
    run_ablation,
    summarize,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]

#: The six validation masks this comparison was specified on. Kept here (not in
#: a config) because they are the *sample* of an input-representation study,
#: not an experiment arm.
DEFAULT_IMAGES = (
    "val/001-20260526",
    "val/017-20260528",
    "val/018-20260528",
    "val/064-20260604",
    "val/185-20260811",
    "val/200-20260826",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_state(repo_root: Path) -> Dict[str, object]:
    try:
        commit = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "-C", str(repo_root), "status", "--porcelain"],
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout.strip()
        )
    except (OSError, subprocess.SubprocessError):
        commit, dirty = "uninitialized", False
    return {"commit": commit or "uninitialized", "dirty": dirty}


def _load_mask(dataset_root: Path, image_id: str) -> np.ndarray:
    path = dataset_root / f"{image_id}.png"
    if not path.is_file():
        raise FileNotFoundError(f"mask not found: {path}")
    return np.array(Image.open(path).convert("L")) > 127


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", default="E00", help="Experiment id whose settings to use")
    parser.add_argument(
        "--images",
        default=",".join(DEFAULT_IMAGES),
        help="Comma-separated image ids relative to the dataset split",
    )
    parser.add_argument("--run-id", default="")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--checkpoint",
        default=str(_REPO_ROOT / "checkpoints" / "ATSP" / "epoch_199.ckpt"),
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    experiment = resolve_experiment(args.exp, _REPO_ROOT / "config")
    settings = experiment.settings
    decision = resolve_decision_settings({}, settings)
    dataset_root = Path(str(experiment.dataset_path))

    image_ids = [item.strip() for item in str(args.images).split(",") if item.strip()]
    images = []
    hashes = {}
    for image_id in image_ids:
        mask = _load_mask(dataset_root, image_id)
        images.append((image_id, mask))
        hashes[image_id] = _sha256(dataset_root / f"{image_id}.png")

    run_id = args.run_id or datetime.now().strftime("%Y%m%d-%H%M%S")
    output = _REPO_ROOT / "results" / "ordering_representation" / run_id
    output.mkdir(parents=True, exist_ok=True)

    results = run_ablation(
        images,
        settings,
        checkpoint_path=args.checkpoint,
        decision=decision,
        seed=int(args.seed),
    )

    arm_names = list(ARMS) + [CANDIDATE_LEVEL_ARM]
    with (output / "per_arm.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "image_id",
                "arm",
                "legal",
                "legality_note",
                "comparable",
                "total_time_s",
                "transfer_time_s",
                "internal_time_s",
                "execution_length_px",
                "order",
            ],
        )
        writer.writeheader()
        for result in results:
            for arm in result.arms:
                writer.writerow({"image_id": result.image_id, **arm.as_row()})

    with (output / "per_image.csv").open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "image_id",
            "targets",
            "target_level_nodes",
            "pool_candidates",
        ]
        for name in arm_names:
            fieldnames.extend(
                [
                    f"{name}__legal",
                    f"{name}__total_time_s",
                    f"{name}__transfer_time_s",
                    f"{name}__execution_length_px",
                ]
            )
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            row: Dict[str, object] = {
                "image_id": result.image_id,
                "targets": result.target_count,
                "target_level_nodes": result.candidate_count,
                "pool_candidates": result.pool_candidate_count,
            }
            for name in arm_names:
                arm = result.arm(name)
                row[f"{name}__legal"] = "" if arm is None else arm.legal
                row[f"{name}__total_time_s"] = (
                    "" if arm is None else round(arm.total_time_s, 6)
                )
                row[f"{name}__transfer_time_s"] = (
                    "" if arm is None else round(arm.transfer_time_s, 6)
                )
                row[f"{name}__execution_length_px"] = (
                    "" if arm is None else round(arm.execution_length_px, 6)
                )
            writer.writerow(row)

    summary = {
        "experiment": args.exp,
        "run_id": run_id,
        "seed": int(args.seed),
        "image_count": len(results),
        "images": list(image_ids),
        "arms": summarize(results),
        "notes": [
            "One shared yardstick: a target-level decision problem with the "
            "arbiter's chosen candidate, real exit->entry transition times, "
            "cleaning billed once, open path. Only the ORDER differs per arm.",
            f"{CANDIDATE_LEVEL_ARM} is listed for information and is not "
            "comparable to the three target-level arms: it also chooses which "
            "pool member to run, and its objective does not include candidate "
            "cleaning time, so its total is not comparable.",
            "distance_kind = straight_line_geometric_lower_bound: PRISM has no "
            "collision-aware inter-target planner.",
            "Training never saw a duration tensor (no 'dur' key in the "
            "checkpoint), so the policy did not learn time. At inference the "
            "frozen cost model's transition TIME is fed to the encoder's cost "
            "slot; that is an inference-time input, not learned behaviour. "
            "See docs/input_representation_fix.md section 1.1.",
        ],
        "decision": decision.as_dict(),
        "settings": settings.as_dict(),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )

    provenance = {
        "prism": _git_state(_REPO_ROOT),
        "checkpoint": {
            "path": str(args.checkpoint),
            "sha256": _sha256(Path(args.checkpoint)),
        },
        "dataset_root": str(dataset_root),
        "input_sha256": hashes,
        "settings": settings.as_dict(),
        "totals": {
            block["arm"]: block["total_time_s"] for block in summary["arms"]
        },
    }
    (output / "provenance.json").write_text(
        json.dumps(provenance, indent=2, default=str), encoding="utf-8"
    )

    print(f"wrote {output}")
    for block in summary["arms"]:
        print(
            f"  {block['arm']:24s} legal {block['legal_images']}/{block['images']}"
            f"  total {block['total_time_s']:12.3f}s"
            f"  rel {block['relative_to_greedy']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
