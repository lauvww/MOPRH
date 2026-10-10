"""Corpus driver for external baselines (plan 4.2 X1/X3/X4, 6.1/6.3).

``main.py run`` is and stays the one runner for PRISM's own arms. External
baselines are different planners -- they cannot be expressed as settings
overrides, so they live in ``system/baselines/`` as adapters and are swept
over the corpus by THIS module, not by the PRISM runner. The driver is a
thin loop: for every image it asks the adapter for routes and hands them
to the common evaluator (``system.evaluate``), which is the single source
of every number. Nothing here re-implements scoring, costing or geometry.

Artifacts mirror the PRISM runner's shape (``per_image.csv`` /
``summary.json`` / ``provenance.json`` under
``results/external_baselines/<method>/runs/<timestamp>/``) so the same
analysis and compare tooling can join external rows to PRISM rows by
``image_id``. Provenance records the code state, the resolved settings,
the dataset root and a per-file sha256 of every input mask actually read,
following the repo's reproducibility discipline.

Reference masks are optional and read-only audit inputs: the allowed
cleaning region Omega (spill, plan 6.3) and, if given, a ground-truth
root (GT coverage, offline evaluation only). The planning path never sees
either -- the adapters plan from the dirt mask alone, exactly as the
contract requires.

Usage: ``python -m PRISM.system.corpus X1 [--reference-root DIR]
[--gt-root DIR] [--dataset-root DIR] [--splits val,test]``. The program
computes and records; it never stamps a verdict.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
from PIL import Image

from PRISM.runtime.config_loader import resolve_experiment
from PRISM.system.baselines.bcd import plan_boustrophedon
from PRISM.system.baselines.full_basin import plan_full_basin_from_path
from PRISM.system.evaluate import evaluate_routes

from .baselines.full_basin import load_allowed_region_mask

logger = logging.getLogger("PRISM.system.corpus")

_REPO_ROOT = Path(__file__).resolve().parents[1]

# Method registry. Every entry declares which input the adapter plans from
# ("dirt" or "region") and the planning callable. The Krupke adapter (X3)
# is imported lazily inside a wrapper because its external dependency tree
# may be absent; the other adapters have no external dependencies.
_METHODS: Dict[str, Dict[str, object]] = {
    "X1": {
        "plans_from": "dirt",
        "plan": plan_boustrophedon,
        "description": "BCD decomposition + boustrophedon (Choset 2000, adaptation)",
    },
    "X3": {
        "plans_from": "dirt",
        "plan": "krupke_lazy",
        "description": (
            "Krupke ALENEX24 turn-cost coverage planner (authors' code, "
            "HiGHS/networkx backend port; LNS improvement layers off)"
        ),
    },
    "X4": {
        "plans_from": "region",
        "plan": plan_full_basin_from_path,
        "description": "full-basin boustrophedon over the allowed region",
    },
}


def _plan_krupke_lazy(mask, settings):
    from PRISM.system.baselines.krupke import plan_krupke

    return plan_krupke(mask, settings)

_PER_IMAGE_FIELDS = [
    "image_id",
    "routes",
    "action_points",
    "dirt_px",
    "covered_px",
    "coverage",
    "footprint_pixels",
    "sweep_length_px",
    "transfer_length_px",
    "turn_count",
    "contact_switch_count",
    "execution_length_px",
    "predicted_execution_time_s",
    "plan_time_s",
    "reference_px",
    "reference_coverage",
    "reference_covered_px",
    "spill_pixels",
    "spill_ratio",
    "gt_px",
    "gt_coverage",
    "gt_covered_px",
    "gt_missed_px",
    "note",
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_binary(path: Path) -> Optional[np.ndarray]:
    """Load a single-channel mask as 2D boolean; None when absent.

    A missing allowed-region file is the upstream clean-gate record
    (nothing was cleanable there), not a broken input.
    """

    if not path.exists():
        return None
    array = np.array(Image.open(path))
    if array.ndim != 2:
        raise ValueError(f"mask must be single-channel 2D, got {array.shape}: {path}")
    return array > 0


def _git_state(repo_root: Path) -> Dict[str, object]:
    """Current commit and dirty flag of the repository, for provenance."""

    def _git(*args: str) -> str:
        return subprocess.run(
            ["git", *args],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    try:
        commit = _git("rev-parse", "HEAD")
        dirty = bool(_git("status", "--porcelain"))
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit = "unknown"
        dirty = True
    return {"prism_commit": commit, "prism_commit_dirty": dirty}


def _method_plan(
    method: Dict[str, object],
    dirt_mask: Optional[np.ndarray],
    region_path: Optional[Path],
    settings,
) -> List[Dict[str, object]]:
    """Plan one image with the registered adapter.

    ``X1``/``X3`` plan from the dirt mask (the same input PRISM receives);
    ``X4`` plans from the allowed-region file. A method that plans from
    the region gets the file path so the adapter can honour the upstream
    clean-gate record (missing file -> no routes). X3's callable is a
    lazy-import wrapper: its external dependency tree may be absent.
    """

    plan: Callable = method["plan"]  # type: ignore[assignment]
    if plan == "krupke_lazy":
        plan = _plan_krupke_lazy
    if method["plans_from"] == "region":
        if region_path is None:
            return []
        return plan(region_path, settings)
    if dirt_mask is None:
        return []
    return plan(dirt_mask, settings)


def run_external_baseline(
    method_id: str,
    *,
    dataset_root: Optional[Path] = None,
    splits: Optional[List[str]] = None,
    settings_experiment: str = "E00",
    reference_root: Optional[Path] = None,
    gt_root: Optional[Path] = None,
    results_root: Optional[Path] = None,
) -> Path:
    """Sweep one external baseline over the corpus and record its numbers.

    ``settings_experiment`` names the PRISM config whose resolved
    ``ActionPointSettings`` supplies the tool calibration and the frozen
    execution cost model -- external baselines run under exactly the same
    tool and controller as the PRISM arms they are compared against.
    """

    if method_id not in _METHODS:
        raise ValueError(
            f"unknown external baseline {method_id!r}; registered: {sorted(_METHODS)}"
        )
    method = _METHODS[method_id]
    exp = resolve_experiment(
        settings_experiment, _REPO_ROOT / "config"
    )
    settings = exp.settings
    dataset_root = Path(
        dataset_root if dataset_root is not None else exp.dataset_path
    )
    splits = list(splits if splits is not None else exp.dataset_splits)
    results_root = Path(
        results_root if results_root is not None else _REPO_ROOT / "results"
    )
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = results_root / "external_baselines" / method_id / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    dataset_hashes: Dict[str, str] = {}
    rows: List[Dict[str, object]] = []
    started = time.perf_counter()
    for split in splits:
        split_dir = dataset_root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"dataset split directory missing: {split_dir}")
        for mask_path in sorted(split_dir.glob("*.png")):
            image_id = f"{split}/{mask_path.stem}"
            rel = f"{split}/{mask_path.name}"
            dataset_hashes[rel] = _sha256(mask_path)
            dirt_mask = _load_binary(mask_path)
            region_path: Optional[Path] = None
            if reference_root is not None:
                region_path = Path(reference_root) / split / mask_path.name
                if region_path.exists():
                    dataset_hashes[f"region/{rel}"] = _sha256(region_path)

            plan_started = time.perf_counter()
            routes = _method_plan(method, dirt_mask, region_path, settings)
            plan_time_s = time.perf_counter() - plan_started

            region_mask = (
                load_allowed_region_mask(region_path)
                if region_path is not None and region_path.exists()
                else None
            )
            gt_mask = None
            if gt_root is not None:
                gt_path = Path(gt_root) / split / mask_path.name
                if gt_path.exists():
                    gt_mask = _load_binary(gt_path)
                    dataset_hashes[f"gt/{rel}"] = _sha256(gt_path)

            if dirt_mask is None:
                raise ValueError(f"could not read input mask: {mask_path}")
            # Every number in the row comes from the common evaluator --
            # once against the dirt mask (the planning-input measure),
            # then against the audit references when they exist.
            metrics = evaluate_routes(routes, dirt_mask, settings)
            region_metrics = (
                evaluate_routes(routes, region_mask, settings, reference_mask=region_mask)
                if region_mask is not None
                else None
            )
            gt_metrics = (
                evaluate_routes(routes, gt_mask, settings, reference_mask=gt_mask)
                if gt_mask is not None
                else None
            )

            note = ""
            if method["plans_from"] == "dirt" and routes:
                directions = sorted(
                    {
                        str(
                            route.get("cleaning_primitive", {}).get(
                                "scan_direction", ""
                            )
                        )
                        for route in routes
                    }
                )
                note = f"scan_direction={'/'.join(directions)}"
            if method["plans_from"] == "region" and region_path is not None and not region_path.exists():
                note = "no_allowed_region(upstream_clean_gate)"

            row = {
                "image_id": image_id,
                "routes": metrics["route_count"],
                "action_points": metrics["action_points"],
                "dirt_px": metrics["dirt_px"],
                "covered_px": metrics["covered_px"],
                "coverage": round(metrics["coverage"], 6),
                "footprint_pixels": metrics["footprint_pixels"],
                "sweep_length_px": round(metrics["sweep_length_px"], 6),
                "transfer_length_px": round(metrics["transfer_length_px"], 6),
                "turn_count": metrics["turn_count"],
                "contact_switch_count": metrics["contact_switch_count"],
                "execution_length_px": round(metrics["execution_length_px"], 6),
                "predicted_execution_time_s": round(
                    metrics["predicted_execution_time_s"], 6
                ),
                "plan_time_s": round(plan_time_s, 6),
                "reference_px": None,
                "reference_coverage": None,
                "spill_pixels": None,
                "spill_ratio": None,
                "gt_px": None,
                "gt_coverage": None,
                "gt_missed_px": None,
                "note": note,
            }
            if region_metrics is not None:
                row.update(
                    {
                        "reference_px": region_metrics["reference_px"],
                        "reference_coverage": round(
                            region_metrics["reference_coverage"], 6
                        ),
                        "reference_covered_px": region_metrics["covered_px"],
                        "spill_pixels": region_metrics["spill_pixels"],
                        "spill_ratio": round(region_metrics["spill_ratio"], 6),
                    }
                )
            if gt_metrics is not None:
                row.update(
                    {
                        "gt_px": gt_metrics["reference_px"],
                        "gt_coverage": round(gt_metrics["reference_coverage"], 6),
                        "gt_covered_px": gt_metrics["covered_px"],
                        "gt_missed_px": int(gt_metrics["reference_px"] or 0)
                        - int(gt_metrics["covered_px"]),
                    }
                )
            rows.append(row)
            logger.info(
                "[%d/%s] %s coverage=%.6f routes=%d plan=%.2fs",
                len(rows),
                "+".join(splits),
                image_id,
                float(row["coverage"]),
                int(row["routes"]),
                plan_time_s,
            )

    total_dirt = sum(int(r["dirt_px"]) for r in rows)
    total_covered = sum(int(r["covered_px"]) for r in rows)
    summary = {
        "method": method_id,
        "description": method["description"],
        "image_count": len(rows),
        "splits": splits,
        "dataset_path": str(dataset_root),
        "settings_experiment": settings_experiment,
        "routes": sum(int(r["routes"]) for r in rows),
        "action_points": sum(int(r["action_points"]) for r in rows),
        "dirt_px": total_dirt,
        "covered_px": total_covered,
        "corpus_coverage": round(total_covered / max(1, total_dirt), 6),
        "sweep_length_px": round(
            sum(float(r["sweep_length_px"]) for r in rows), 6
        ),
        "transfer_length_px": round(
            sum(float(r["transfer_length_px"]) for r in rows), 6
        ),
        "turn_count": sum(int(r["turn_count"]) for r in rows),
        "contact_switch_count": sum(int(r["contact_switch_count"]) for r in rows),
        "execution_length_px": round(
            sum(float(r["execution_length_px"]) for r in rows), 6
        ),
        "predicted_execution_time_s": round(
            sum(float(r["predicted_execution_time_s"]) for r in rows), 6
        ),
        "plan_time_s": round(sum(float(r["plan_time_s"]) for r in rows), 6),
        "wall_time_s": round(time.perf_counter() - started, 3),
    }
    if any(r["reference_px"] is not None for r in rows):
        reference_rows = [r for r in rows if r["reference_px"] is not None]
        total_reference = sum(int(r["reference_px"]) for r in reference_rows)
        total_reference_covered = sum(
            int(r["reference_covered_px"]) for r in reference_rows
        )
        summary.update(
            {
                "reference_px": total_reference,
                "reference_covered_px": total_reference_covered,
                "reference_coverage": round(
                    total_reference_covered / max(1, total_reference), 6
                ),
                "spill_pixels": sum(
                    int(r["spill_pixels"] or 0) for r in reference_rows
                ),
                "images_with_reference": len(reference_rows),
            }
        )
    if any(r["gt_px"] is not None for r in rows):
        gt_rows = [r for r in rows if r["gt_px"] is not None]
        total_gt = sum(int(r["gt_px"]) for r in gt_rows)
        total_gt_covered = sum(int(r["gt_covered_px"]) for r in gt_rows)
        summary.update(
            {
                "gt_px": total_gt,
                "gt_covered_px": total_gt_covered,
                "gt_coverage": round(total_gt_covered / max(1, total_gt), 6),
                "gt_missed_px": sum(int(r["gt_missed_px"] or 0) for r in gt_rows),
                "images_with_gt": len(gt_rows),
            }
        )

    with (run_dir / "per_image.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_PER_IMAGE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    with (run_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False, sort_keys=True)
    provenance = {
        **_git_state(_REPO_ROOT),
        "method": method_id,
        "settings_experiment": settings_experiment,
        "settings_snapshot": settings.as_dict(),
        "dataset_path": str(dataset_root),
        "splits": splits,
        "reference_root": str(reference_root) if reference_root else None,
        "gt_root": str(gt_root) if gt_root else None,
        "input_files_sha256": dataset_hashes,
        "artifact_sha256": {
            name: _sha256(run_dir / name)
            for name in ("per_image.csv", "summary.json")
        },
        "evaluator": "PRISM.system.evaluate.evaluate_routes",
    }
    with (run_dir / "provenance.json").open("w", encoding="utf-8") as handle:
        json.dump(provenance, handle, indent=2, ensure_ascii=False, sort_keys=True)
    logger.info("run complete: %s", run_dir)
    return run_dir


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    parser = argparse.ArgumentParser(
        prog="python -m PRISM.system.corpus",
        description="Sweep one external baseline over the PRISM corpus.",
    )
    parser.add_argument("method", choices=sorted(_METHODS))
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--splits", default=None, help="comma separated, e.g. val,test")
    parser.add_argument("--settings-experiment", default="E00")
    parser.add_argument("--reference-root", type=Path, default=None)
    parser.add_argument("--gt-root", type=Path, default=None)
    parser.add_argument("--results-root", type=Path, default=None)
    args = parser.parse_args(argv)
    run_external_baseline(
        args.method,
        dataset_root=args.dataset_root,
        splits=args.splits.split(",") if args.splits else None,
        settings_experiment=args.settings_experiment,
        reference_root=args.reference_root,
        gt_root=args.gt_root,
        results_root=args.results_root,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
