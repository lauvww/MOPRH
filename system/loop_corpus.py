"""Corpus driver for the closed-loop arms (plan 4.1 I1-I4, X2, A1-A4, H3/H4).

Same discipline as ``system.corpus``: PRISM's own arms go through
``main.py run``; the closed-loop arms are feedback experiments that
repeatedly re-plan, execute (in the frozen 2D decontamination model) and
re-observe, so they are swept here. Every method flag lives in the
``LoopMethod`` registry (``system.feedback``); this module is a thin
per-image loop plus artifact writing. The planner only ever sees the
perceived residual; the simulated truth and the ground-truth audit
reference are evaluation inputs.

Frozen protocol per experiment (registered in ``docs/baselines.md``):
stop threshold ``Ts`` on the perceived residual, acceptance threshold
``Te`` on the true residual with ``Ts <= Te`` and ``Te > F_max`` (the
corpus maximum of un-actionable residual recorded by the E00 run), a
per-image time budget derived from the E00 one-shot predicted time, and
a maximum feedback round count. All methods share them exactly.

Usage: ``python -m PRISM.system.loop_corpus I2 [--decon sensitivity]
[--limit N]``. The program computes and records; it never stamps a
verdict.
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
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

from PRISM.runtime.config_loader import resolve_experiment
from PRISM.system.decon import (
    PRIMARY_DECON_MODEL,
    SENSITIVITY_DECON_MODEL,
    DecontaminationModel,
)
from PRISM.system.feedback import LoopMethod, loop_method_registry, run_loop
from PRISM.utils.settings import ActionPointSettings

logger = logging.getLogger("PRISM.system.loop_corpus")

_REPO_ROOT = Path(__file__).resolve().parents[1]

# Frozen protocol constants (see docs/baselines.md; Te > F_max where F_max
# is the corpus maximum un-actionable residual of the E00 run).
ACCEPT_THRESHOLD_PX = 15000.0
BUDGET_MULTIPLIER = 2.0
MAX_ROUNDS = 6
# The budget table is derived from the E00 run of record. Under the
# keep-latest cleanup (2026-10-18) only the newest run per experiment is
# kept on disk, so this anchor tracks that run; re-anchoring is a recorded
# consequence of a new E00, never a silent edit. The archived loop runs
# were budgeted from the pre-spiral-fix E00 (20261009-080921, removed in
# the same cleanup) and keep those historical budgets as a closed record.
_E00_RUN_FOR_BUDGET = "20261018-004126"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_binary(path: Path) -> Optional[np.ndarray]:
    if not path.is_file():
        return None
    return np.asarray(Image.open(path).convert("L")) > 0


def _git_state(repo_root: Path) -> Dict[str, object]:
    def _git(*args: str) -> str:
        try:
            return subprocess.run(
                ["git", *args],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        except Exception:
            return ""

    commit = _git("rev-parse", "HEAD")
    dirty = bool(_git("status", "--porcelain")) if commit else None
    return {
        "prism_commit": commit or None,
        "prism_commit_dirty": dirty,
    }


def settings_for_source(source: str) -> ActionPointSettings:
    """Resolve the REPRESENTATION settings a loop arm plans with.

    A loop arm differs from another only in decision preferences (cost model,
    ordering method, history, local correction) plus, for the single-family
    baselines, which candidate families exist at all. The latter is a
    representation setting, so it is expressed here; everything else is
    resolved through the decision layer.
    """

    if source in ("full", "E00"):
        return resolve_experiment("E00", _REPO_ROOT / "config").settings
    if source in ("skeleton_only", "E01"):
        # The skeleton-only pool is exactly the E01 representation arm.
        return resolve_experiment("E01", _REPO_ROOT / "config").settings
    raise ValueError(f"unknown settings source {source!r}")


def _e00_budget_table(per_image_path: Optional[Path] = None) -> Dict[str, float]:
    """Per-image budget = multiplier x the frozen one-shot reference time.

    Keyed by the image file stem (the reference rows carry split-prefixed ids
    such as ``val/001-20260526``).

    The reference is a **frozen archived artifact** (`results/E00/runs/<id>/`),
    not a live output: the representation runner stopped recording execution
    time when the decision layer took ownership of it, so that column exists
    only in pre-split archives. Reading it here is deliberate -- the closed-loop
    protocol's budget must stay comparable with the runs already on disk, so the
    anchor is pinned to that artifact rather than recomputed from today's code.
    ``per_image_path`` injects a different table (tests).
    """

    if per_image_path is not None:
        per_image = Path(per_image_path)
    else:
        per_image = (
            _REPO_ROOT
            / "results"
            / "E00"
            / "runs"
            / _E00_RUN_FOR_BUDGET
            / "per_image.csv"
        )
    budgets: Dict[str, float] = {}
    with per_image.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            image_id = str(row["image_id"])
            stem = image_id.split("/")[-1]
            if "predicted_execution_time_s" not in row:
                raise KeyError(
                    f"budget reference {per_image} has no "
                    "'predicted_execution_time_s' column; it must be a frozen "
                    "pre-split archive, not a run produced after the "
                    "representation/decision split"
                )
            budgets[stem] = BUDGET_MULTIPLIER * float(
                row["predicted_execution_time_s"] or 0.0
            )
    if not budgets:
        raise FileNotFoundError(f"budget source missing: {per_image}")
    return budgets


def _empty_row(image_id: str, stop_reason: str) -> Dict[str, object]:
    return {
        "image_id": image_id,
        "rounds": 0,
        "stop_reason": stop_reason,
        "cumulative_time_s": 0.0,
        "contacted_px": 0.0,
        "cleaned_px": 0.0,
        "initial_dirt_px": 0,
        "final_true_residual_px": 0,
        "final_residual_ratio": 0.0,
        "accepted": True,
        "error_completion": False,
        "execution_failure": False,
        "interrupted_rounds": 0,
        "gt_residual_px": "",
        "gt_residual_ratio": "",
        "wall_time_s": 0.0,
    }


def run_loop_corpus(
    method_name: str,
    *,
    mask_root: Optional[Path] = None,
    gt_root: Optional[Path] = None,
    decon: Optional[DecontaminationModel] = None,
    limit: Optional[int] = None,
    splits: str = "val,test",
    tag: Optional[str] = None,
    execution_fraction: float = 1.0,
    budget_table: Optional[Dict[str, float]] = None,
    results_root: Optional[Path] = None,
) -> Path:
    """Sweep one closed-loop arm over the corpus and write its artifacts."""

    registry = loop_method_registry()
    if method_name not in registry:
        raise ValueError(
            f"unknown loop method {method_name!r}; known: {sorted(registry)}"
        )
    method: LoopMethod = registry[method_name]
    decon_model = decon or PRIMARY_DECON_MODEL
    dataset_root = Path(mask_root) if mask_root else _REPO_ROOT / "data" / "mask_64B"
    settings = settings_for_source(method.pool)
    # ``budget_table`` injects a source table (tests); the default is the
    # frozen E00 one-shot run the protocol anchors to.
    budgets = budget_table if budget_table is not None else _e00_budget_table()

    ts_px = ACCEPT_THRESHOLD_PX  # Ts = Te: stop as soon as acceptance would pass
    te_px = ACCEPT_THRESHOLD_PX
    if not 0.0 < float(execution_fraction) <= 1.0:
        raise ValueError("execution_fraction must be in (0, 1]")

    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    method_dir = method_name if not tag else f"{method_name}-{tag}"
    # ``results_root`` injects a different results tree (tests); the default
    # is the repository's own results directory.
    run_dir = (
        (Path(results_root) if results_root is not None else _REPO_ROOT / "results")
        / "loop"
        / method_dir
        / "runs"
        / run_id
    )
    run_dir.mkdir(parents=True, exist_ok=False)

    dataset_hashes: Dict[str, str] = {}
    rows: List[Dict[str, object]] = []
    round_rows: List[Dict[str, object]] = []
    started = time.perf_counter()

    image_paths: List[Path] = []
    for split in [s.strip() for s in splits.split(",") if s.strip()]:
        split_dir = dataset_root / split
        if split_dir.is_dir():
            image_paths.extend(sorted(split_dir.glob("*.png")))
    if limit is not None:
        image_paths = image_paths[: int(limit)]

    for index, mask_path in enumerate(image_paths, start=1):
        rel = f"{mask_path.parent.name}/{mask_path.name}"
        image_id = mask_path.stem
        dataset_hashes[rel] = _sha256(mask_path)
        mask = _load_binary(mask_path)
        if mask is None:
            continue
        gt_mask = None
        gt_path = None
        if gt_root is not None:
            gt_path = Path(gt_root) / mask_path.parent.name / mask_path.name
            gt_mask = _load_binary(gt_path)
            if gt_path.is_file():
                dataset_hashes[f"gt/{rel}"] = _sha256(gt_path)

        if not mask.any():
            row = _empty_row(image_id, "empty_input")
            row["initial_dirt_px"] = 0
            rows.append(row)
            logger.info("[%d/%d] %s empty input", index, len(image_paths), rel)
            continue

        budget_s = float(budgets.get(image_id, 0.0))
        if budget_s <= 0.0:
            # No E00 row for this image: fall back to twice the corpus
            # mean one-shot time so the budget still scales with the
            # corpus rather than with the size of a limited sweep.
            budget_s = 2.0 * sum(budgets.values()) / max(1, len(budgets))
        t0 = time.perf_counter()
        result = run_loop(
            mask,
            settings,
            method,
            decon_model,
            budget_s=budget_s,
            stop_px=ts_px,
            accept_px=te_px,
            gt_mask=gt_mask,
            execution_fraction=float(execution_fraction),
        )
        wall = time.perf_counter() - t0

        row = {
            "image_id": image_id,
            "rounds": int(result["rounds"]),
            "stop_reason": str(result["stop_reason"]),
            "cumulative_time_s": float(result["cumulative_time_s"]),
            "contacted_px": float(result["contacted_px"]),
            "cleaned_px": float(result["cleaned_px"]),
            "initial_dirt_px": int(result["initial_dirt_px"]),
            "final_true_residual_px": float(result["final_true_residual_px"]),
            "final_residual_ratio": float(result["final_residual_ratio"]),
            "accepted": bool(result["accepted"]),
            "error_completion": bool(result["error_completion"]),
            "execution_failure": bool(result["execution_failure"]),
            "interrupted_rounds": int(result["interrupted_rounds"]),
            "gt_residual_px": result.get("gt_residual_px", ""),
            "gt_residual_ratio": result.get("gt_residual_ratio", ""),
            "wall_time_s": float(wall),
        }
        rows.append(row)
        for entry in result["per_round"]:
            round_entry = {"image_id": image_id}
            round_entry.update(entry)
            round_rows.append(round_entry)
        logger.info(
            "[%d/%d] %s rounds=%d stop=%s time=%.0fs/%.0fs residual=%.0fpx accepted=%s plan=%.0fs",
            index,
            len(image_paths),
            rel,
            int(result["rounds"]),
            str(result["stop_reason"]),
            float(result["cumulative_time_s"]),
            budget_s,
            float(result["final_true_residual_px"]),
            bool(result["accepted"]),
            wall,
        )

    # -- summary ----------------------------------------------------------
    total_time_s = time.perf_counter() - started
    valid = [r for r in rows if r["stop_reason"] != "empty_input"]
    accepted = [r for r in valid if r["accepted"]]
    errors = [r for r in valid if r["error_completion"]]
    summary: Dict[str, object] = {
        "method": method.describe(),
        "decon": {
            "core_fraction": decon_model.core_fraction,
            "removal_fraction": decon_model.removal_fraction,
            "required_passes": decon_model.required_passes,
        },
        "protocol": {
            "stop_threshold_px": ts_px,
            "accept_threshold_px": te_px,
            "budget_multiplier_of_e00_one_shot": BUDGET_MULTIPLIER,
            "budget_source_run": _E00_RUN_FOR_BUDGET,
            "max_rounds": MAX_ROUNDS,
            "execution_fraction": float(execution_fraction),
        },
        "images": len(rows),
        "nonempty_images": len(valid),
        "acceptance_rate": len(accepted) / len(valid) if valid else 0.0,
        "error_completion_count": len(errors),
        "interrupted_task_count": sum(
            1 for r in valid if r["execution_failure"]
        ),
        "recovery_rate": _recovery_rate(valid),
        "mean_rounds": (
            sum(int(r["rounds"]) for r in valid) / len(valid) if valid else 0.0
        ),
        "median_rounds": (
            float(np.median([int(r["rounds"]) for r in valid])) if valid else 0.0
        ),
        "mean_final_residual_ratio": (
            sum(float(r["final_residual_ratio"]) for r in valid) / len(valid)
            if valid
            else 0.0
        ),
        "total_cumulative_time_s": sum(
            float(r["cumulative_time_s"]) for r in valid
        ),
        "stop_reason_counts": _count_by(valid, "stop_reason"),
        "round1_primitive_counts": _round1_primitives(round_rows),
        "total_wall_time_s": total_time_s,
    }

    fields = list(_empty_row("", "").keys())
    with (run_dir / "per_image.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    if round_rows:
        round_fields = ["image_id"] + [
            k for k in round_rows[0] if k != "image_id"
        ]
        with (run_dir / "per_round.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=round_fields)
            writer.writeheader()
            for row in round_rows:
                writer.writerow(row)

    with (run_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False, sort_keys=True)

    provenance = {
        "experiment": method_dir,
        "run_id": run_id,
        "created": datetime.now().isoformat(timespec="seconds"),
        "dataset_root": str(dataset_root),
        "splits": splits,
        "gt_root": str(gt_root) if gt_root else None,
        "pool_source": method.pool,
        "cost_model": method.cost_model,
        "ordering": method.ordering,
        "settings_snapshot": settings.as_dict(),
        "budget_source_run": _E00_RUN_FOR_BUDGET,
        "input_files_sha256": dataset_hashes,
        "artifact_sha256": {
            "per_image.csv": _sha256(run_dir / "per_image.csv"),
            "summary.json": _sha256(run_dir / "summary.json"),
        },
        **_git_state(_REPO_ROOT),
    }
    if (run_dir / "per_round.csv").is_file():
        provenance["artifact_sha256"]["per_round.csv"] = _sha256(
            run_dir / "per_round.csv"
        )
    with (run_dir / "provenance.json").open("w", encoding="utf-8") as handle:
        json.dump(provenance, handle, indent=2, ensure_ascii=False, sort_keys=True)

    logger.info("DONE %s %s", method_dir, run_dir)
    return run_dir


def _recovery_rate(rows: List[Dict[str, object]]) -> float:
    """Plan 6.1: tasks that passed acceptance after an execution failure."""

    failed = [r for r in rows if r["execution_failure"]]
    if not failed:
        return 0.0
    recovered = sum(1 for r in failed if r["accepted"])
    return recovered / len(failed)


def _count_by(rows: List[Dict[str, object]], key: str) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for row in rows:
        value = str(row.get(key))
        counts[value] = counts.get(value, 0) + 1
    return counts


def _round1_primitives(round_rows: List[Dict[str, object]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for row in round_rows:
        if int(row.get("round_index", -1)) != 0:
            continue
        for primitive, count in (row.get("primitive_counts") or {}).items():
            counts[str(primitive)] = counts.get(str(primitive), 0) + int(count)
    return counts


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", help="loop arm name (I1, I2, I3, I4, X2, FULL, A1-A4)")
    parser.add_argument("--mask-root", default=None)
    parser.add_argument("--gt-root", default=None)
    parser.add_argument(
        "--budget-table",
        default=None,
        type=Path,
        help="override the E00 one-shot budget source (debug)",
    )
    parser.add_argument(
        "--results-root",
        default=None,
        type=Path,
        help="override the results tree (debug)",
    )
    parser.add_argument(
        "--decon",
        choices=["primary", "sensitivity"],
        default="primary",
        help="frozen decontamination model variant",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--execution-fraction",
        type=float,
        default=1.0,
        help="plan 7.2 partial-failure scenario: fraction of each round's "
        "planned task time that actually executes (1.0 = no perturbation)",
    )
    parser.add_argument("--splits", default="val,test")
    parser.add_argument(
        "--tag",
        default=None,
        help="suffix for the results directory (e.g. sensitivity)",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    decon = (
        SENSITIVITY_DECON_MODEL
        if args.decon == "sensitivity"
        else PRIMARY_DECON_MODEL
    )
    run_dir = run_loop_corpus(
        args.method,
        mask_root=Path(args.mask_root) if args.mask_root else None,
        gt_root=Path(args.gt_root) if args.gt_root else None,
        decon=decon,
        limit=args.limit,
        splits=args.splits,
        tag=(args.tag if args.tag else ("perturb" if args.execution_fraction < 1.0 else None)),
        execution_fraction=args.execution_fraction,
        budget_table=(
            _e00_budget_table(args.budget_table) if args.budget_table else None
        ),
        results_root=args.results_root,
    )
    print(run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
