"""PRISM representation run recorder.

`run_experiment` builds the representation for every mask in the experiment
dataset with the resolved settings and records exactly four artifacts under
``results/<exp>/runs/<run_id>/``:

    config.yaml       resolved full config (reproduction input)
    provenance.json   PRISM commit + input sha256 + output sha256 + settings
    per_image.csv     per-image representation evidence (targets/pool/points)
    summary.json      corpus aggregates

What is recorded is representation capacity, not performance: how many
actionable targets the mask yields, how many candidates each target offers,
whether the declared carrier route is usable, and how much of the mask the
pool can reach at all. There is no cost model, no ranking and no acceptance
metric here -- those belong to the decision layer, which consumes the exported
candidate pool.

It only computes and records numbers. It never emits a go/no-go or pass/fail
verdict. Inputs that cannot be planned (missing path, bad mask, hash mismatch)
raise; that is an error, not a verdict.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image

from PRISM.runtime.config_loader import resolve_experiment
from PRISM.utils.planner import action_routes_for_mask
from PRISM.utils.skeleton import dropped_subthreshold_components
from PRISM.utils.workspace import local_tool_coverage


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prism_commit(repo_root: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return out.stdout.strip() if out.returncode == 0 else "uninitialized"
    except (OSError, subprocess.SubprocessError):
        return "uninitialized"


def _git_dirty(repo_root: Path) -> bool:
    """Whether the working tree carried uncommitted changes at run time.

    Recorded in provenance so a run can always be told apart from one made
    on a clean tree: the commit hash alone does not describe code that was
    never committed.
    """

    try:
        out = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return bool(out.stdout.strip()) if out.returncode == 0 else False
    except (OSError, subprocess.SubprocessError):
        return False


def _setup_logging(
    *, repo_root: Path, exp_id: str, run_id: str, log_level: str
) -> logging.Logger:
    """Log to console plus ``logs/<exp>/runs/<run_id>/run.log``.

    ``logs/<exp>/latest.log`` always mirrors the most recent run, so the
    current experiment's log can be read without knowing the run id.
    """

    level = getattr(logging, str(log_level).upper(), logging.INFO)
    logger = logging.getLogger(f"prism.{exp_id}")
    logger.setLevel(level)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)

    log_dir = repo_root / "logs" / exp_id / "runs" / run_id
    log_dir.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")

    file_handler = logging.FileHandler(log_dir / "run.log")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    latest_dir = repo_root / "logs" / exp_id
    latest_dir.mkdir(parents=True, exist_ok=True)
    latest_handler = logging.FileHandler(latest_dir / "latest.log", mode="w")
    latest_handler.setFormatter(formatter)
    logger.addHandler(latest_handler)

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)
    return logger


def _load_mask(path: Path) -> np.ndarray:
    """Load a mask as a 2D boolean array.

    Raises on anything that cannot be planned (non-2D image): a broken input is
    an error, and the run stops rather than silently recording a wrong number.
    """

    arr = np.array(Image.open(path))
    if arr.ndim != 2:
        raise ValueError(f"mask must be single-channel 2D, got {arr.shape}: {path}")
    return arr > 0


def _sweep_mask(shape, segments, radius_px: float) -> np.ndarray:
    """Footprint union of the selected trajectory's accounting segments.

    This is an INDEPENDENT recomputation of "tool footprint ∩ dirty" from the
    exported accounting segments. It is deliberately not compared against the
    planner's self-reported per-route coverage: the physical footprint also
    sweeps neighbouring dirt, so the recomputation is >= the planner's number
    and the two measures answer different questions. Both arms of any A/B
    comparison use this same recomputation, so the difference table is
    internally consistent.
    """

    covered = np.zeros(shape, dtype=bool)
    for segment in segments:
        points = segment.get("action_points_xy", []) or []
        if not points:
            continue
        bounds, footprint = local_tool_coverage(shape, points, radius_px)
        x1, x2, y1, y2 = bounds
        if x2 <= x1 or y2 <= y1:
            continue
        covered[y1:y2, x1:x2] |= footprint
    return covered


def _list_masks(dataset_path: Path, splits: List[str]) -> List[tuple]:
    masks: List[tuple] = []
    for split in splits:
        split_dir = dataset_path / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"dataset split missing: {split_dir}")
        for mask_path in sorted(split_dir.glob("*.png")):
            masks.append((f"{split}/{mask_path.stem}", mask_path))
    if not masks:
        raise FileNotFoundError(f"no .png masks under {dataset_path} for {splits}")
    return masks


def run_experiment(
    *,
    exp_id: str,
    config_dir: Path,
    repo_root: Path,
    run_id: str | None = None,
    limit: int = -1,
    log_level: str = "INFO",
) -> Path:
    experiment = resolve_experiment(exp_id, config_dir)
    settings = experiment.settings
    radius_px = float(settings.effective_coverage_diameter_px) / 2.0

    run_id = run_id or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = repo_root / "results" / exp_id / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = _setup_logging(
        repo_root=repo_root, exp_id=exp_id, run_id=run_id, log_level=log_level
    )
    logger.info(
        "experiment %s (%s) -> %s", exp_id, experiment.title, run_dir
    )

    masks = _list_masks(experiment.dataset_path, experiment.dataset_splits)
    if limit and limit > 0:
        masks = masks[:limit]

    per_image: List[Dict[str, object]] = []
    input_hashes: Dict[str, str] = {}
    primitive_counts: Dict[str, int] = {}
    fallback_route_count = 0
    started = time.time()

    for index, (image_id, mask_path) in enumerate(masks, start=1):
        input_hashes[image_id] = _sha256(mask_path)
        binary = _load_mask(mask_path)
        if not binary.any():
            per_image.append(_empty_row(image_id))
            continue

        image_started = time.perf_counter()
        dropped_areas = dropped_subthreshold_components(binary, settings)
        routes = action_routes_for_mask(binary, settings)
        plan_time_s = time.perf_counter() - image_started
        swept = np.zeros(binary.shape, dtype=bool)
        points = segments = breaks = 0
        exec_length = 0.0
        sweep_length = transfer_length = 0.0
        turn_count = switch_count = 0
        candidate_count = 0
        reachable_px = 0
        for route in routes:
            sweep_segments = route.get("planned_sweep_segments", []) or []
            swept |= np.logical_and(
                binary, _sweep_mask(binary.shape, sweep_segments, radius_px)
            )
            points += len(route.get("points", []) or [])
            route_segments = route.get("segments", []) or []
            segments += len(route_segments)
            # Per route, how many times its exported motion is broken into
            # separate continuous segments. A segment break means the tool
            # stops and starts again; it is NOT a tool-lift between targets.
            breaks += max(0, len(route_segments) - 1)
            exec_length += float(route.get("planned_path_length_px", 0.0) or 0.0)
            breakdown = route.get("path_motion_breakdown") or {}
            sweep_length += float(breakdown.get("sweep_length_px", 0.0) or 0.0)
            transfer_length += float(breakdown.get("transfer_length_px", 0.0) or 0.0)
            turn_count += int(breakdown.get("turn_count", 0) or 0)
            switch_count += int(breakdown.get("contact_switch_count", 0) or 0)
            # Representation capacity: how many candidate trajectories this
            # target offered, and the most dirty pixels any single candidate
            # can reach on it. The second number is the ceiling the decision
            # layer can buy from this target without changing representation;
            # it is a max, not a union, because only one candidate is carried.
            route_candidates = route.get("trajectory_candidates", []) or []
            candidate_count += len(route_candidates)
            reachable_px += max(
                (int(c.get("coverage_pixels", 0) or 0) for c in route_candidates),
                default=0,
            )
            if route.get("empty_pool_fallback"):
                # No candidate pool existed for this target; the skeleton
                # traversal is exported as a declared fallback, not a choice.
                fallback_route_count += 1
                continue
            carried = str(route.get("trajectory_primitive_type", "branch_sweep"))
            primitive_counts[carried] = primitive_counts.get(carried, 0) + 1

        dirt = int(binary.sum())
        covered = int(swept.sum())
        per_image.append(
            {
                "image_id": image_id,
                "routes": len(routes),
                "action_points": points,
                "segments": segments,
                "candidate_trajectories": candidate_count,
                "pool_reachable_px": int(min(reachable_px, dirt)),
                "route_internal_breaks": breaks,
                "dirt_px": dirt,
                "covered_px": covered,
                "coverage": round(covered / max(1, dirt), 6),
                "execution_length_px": round(exec_length, 3),
                "sweep_length_px": round(sweep_length, 3),
                "transfer_length_px": round(transfer_length, 3),
                "turn_count": turn_count,
                "contact_switch_count": switch_count,
                "plan_time_s": round(plan_time_s, 6),
                "dropped_subthreshold_area_px": int(sum(dropped_areas)),
                "dropped_subthreshold_component_count": int(len(dropped_areas)),
            }
        )
        if index % 10 == 0:
            logger.info(
                "[%d/%d] %.0fs", index, len(masks), time.time() - started
            )

    per_image_path = run_dir / "per_image.csv"
    _write_per_image(per_image_path, per_image)
    summary_path = run_dir / "summary.json"
    summary = _summary(experiment, per_image, primitive_counts, fallback_route_count)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    config_path = run_dir / "config.yaml"
    config_path.write_text(_dump_resolved(experiment))

    provenance = {
        "experiment": exp_id,
        "run_id": run_id,
        "prism_commit": _prism_commit(repo_root),
        "prism_commit_dirty": _git_dirty(repo_root),
        "config_source": str(experiment.config_path),
        "dataset_path": str(experiment.dataset_path),
        "dataset_source": experiment.dataset_source,
        "settings": settings.as_dict(),
        "input_sha256": input_hashes,
        "output_sha256": {
            "per_image.csv": _sha256(per_image_path),
            "summary.json": _sha256(summary_path),
            "config.yaml": _sha256(config_path),
        },
    }
    (run_dir / "provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2)
    )
    logger.info("run complete: %s", run_dir)
    return run_dir


def _empty_row(image_id: str) -> Dict[str, object]:
    return {
        "image_id": image_id,
        "routes": 0,
        "action_points": 0,
        "segments": 0,
        "candidate_trajectories": 0,
        "pool_reachable_px": 0,
        "route_internal_breaks": 0,
        "dirt_px": 0,
        "covered_px": 0,
        "coverage": 0.0,
        "execution_length_px": 0.0,
        "sweep_length_px": 0.0,
        "transfer_length_px": 0.0,
        "turn_count": 0,
        "contact_switch_count": 0,
        "plan_time_s": 0.0,
        "dropped_subthreshold_area_px": 0,
        "dropped_subthreshold_component_count": 0,
    }


_PER_IMAGE_FIELDS = [
    "image_id",
    "routes",
    "action_points",
    "segments",
    "candidate_trajectories",
    "pool_reachable_px",
    "route_internal_breaks",
    "dirt_px",
    "covered_px",
    "coverage",
    "execution_length_px",
    "sweep_length_px",
    "transfer_length_px",
    "turn_count",
    "contact_switch_count",
    "plan_time_s",
    "dropped_subthreshold_area_px",
    "dropped_subthreshold_component_count",
]


def _write_per_image(path: Path, rows: List[Dict[str, object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_PER_IMAGE_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _summary(experiment, rows: List[Dict[str, object]], primitive_counts, fallback_route_count: int = 0) -> dict:
    dirt = sum(int(r["dirt_px"]) for r in rows)
    covered = sum(int(r["covered_px"]) for r in rows)
    nonempty = [r for r in rows if int(r["dirt_px"]) > 0]
    reachable = sum(int(r["pool_reachable_px"]) for r in rows)
    return {
        "experiment": experiment.exp_id,
        "title": experiment.title,
        "images": len(rows),
        "nonempty_images": len(nonempty),
        "action_points": sum(int(r["action_points"]) for r in rows),
        "segments": sum(int(r["segments"]) for r in rows),
        # Representation capacity, the numbers this layer exists to report.
        "candidate_trajectories": sum(
            int(r["candidate_trajectories"]) for r in rows
        ),
        "candidates_per_route": round(
            sum(int(r["candidate_trajectories"]) for r in rows)
            / max(1, sum(int(r["routes"]) for r in rows)),
            6,
        ),
        "pool_reachable_px": reachable,
        "pool_reachable_ratio": round(reachable / max(1, dirt), 6),
        "carried_primitive_counts": primitive_counts,
        "empty_pool_fallback_routes": int(fallback_route_count),
        "route_internal_breaks": sum(int(r["route_internal_breaks"]) for r in rows),
        "execution_length_px": round(sum(float(r["execution_length_px"]) for r in rows), 3),
        "sweep_length_px": round(sum(float(r["sweep_length_px"]) for r in rows), 3),
        "transfer_length_px": round(sum(float(r["transfer_length_px"]) for r in rows), 3),
        "turn_count": sum(int(r["turn_count"]) for r in rows),
        "contact_switch_count": sum(int(r["contact_switch_count"]) for r in rows),
        "plan_time_s": round(sum(float(r["plan_time_s"]) for r in rows), 6),
        # Residual the planner cannot act on because it is below the tool
        # scale. Reported as a number, not as a verdict.
        "dropped_subthreshold_area_px": sum(
            int(r["dropped_subthreshold_area_px"]) for r in rows
        ),
        "max_dropped_subthreshold_area_px": max(
            (int(r["dropped_subthreshold_area_px"]) for r in rows), default=0
        ),
        "dropped_subthreshold_component_count": sum(
            int(r["dropped_subthreshold_component_count"]) for r in rows
        ),
        "dirt_px": dirt,
        "covered_px": covered,
        "corpus_coverage": round(covered / max(1, dirt), 6),
        "mean_image_coverage": round(
            float(np.mean([float(r["coverage"]) for r in nonempty])) if nonempty else 0.0,
            6,
        ),
    }


def _dump_resolved(experiment) -> str:
    import yaml

    payload = dict(experiment.merged_config)
    payload["_resolved_settings"] = experiment.settings.as_dict()
    return yaml.safe_dump(payload, allow_unicode=True, sort_keys=False)
