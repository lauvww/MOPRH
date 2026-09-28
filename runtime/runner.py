"""PRISM run recorder.

`run_experiment` plans every mask in the experiment dataset with the resolved
settings and records exactly four artifacts under
``results/<exp>/runs/<run_id>/``:

    config.yaml       resolved full config (reproduction input)
    provenance.json   PRISM commit + input sha256 + output sha256 + settings
    per_image.csv     per-image raw evidence (routes/points/coverage/length)
    summary.json      corpus aggregates + main metrics

It only computes and records numbers. It never emits a go/no-go or pass/fail
verdict — acceptance is decided by the analyst reading these files. Inputs that
cannot be planned (missing path, bad mask, hash mismatch) raise; that is an
error, not a verdict.
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

from PRISM.runtime.config_loader import resolve_experiment
from PRISM.utils.planner import action_routes_for_mask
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


def _load_mask(path: Path) -> Optional[np.ndarray]:
    arr = np.array(Image.open(path))
    if arr.ndim != 2:
        raise ValueError(f"mask must be single-channel 2D, got {arr.shape}: {path}")
    return arr > 0


def _sweep_mask(shape, segments, radius_px: float) -> np.ndarray:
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
    run_id: Optional[str] = None,
    limit: int = -1,
    log_level: str = "INFO",
) -> Path:
    experiment = resolve_experiment(exp_id, config_dir)
    settings = experiment.settings
    radius_px = float(settings.effective_coverage_diameter_px) / 2.0

    run_id = run_id or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = repo_root / "results" / exp_id / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    masks = _list_masks(experiment.dataset_path, experiment.dataset_splits)
    if limit and limit > 0:
        masks = masks[:limit]

    per_image: List[Dict[str, object]] = []
    input_hashes: Dict[str, str] = {}
    selection_counts: Dict[str, int] = {}
    started = time.time()

    for index, (image_id, mask_path) in enumerate(masks, start=1):
        input_hashes[image_id] = _sha256(mask_path)
        binary = _load_mask(mask_path)
        if binary is None or not binary.any():
            per_image.append(_empty_row(image_id))
            continue

        routes = action_routes_for_mask(binary, settings)
        swept = np.zeros(binary.shape, dtype=bool)
        points = segments = repositions = 0
        exec_length = 0.0
        for route in routes:
            sweep_segments = route.get("planned_sweep_segments", []) or []
            swept |= np.logical_and(binary, _sweep_mask(binary.shape, sweep_segments, radius_px))
            points += len(route.get("points", []) or [])
            route_segments = route.get("segments", []) or []
            segments += len(route_segments)
            repositions += max(0, len(route_segments) - 1)
            exec_length += float(route.get("planned_path_length_px", 0.0) or 0.0)
            selected = str(route.get("trajectory_primitive_type", "branch_sweep"))
            selection_counts[selected] = selection_counts.get(selected, 0) + 1

        dirt = int(binary.sum())
        covered = int(swept.sum())
        per_image.append(
            {
                "image_id": image_id,
                "routes": len(routes),
                "action_points": points,
                "segments": segments,
                "repositions": repositions,
                "dirt_px": dirt,
                "covered_px": covered,
                "coverage": round(covered / max(1, dirt), 6),
                "execution_length_px": round(exec_length, 3),
            }
        )
        if index % 10 == 0:
            print(f"[{index}/{len(masks)}] {time.time() - started:.0f}s", flush=True)

    per_image_path = run_dir / "per_image.csv"
    _write_per_image(per_image_path, per_image)
    summary_path = run_dir / "summary.json"
    summary = _summary(experiment, per_image, selection_counts)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    config_path = run_dir / "config.yaml"
    config_path.write_text(_dump_resolved(experiment))

    provenance = {
        "experiment": exp_id,
        "run_id": run_id,
        "prism_commit": _prism_commit(repo_root),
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
    print(f"run complete: {run_dir}")
    return run_dir


def _empty_row(image_id: str) -> Dict[str, object]:
    return {
        "image_id": image_id,
        "routes": 0,
        "action_points": 0,
        "segments": 0,
        "repositions": 0,
        "dirt_px": 0,
        "covered_px": 0,
        "coverage": 0.0,
        "execution_length_px": 0.0,
    }


_PER_IMAGE_FIELDS = [
    "image_id",
    "routes",
    "action_points",
    "segments",
    "repositions",
    "dirt_px",
    "covered_px",
    "coverage",
    "execution_length_px",
]


def _write_per_image(path: Path, rows: List[Dict[str, object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_PER_IMAGE_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _summary(experiment, rows: List[Dict[str, object]], selection_counts) -> dict:
    dirt = sum(int(r["dirt_px"]) for r in rows)
    covered = sum(int(r["covered_px"]) for r in rows)
    nonempty = [r for r in rows if int(r["dirt_px"]) > 0]
    return {
        "experiment": experiment.exp_id,
        "title": experiment.title,
        "images": len(rows),
        "nonempty_images": len(nonempty),
        "action_points": sum(int(r["action_points"]) for r in rows),
        "segments": sum(int(r["segments"]) for r in rows),
        "repositions": sum(int(r["repositions"]) for r in rows),
        "execution_length_px": round(sum(float(r["execution_length_px"]) for r in rows), 3),
        "dirt_px": dirt,
        "covered_px": covered,
        "corpus_coverage": round(covered / max(1, dirt), 6),
        "mean_image_coverage": round(
            float(np.mean([float(r["coverage"]) for r in nonempty])) if nonempty else 0.0,
            6,
        ),
        "selection_counts": selection_counts,
    }


def _dump_resolved(experiment) -> str:
    import yaml

    payload = dict(experiment.merged_config)
    payload["_resolved_settings"] = experiment.settings.as_dict()
    return yaml.safe_dump(payload, allow_unicode=True, sort_keys=False)
