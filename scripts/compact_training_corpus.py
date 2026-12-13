"""Repack cached task sets so each coverage mask is stored tightly cropped.

Why this exists
---------------
The representation kernel emits every coverage mask in its *target's* crop frame,
which for a large basin is several thousand pixels on a side. A unit's footprint
inside that frame is a small blob, so the archive spends almost all of its bytes
and almost all of its decompression time on empty pixels: one 900-unit instance
holds 1.9 GB of dense masks for 40 MB of set pixels.

That matters only to the *trainer*, which must validate ~8 rollouts per instance
per epoch, and would otherwise re-inflate hundreds of gigabytes per pass. So this
script rewrites every mask in the cache as its own tight bounding box with a
shifted ``origin_xy``.

What it does not do
-------------------
It does not change any geometric fact. A coverage record is ``(mask, origin)``
and every consumer -- ``coverage_union``, ``coverage_mask``, ``coverage_area``,
the variant-equality check -- reads the pair, never the array shape. Cropping and
moving the origin is exactly the same rectangle at the same place in the image.
This script therefore proves the equivalence instead of asserting it: for every
coverage constraint it computes covered/required/missing pixels from the original
and from the repacked record and refuses to write anything if they differ.

    ./.conda/bin/python scripts/compact_training_corpus.py --workers 16
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def crop_geometry(record):
    """Return ``(mask, origin)`` cropped to the mask's own content, origin shifted."""

    import numpy as np

    if not isinstance(record, dict) or "mask" not in record:
        return record
    mask = np.asarray(record["mask"], dtype=bool)
    if mask.ndim != 2 or mask.size == 0 or not mask.any():
        return record
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    if (y0, x0) == (0, 0) and (y1, x1) == mask.shape:
        return record
    origin = record.get("origin_xy", [0, 0])
    cropped = dict(record)
    cropped["mask"] = np.ascontiguousarray(mask[y0:y1, x0:x1])
    cropped["origin_xy"] = [int(origin[0]) + x0, int(origin[1]) + y0]
    return cropped


def _footprint_stats(nodes, required_geometry):
    """Exactly the numbers ``evaluate_coverage`` reports, for the equivalence proof."""

    import numpy as np

    from cleaning.contracts.geometry import coverage_mask, coverage_origin
    from cleaning.decision.candidate_evaluator import coverage_union, required_pixels

    total = required_pixels(required_geometry)
    union = coverage_union(nodes, required_geometry)
    covered = int(np.logical_and(union, coverage_mask(required_geometry)).sum())
    missing = int(
        np.logical_and(coverage_mask(required_geometry), np.logical_not(union)).sum()
    )
    return {
        "required": int(total),
        "covered": int(covered),
        "missing": int(missing),
        "reference_shape": tuple(coverage_mask(required_geometry).shape),
        "reference_origin": tuple(coverage_origin(required_geometry)),
    }


def _compact_one(job: dict) -> dict:
    import numpy as np

    from cleaning.interfaces.candidate_task_set_io import (
        load_candidate_task_set,
        save_candidate_task_set,
    )

    json_path = Path(job["json"])
    npz_path = Path(job["npz"])
    started = time.perf_counter()
    before_bytes = json_path.stat().st_size + npz_path.stat().st_size

    task_set = load_candidate_task_set(json_path, npz_path)

    # --- prove equivalence on the original geometry -------------------------
    from cleaning.decision.candidate_evaluator import nodes_by_id

    class _Node:
        """Minimal stand-in so the union code sees the same fields it will see."""

        def __init__(self, unit):
            self.unit_id = unit.unit_id
            self.target_id = unit.target_id
            self.coverage_geometry = unit.coverage_geometry

    original_nodes = [_Node(unit) for unit in task_set.units()]
    original = {}
    for constraint in task_set.coverage_constraints:
        applicable = [
            node for node in original_nodes if node.target_id == constraint.target_id
        ]
        original[constraint.constraint_id] = _footprint_stats(
            applicable, constraint.required_geometry
        )

    # --- crop every mask, shifting its origin -------------------------------
    cropped_masks = 0
    for target in task_set.targets:
        target.region_geometry = crop_geometry(target.region_geometry)
        for plan in target.motion_plans:
            if plan.coverage_geometry is not None:
                before = plan.coverage_geometry["mask"].shape
                plan.coverage_geometry = crop_geometry(plan.coverage_geometry)
                cropped_masks += int(before != plan.coverage_geometry["mask"].shape)
            for unit in plan.motion_units:
                before = unit.coverage_geometry["mask"].shape
                unit.coverage_geometry = crop_geometry(unit.coverage_geometry)
                cropped_masks += int(before != unit.coverage_geometry["mask"].shape)
    for constraint in task_set.coverage_constraints:
        constraint.required_geometry = crop_geometry(constraint.required_geometry)

    # --- prove the cropped geometry reports the same numbers ----------------
    compact_nodes = [_Node(unit) for unit in task_set.units()]
    for constraint in task_set.coverage_constraints:
        applicable = [
            node for node in compact_nodes if node.target_id == constraint.target_id
        ]
        compact = _footprint_stats(applicable, constraint.required_geometry)
        reference = original[constraint.constraint_id]
        if (
            compact["required"] != reference["required"]
            or compact["covered"] != reference["covered"]
            or compact["missing"] != reference["missing"]
        ):
            raise RuntimeError(
                f"{json_path}: cropping changed coverage for {constraint.constraint_id}: "
                f"{reference} -> {compact}"
            )

    save_candidate_task_set(task_set, json_path, npz_path)
    after_bytes = json_path.stat().st_size + npz_path.stat().st_size
    return {
        "instance_id": job["instance_id"],
        "cropped_masks": cropped_masks,
        "bytes_before": before_bytes,
        "bytes_after": after_bytes,
        "json": str(json_path),
        "npz": str(npz_path),
        "json_sha256": _sha256(json_path),
        "npz_sha256": _sha256(npz_path),
        "seconds": time.perf_counter() - started,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-sets", type=Path, default=_REPO_ROOT / "data" / "task_sets")
    parser.add_argument("--workers", type=int, default=max(1, min(16, os.cpu_count() or 1)))
    parser.add_argument("--manifest", type=Path, default=None)
    args = parser.parse_args(argv)

    directory = args.task_sets
    manifest_path = args.manifest or (directory / "MANIFEST.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    jobs = []
    for item in manifest["instances"]:
        if item.get("empty"):
            # An empty instance has no units and no coverage masks to shrink.
            continue
        jobs.append(
            {
                "instance_id": item["instance_id"],
                "json": str(directory / item["json"]),
                "npz": str(directory / item["npz"]),
            }
        )

    results = {}
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_compact_one, job): job for job in jobs}
        for index, future in enumerate(as_completed(futures), start=1):
            record = future.result()
            results[record["instance_id"]] = record
            print(
                f"[{index}/{len(jobs)}] {record['instance_id']} "
                f"masks={record['cropped_masks']} "
                f"{record['bytes_before']/1e6:.0f}MB -> {record['bytes_after']/1e6:.0f}MB "
                f"{record['seconds']:.1f}s",
                file=sys.stderr,
                flush=True,
            )

    for item in manifest["instances"]:
        record = results.get(item["instance_id"])
        if record is None:
            continue
        item["json_sha256"] = record["json_sha256"]
        item["npz_sha256"] = record["npz_sha256"]
    manifest["geometry_representation"] = {
        "kind": "tight_cropped_masks",
        "note": (
            "every coverage mask is stored as its own bounding box with origin_xy "
            "shifted by the crop offset; scripts/compact_training_corpus.py proves "
            "covered/required/missing pixels are unchanged before writing"
        ),
        "compacted_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "bytes_before": sum(record["bytes_before"] for record in results.values()),
        "bytes_after": sum(record["bytes_after"] for record in results.values()),
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "instances": len(results),
                "seconds": round(time.perf_counter() - started, 1),
                "bytes_before": manifest["geometry_representation"]["bytes_before"],
                "bytes_after": manifest["geometry_representation"]["bytes_after"],
                "manifest": str(manifest_path),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
