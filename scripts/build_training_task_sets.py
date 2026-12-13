"""Rebuild the cached CandidateTaskSet corpus the decision trainer consumes.

This is a *data preparation* entry point, deliberately outside
``cleaning.decision``: the decision layer may only read a CandidateTaskSet and
never depends on the representation layer, so the code that produces the task
sets must live next to the pipeline CLI, not inside the trainer.

For every mask under ``data/mask_64B/{val,test}`` it runs the production
representation pipeline (``build_candidate_task_set``), writes the linked
JSON+NPZ pair under ``data/task_sets/`` and records per-file SHA-256 plus the
declared target/plan/unit counts in ``data/task_sets/MANIFEST.json``.

The corpus is cached because representation is the expensive step (tens of
seconds per mask) while the trainer reads the same task sets on every epoch.

    ./.conda/bin/python scripts/build_training_task_sets.py --workers 16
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

_SPLITS = ("val", "test")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _instance_id(mask_path: Path) -> str:
    return f"{mask_path.parent.name}/{mask_path.stem}"


def _build_one(job: dict) -> dict:
    """Represent one mask and persist it. Runs in a worker process."""

    import numpy as np
    from PIL import Image

    from cleaning.configuration import load_representation_settings
    from cleaning.interfaces.candidate_task_set_io import save_candidate_task_set
    from cleaning.representation.pipeline import build_candidate_task_set

    started = time.perf_counter()
    mask_path = Path(job["mask"])
    out_dir = Path(job["out_dir"])
    instance_id = job["instance_id"]
    mask = np.asarray(Image.open(mask_path)) > 0
    settings = load_representation_settings()
    task_set = build_candidate_task_set(mask, settings, task_id=mask_path.stem)
    json_path = out_dir / f"{instance_id}.json"
    npz_path = out_dir / f"{instance_id}.npz"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    save_candidate_task_set(task_set, json_path, npz_path)
    return {
        "instance_id": instance_id,
        "mask": str(mask_path),
        "mask_sha256": _sha256(mask_path),
        "json": str(json_path.relative_to(out_dir)),
        "npz": str(npz_path.relative_to(out_dir)),
        "json_sha256": _sha256(json_path),
        "npz_sha256": _sha256(npz_path),
        "targets": len(task_set.targets),
        "plans": sum(len(target.motion_plans) for target in task_set.targets),
        "units": len(task_set.units()),
        "empty": not task_set.units(),
        "seconds": time.perf_counter() - started,
    }


def _jobs(mask_root: Path, out_dir: Path) -> list:
    jobs = []
    for split in _SPLITS:
        for mask_path in sorted((mask_root / split).glob("*.png")):
            jobs.append(
                {
                    "mask": str(mask_path),
                    "out_dir": str(out_dir),
                    "instance_id": _instance_id(mask_path),
                }
            )
    return jobs


def build_corpus(mask_root: Path, out_dir: Path, *, workers: int) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = _jobs(mask_root, out_dir)
    records = []
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_build_one, job): job for job in jobs}
        for index, future in enumerate(as_completed(futures), start=1):
            record = future.result()
            records.append(record)
            print(
                f"[{index}/{len(jobs)}] {record['instance_id']} targets={record['targets']} "
                f"plans={record['plans']} units={record['units']} "
                f"{record['seconds']:.1f}s",
                file=sys.stderr,
                flush=True,
            )
    records.sort(key=lambda record: record["instance_id"])

    import yaml

    base = yaml.safe_load((_REPO_ROOT / "configs" / "base.yaml").read_text(encoding="utf-8"))
    action = base["action_points"]
    manifest = {
        "artifact": "training_task_sets",
        "purpose": "cached CandidateTaskSet corpus for adapter-only policy improvement",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generator": "scripts/build_training_task_sets.py",
        "mask_root": str(mask_root),
        "tool_profile": {
            "deployment_mm_per_px": float(action["deployment_mm_per_px"]),
            "tool_effective_coverage_diameter_mm": float(
                action["tool_effective_coverage_diameter_mm"]
            ),
            "min_actionable_dirt_area_mm2": float(action["min_actionable_dirt_area_mm2"]),
        },
        "instance_count": len(records),
        "empty_instance_count": sum(1 for record in records if record["empty"]),
        "total_seconds": time.perf_counter() - started,
        "instances": records,
    }
    manifest_path = out_dir / "MANIFEST.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mask-root", type=Path, default=_REPO_ROOT / "data" / "mask_64B")
    parser.add_argument("--out", type=Path, default=_REPO_ROOT / "data" / "task_sets")
    parser.add_argument("--workers", type=int, default=max(1, min(16, os.cpu_count() or 1)))
    parser.add_argument("--force", action="store_true", help="rebuild even if a task set exists")
    args = parser.parse_args(argv)

    if not args.force:
        manifest_path = args.out / "MANIFEST.json"
        if manifest_path.is_file():
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            print(
                json.dumps(
                    {
                        "skipped": True,
                        "reason": "MANIFEST.json already present; pass --force to rebuild",
                        "instances": existing.get("instance_count"),
                        "manifest": str(manifest_path),
                    }
                )
            )
            return 0

    manifest = build_corpus(args.mask_root, args.out, workers=args.workers)
    print(
        json.dumps(
            {
                "instances": manifest["instance_count"],
                "empty": manifest["empty_instance_count"],
                "seconds": round(manifest["total_seconds"], 1),
                "manifest": str(args.out / "MANIFEST.json"),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
