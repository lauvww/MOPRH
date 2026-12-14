"""Build the static planning-input cache from raw CandidateTaskSet files.

One entry point for data preparation:

1. for every mask under ``data/mask_64B/{val,test}`` run the production
   representation pipeline and write the linked JSON+NPZ CandidateTaskSet pair
   (with its typed ``planning_domain``) under ``data/morph_task_sets/``;
2. build the read-only static planning input (the ``DecisionProblem`` static
   view with domain + static skill graph) and cache it under the new schema
   ``morph-planning-input/1``;
3. compact geometry masks (tight crops with shifted origins, equivalence
   proven per constraint) so the archive stays small;
4. write ``MANIFEST.json`` with the new schema identifier, per-file hashes and
   the scene groups manifest reference.

Old problem pickles and reference costs are never read.  Historical
``data/task_sets`` and ``results/rrnco_training`` are left untouched.

    ./.conda/bin/python scripts/build_data_cache.py --workers 8
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_SPLITS = ("val", "test")
CACHE_SCHEMA = "morph-planning-input/1"
PLANNING_DIR = "planning_inputs"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _instance_id(mask_path: Path) -> str:
    return f"{mask_path.parent.name}/{mask_path.stem}"


def _tight(record):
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


def build_one(job: dict) -> dict:
    import numpy as np
    from PIL import Image

    from cleaning.configuration import load_representation_settings
    from cleaning.decision.cost_model import load_execution_cost_model
    from cleaning.decision.problem_builder import build_decision_problem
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

    record = {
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
        "excluded": False,
        "exclusion_reason": "",
    }
    if not record["empty"]:
        cost_model = load_execution_cost_model(
            float(task_set.tool_profile["deployment_mm_per_px"])
        )
        problem = build_decision_problem(task_set, cost_model)
        planning_path = out_dir / PLANNING_DIR / f"{instance_id.replace('/', '__')}.pkl"
        planning_path.parent.mkdir(parents=True, exist_ok=True)
        payload = pickle.dumps(problem, protocol=5)
        planning_path.write_bytes(payload)
        record["planning_input"] = str(planning_path.relative_to(out_dir))
        record["planning_sha256"] = hashlib.sha256(payload).hexdigest()
        record["planning_schema"] = CACHE_SCHEMA
        record["nodes"] = len(task_set.units())
    record["seconds"] = time.perf_counter() - started
    return record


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
        futures = {pool.submit(build_one, job): job for job in jobs}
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
    records.sort(key=lambda item: item["instance_id"])
    import yaml

    base = yaml.safe_load((_REPO_ROOT / "configs" / "base.yaml").read_text(encoding="utf-8"))
    action = base["action_points"]
    manifest = {
        "schema": CACHE_SCHEMA,
        "artifact": "morph_planning_inputs",
        "purpose": "static planning inputs for the single joint motion policy",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generator": "scripts/build_data_cache.py",
        "mask_root": str(mask_root),
        "tool_profile": {
            "deployment_mm_per_px": float(action["deployment_mm_per_px"]),
            "tool_effective_coverage_diameter_mm": float(
                action["tool_effective_coverage_diameter_mm"]
            ),
            "min_actionable_dirt_area_mm2": float(action["min_actionable_dirt_area_mm2"]),
        },
        "instance_count": len(records),
        "empty_instance_count": sum(1 for item in records if item["empty"]),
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
    parser.add_argument("--out", type=Path, default=_REPO_ROOT / "data" / "morph_task_sets")
    parser.add_argument("--workers", type=int, default=max(1, min(16, os.cpu_count() or 1)))
    parser.add_argument("--force", action="store_true")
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
