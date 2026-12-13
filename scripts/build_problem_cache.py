"""Cache the built ``DecisionProblem`` of every cached task set.

Why
---
``CandidateTaskSet -> DecisionProblem`` is not free: it inflates every coverage
mask out of the NPZ archive, prices the directed transition matrix and indexes
the plan groups. For this corpus that is ~224 GB of decompression and ~3.3 M
array reads per pass, i.e. tens of minutes per epoch *before* any gradient is
computed. The trainer reads the same instances every epoch, so the built problem
is materialised once, pickled, and only unpickled afterwards.

The pickle is a cache of a pure function of the task set: it is keyed by the
task set's own JSON/NPZ hashes, so a regenerated or repacked task set invalidates
it automatically. ``MANIFEST.json`` carries each problem's hash and path; the
corpus refuses a cache whose hash disagrees.

    ./.conda/bin/python scripts/build_problem_cache.py --workers 8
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

_PROBLEM_CACHE = "problems"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def problem_path(directory: Path, instance_id: str) -> Path:
    return directory / _PROBLEM_CACHE / f"{instance_id.replace('/', '__')}.pkl"


def build_one(job: dict) -> dict:
    """Build one problem and write it beside the corpus."""

    from cleaning.decision.cost_model import load_execution_cost_model
    from cleaning.decision.problem_builder import build_decision_problem
    from cleaning.interfaces.candidate_task_set_io import load_candidate_task_set

    directory = Path(job["directory"])
    instance_id = job["instance_id"]
    started = time.perf_counter()
    task_set = load_candidate_task_set(
        directory / job["json"], directory / job["npz"]
    )
    cost_model = load_execution_cost_model(
        float(task_set.tool_profile["deployment_mm_per_px"])
    )
    problem = build_decision_problem(task_set, cost_model)
    target = problem_path(directory, instance_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = pickle.dumps(problem, protocol=5)
    target.write_bytes(payload)
    return {
        "instance_id": instance_id,
        "problem": str(target.relative_to(directory)),
        "problem_sha256": hashlib.sha256(payload).hexdigest(),
        "problem_bytes": len(payload),
        "nodes": len(problem.nodes),
        "groups": len(problem.plan_groups),
        "seconds": time.perf_counter() - started,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-sets", type=Path, default=_REPO_ROOT / "data" / "task_sets")
    parser.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    directory = args.task_sets
    manifest_path = directory / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    jobs = [
        {"directory": str(directory), "instance_id": item["instance_id"],
         "json": item["json"], "npz": item["npz"]}
        for item in manifest["instances"]
        if not item.get("empty")
    ]
    if not args.force and manifest.get("problem_cache"):
        print(json.dumps({"skipped": True, "reason": "problem cache already built"}))
        return 0

    results = {}
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(build_one, job): job for job in jobs}
        for index, future in enumerate(as_completed(futures), start=1):
            record = future.result()
            results[record["instance_id"]] = record
            print(
                f"[{index}/{len(jobs)}] {record['instance_id']} nodes={record['nodes']} "
                f"{record['problem_bytes']/1e6:.0f}MB {record['seconds']:.1f}s",
                file=sys.stderr,
                flush=True,
            )

    for item in manifest["instances"]:
        record = results.get(item["instance_id"])
        if record is None:
            continue
        item["problem"] = record["problem"]
        item["problem_sha256"] = record["problem_sha256"]
        item["problem_bytes"] = record["problem_bytes"]
        item["nodes"] = record["nodes"]
        item["plan_groups"] = record["groups"]
    manifest["problem_cache"] = {
        "kind": "pickled_decision_problem",
        "note": (
            "DecisionProblem built once from the task set and pickled; keyed by the "
            "task set's own hashes so a regenerated or repacked task set invalidates it"
        ),
        "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "instances": len(results),
        "bytes": sum(record["problem_bytes"] for record in results.values()),
        "seconds": time.perf_counter() - started,
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "instances": len(results),
                "bytes": manifest["problem_cache"]["bytes"],
                "seconds": round(time.perf_counter() - started, 1),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
