"""Pre-compute the cost reference (``JointCostBaseline``) for the corpus.

The reference price ``J_ref`` is the reward's denominator, and the beam search
behind it is not cheap: on the largest usable basins it takes tens of seconds.
It is a *constant* per problem, so solving it once and persisting it is what makes
an epoch's cost predictable and a resumed run comparable with the interrupted one.

This script only calls the repository's own baseline; it changes no cost, no
threshold and no search budget. Results are merged into
``results/rrnco_training/joint_cost_reference.json`` (the same file the trainer
reads and writes), so running it before training is purely an optimisation.

    ./.conda/bin/python scripts/precompute_reference_costs.py --workers 12
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def solve_one(job: dict) -> dict:
    from cleaning.decision.baselines.joint_cost import JointCostBaseline, JointSearchSettings
    from cleaning.decision.training.dataset import TaskSetCorpus

    corpus = TaskSetCorpus(job["task_sets"], verify_hashes=False)
    instance_id = job["instance_id"]
    started = time.perf_counter()
    problem = corpus.load_problem(instance_id)
    result = JointCostBaseline(settings=JointSearchSettings.load()).solve(problem)
    if not result.legal:
        raise RuntimeError(
            f"{instance_id}: reference is illegal: " + "; ".join(result.failure_reasons)
        )
    return {
        "instance_id": instance_id,
        "reference_cost_s": float(result.cost_breakdown["total_s"]),
        "legal": bool(result.legal),
        "nodes": len(problem.nodes),
        "seconds": time.perf_counter() - started,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-sets", type=Path, default=_REPO_ROOT / "data" / "task_sets")
    parser.add_argument(
        "--output",
        type=Path,
        default=_REPO_ROOT / "results" / "rrnco_training" / "joint_cost_reference.json",
    )
    parser.add_argument("--workers", type=int, default=max(1, min(12, os.cpu_count() or 1)))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    manifest = json.loads((args.task_sets / "MANIFEST.json").read_text(encoding="utf-8"))
    wanted = [
        item["instance_id"]
        for item in manifest["instances"]
        if not item.get("empty") and not item.get("excluded")
    ]

    existing = {}
    if args.output.is_file():
        payload = json.loads(args.output.read_text(encoding="utf-8"))
        existing = {
            str(key): float(value)
            for key, value in payload.get("reference_cost_s", {}).items()
        }
    todo = [instance_id for instance_id in wanted if instance_id not in existing]
    if args.limit is not None:
        todo = todo[: args.limit]
    print(f"{len(wanted)} usable, {len(existing)} cached, {len(todo)} to solve", flush=True)

    merged = dict(existing)
    started = time.perf_counter()
    if todo:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(
                    solve_one,
                    {"task_sets": str(args.task_sets), "instance_id": instance_id},
                ): instance_id
                for instance_id in todo
            }
            for index, future in enumerate(as_completed(futures), start=1):
                record = future.result()
                merged[record["instance_id"]] = record["reference_cost_s"]
                print(
                    f"[{index}/{len(todo)}] {record['instance_id']} nodes={record['nodes']} "
                    f"total_s={record['reference_cost_s']:.3f} {record['seconds']:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )
                if index % 10 == 0:
                    _write(args.output, merged)

    _write(args.output, merged)
    print(
        json.dumps(
            {
                "instances": len(merged),
                "solved_now": len(todo),
                "output": str(args.output),
                "seconds": round(time.perf_counter() - started, 1),
            }
        )
    )
    return 0


def _write(path: Path, cache: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "artifact": "joint_cost_reference",
                "model_id": "joint-cost-beam/1",
                "instances": len(cache),
                "reference_cost_s": dict(sorted(cache.items())),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    raise SystemExit(main())
