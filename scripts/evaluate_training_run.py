"""Three-arm evaluation of a training run, on the validation and test splits.

The three arms are the same decoder with three different adapters, so any
difference is attributable to the adapter and nothing else:

* ``initial_adapter`` -- a freshly loaded policy, i.e. the deterministic
  initialisation training started from;
* ``best_adapter`` -- the checkpoint with the lowest validation cost during the
  run;
* ``joint_cost`` -- the cost-only search, i.e. the reward's own reference.

Every row is a greedy decode, judged by ``validate_decision`` and priced by
``evaluate_decision``; the five cost components come from expanding the same
selected route through the trajectory exporter. The JointCost arm reports its own
``internal/transition/initial`` split plus the trajectory components, so the two
sides of the table are comparable term by term.

    ./.conda/bin/python scripts/evaluate_training_run.py \
        --output-dir results/rrnco_training
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _mean(values):
    values = [float(value) for value in values]
    return sum(values) / len(values) if values else float("nan")


def arms(run_dir: Path):
    """Return ``(name, loader)`` pairs; the loader mutates a policy in place."""

    from cleaning.decision.models.rrnco.loader import load_policy
    from cleaning.decision.training.checkpoint import load_adapter_checkpoint

    best = run_dir / "best_adapter.ckpt"

    def initial(policy):
        return policy

    def trained(policy):
        load_adapter_checkpoint(best, policy)
        return policy

    return [("initial_adapter", initial), ("best_adapter", trained)]


def evaluate_arm(policy, corpus, split, instance_ids, structures, reference, loader):
    """Decode every instance with one adapter, loading the policy once."""

    from cleaning.decision.training.validation import evaluate_instance

    loader(policy)
    policy.eval()
    rows = []
    for instance_id in instance_ids:
        rows.append(
            evaluate_instance(
                policy,
                corpus,
                instance_id,
                split=split,
                structures=structures,
                reference=reference,
            )
        )
    return rows


def evaluate_joint_cost(corpus, split, instance_ids, reference):
    from cleaning.decision.baselines.joint_cost import JointCostBaseline, JointSearchSettings
    from cleaning.decision.evaluator import evaluate_decision
    from cleaning.decision.validator import validate_decision
    from cleaning.decision.training.validation import cost_components

    baseline = JointCostBaseline(settings=JointSearchSettings.load())
    rows = []
    for instance_id in instance_ids:
        problem = corpus.load_problem(instance_id)
        task_set = corpus.load_task_set(instance_id)
        cost_model = corpus.cost_model(instance_id)
        result = baseline.solve(problem)
        validate_decision(problem, result)
        breakdown = evaluate_decision(problem, result)
        components = cost_components(task_set, result, cost_model)
        rows.append(
            {
                "instance_id": instance_id,
                "split": split,
                "legal": bool(result.legal),
                "total_s": float(breakdown["total_s"]),
                "internal_execution_s": float(breakdown["internal_execution_s"]),
                "transition_s": float(breakdown["transition_s"]),
                "initial_transition_s": float(breakdown["initial_transition_s"]),
                **components,
                "joint_cost_reference_s": reference.get(instance_id, float("nan")),
                "unit_count": int(breakdown.get("unit_count", 0)),
                "selected_plan_ids": list(result.selected_plan_ids),
                "coverage_min_fraction": (
                    min(
                        (
                            float(status.get("coverage_fraction", 1.0))
                            for status in (result.coverage_status or {}).values()
                        ),
                        default=1.0,
                    )
                ),
                "coverage_shortfall_px": int(
                    sum(
                        int(status.get("coverage_shortfall_px") or 0)
                        for status in (result.coverage_status or {}).values()
                    )
                ),
                "unsatisfied_constraints": int(
                    sum(
                        1
                        for status in (result.coverage_status or {}).values()
                        if not status.get("satisfied", False)
                    )
                ),
            }
        )
    return rows


def summarise(rows):
    legal = [row for row in rows if row["legal"]]
    totals = [row["total_s"] for row in legal]
    refs = [row["joint_cost_reference_s"] for row in legal]
    diffs = [row["total_s"] - row["joint_cost_reference_s"] for row in legal]
    return {
        "instances": len(rows),
        "illegal": len(rows) - len(legal),
        "feasibility_rate": len(legal) / len(rows) if rows else 0.0,
        "mean_total_s": _mean(totals),
        "median_total_s": sorted(totals)[len(totals) // 2] if totals else float("nan"),
        "mean_reference_s": _mean(refs),
        "paired_difference_mean_s": _mean(diffs),
        "paired_difference_median_s": sorted(diffs)[len(diffs) // 2] if diffs else float("nan"),
        "wins": sum(1 for value in diffs if value < -1e-9),
        "losses": sum(1 for value in diffs if value > 1e-9),
        "ties": sum(1 for value in diffs if abs(value) <= 1e-9),
        "mean_sweep_s": _mean([row["sweep_s"] for row in legal]),
        "mean_turn_s": _mean([row["turn_s"] for row in legal]),
        "mean_contact_switch_s": _mean([row["contact_switch_s"] for row in legal]),
        "mean_transfer_s": _mean([row["transfer_s"] for row in legal]),
        "mean_initial_transition_s": _mean([row["initial_transition_s"] for row in legal]),
        "mean_internal_execution_s": _mean([row["internal_execution_s"] for row in legal]),
        "coverage_min_fraction": min(
            (row["coverage_min_fraction"] for row in legal), default=0.0
        ),
        "coverage_shortfall_px_total": sum(
            int(row["coverage_shortfall_px"]) for row in legal
        ),
        "coverage_unsatisfied_total": sum(
            int(row["unsatisfied_constraints"]) for row in legal
        ),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=_REPO_ROOT / "results" / "rrnco_training")
    parser.add_argument("--task-sets", type=Path, default=_REPO_ROOT / "data" / "task_sets")
    parser.add_argument(
        "--splits",
        default="val,test",
        help="comma-separated split names to evaluate (default: val,test)",
    )
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="reuse arms already present in three_arm_evaluation.json instead of redoing them",
    )
    args = parser.parse_args(argv)

    from cleaning.decision.training.dataset import TaskSetCorpus
    from cleaning.decision.training.group_split import load_split
    from cleaning.decision.training.rollout_sampler import StructureCache
    from cleaning.decision.models.rrnco.loader import load_policy

    run_dir = args.output_dir
    split = load_split(run_dir / "split_manifest.json")
    corpus = TaskSetCorpus(args.task_sets)
    structures = StructureCache()
    reference = json.loads(
        (run_dir / "joint_cost_reference.json").read_text(encoding="utf-8")
    )["reference_cost_s"]

    target = run_dir / "three_arm_evaluation.json"
    existing = {}
    if target.is_file():
        existing = json.loads(target.read_text(encoding="utf-8"))
    if not args.reuse:
        existing = {}
    payload = {"run_dir": str(run_dir), "splits": dict(existing.get("splits", {}))}
    policy, _report = load_policy()
    requested = [name.strip() for name in str(args.splits).split(",") if name.strip()]
    for split_name in requested:
        label = "validation" if split_name == "val" else split_name
        instance_ids = split.instances(split_name)
        done = (existing.get("splits", {}).get(label, {}) or {}).get("arms", {})
        block = {"instances": len(instance_ids), "split": split_name, "arms": dict(done)}
        for arm_name, loader in arms(run_dir):
            if arm_name in block["arms"]:
                print(f"{label}/{arm_name}: reused", flush=True)
                continue
            rows = evaluate_arm(
                policy, corpus, split_name, instance_ids, structures, reference, loader
            )
            rows = [row.as_dict() for row in rows]
            block["arms"][arm_name] = {
                **summarise(rows),
                "rows": rows,
            }
            print(
                f"{label}/{arm_name}: mean={block['arms'][arm_name]['mean_total_s']:.3f} "
                f"diff={block['arms'][arm_name]['paired_difference_mean_s']:+.3f}",
                flush=True,
            )
            payload["splits"] = {**payload["splits"], label: block}
            target.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
                encoding="utf-8",
            )
        if "joint_cost" not in block["arms"]:
            rows = evaluate_joint_cost(corpus, split_name, instance_ids, reference)
            block["arms"]["joint_cost"] = {**summarise(rows), "rows": rows}
        print(
            f"{label}/joint_cost: mean={block['arms']['joint_cost']['mean_total_s']:.3f}",
            flush=True,
        )
        payload["splits"] = {**payload["splits"], label: block}
        target.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )

    target = run_dir / "three_arm_evaluation.json"
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
