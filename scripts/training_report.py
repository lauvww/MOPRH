"""Assemble the numbers a training report must cite, from the run's own artefacts.

Nothing is recomputed here: the freeze evidence, the history and the joint-policy
evaluation all come from files the run wrote, so the report cannot disagree with
the run. This script only aggregates and prints.

    ./.conda/bin/python scripts/training_report.py --output-dir results/morph_joint_motion
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load(path: Path, default=None):
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _history(path: Path):
    import csv

    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _float(row, key):
    value = row.get(key)
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=_REPO_ROOT / "results" / "morph_joint_motion")
    args = parser.parse_args(argv)
    run = args.output_dir

    summary = _load(run / "training_summary.json", {})
    split = _load(run / "split_manifest.json", {})
    three = _load(run / "joint_policy_evaluation.json", {})
    history = _history(run / "training_history.csv")

    print("== run ==")
    for key in (
        "epochs_run", "max_epochs", "stopped_early", "best_epoch", "total_seconds",
        "seconds_per_epoch", "device", "base_checkpoint_sha256", "adapter_hash",
        "adapter_parameter_count", "frozen_parameter_count", "dataset_manifest_hash", "checkpoint_format",
        "code_version", "torch", "cuda",
    ):
        print(f"  {key}: {summary.get(key)}")
    print(f"  best_validation: {json.dumps(summary.get('best_validation', {}), ensure_ascii=False)[:400]}")

    print("\n== freeze ==")
    deltas = [_float(row, "pretrained_max_delta") for row in history]
    grads = [_float(row, "pretrained_gradient_norm") for row in history]
    print(f"  epochs with history: {len(history)}")
    print(f"  pretrained max|delta| values: {sorted(set(d for d in deltas if d is not None))}")
    print(f"  pretrained gradient norms: {sorted(set(g for g in grads if g is not None))}")
    print(f"  adapter parameter count column: {sorted(set(row.get('adapter_parameters') for row in history))}")

    print("\n== split ==")
    print(json.dumps(split.get("counts", {}), ensure_ascii=False))
    print(f"  groups: {split.get('group_count')}  instances: {split.get('instance_count')}")
    print(f"  evaluation_only: {split.get('evaluation_only')}")
    print(f"  excluded: {split.get('excluded')}")

    if history:
        print("\n== history (first / middle / last / best) ==")
        def line(row):
            return (
                f"    epoch {row['epoch']:>3}  train_cost={row['train_cost'][:8]}  "
                f"val_cost={(row['validation_cost'] or 'n/a')[:10]}  "
                f"rel={(row['relative_improvement'] or 'n/a')[:10]}  "
                f"H={row['entropy'][:7]}  |g|={row['gradient_norm'][:7]}  "
                f"t={row['epoch_seconds'][:7]}s  skipped={row['low_diversity_groups']}"
            )

        print(line(history[0]))
        print(line(history[len(history) // 2]))
        print(line(history[-1]))
        scored = [row for row in history if _float(row, "validation_cost") is not None]
        if scored:
            best = min(scored, key=lambda row: _float(row, "validation_cost"))
            print("  best:")
            print(line(best))

    if three:
        print("\n== three arms ==")
        for split_name, block in three.get("splits", {}).items():
            print(f"  {split_name}: {block['instances']} instances")
            for arm, metrics in block["arms"].items():
                print(
                    f"    {arm:<16} mean={metrics['mean_total_s']:.3f} "
                    f"diff={metrics['paired_difference_mean_s']:+.3f} "
                    f"W/L/T={metrics['wins']}/{metrics['losses']}/{metrics['ties']} "
                    f"feas={metrics['feasibility_rate']:.3f} "
                    f"sweep={metrics['mean_sweep_s']:.1f} turn={metrics['mean_turn_s']:.1f} "
                    f"contact={metrics['mean_contact_switch_s']:.2f} "
                    f"transfer={metrics['mean_transfer_s']:.1f} "
                    f"cov_min={metrics['coverage_min_fraction']:.5f} "
                    f"shortfall={metrics['coverage_shortfall_px_total']}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
