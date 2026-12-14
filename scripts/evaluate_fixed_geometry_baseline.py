"""Standalone fixed-geometry control arm evaluation.

Runs the old bounded beam search (``JointCostBaseline``) over fixed existing
``DecisionProblem`` nodes and reports its time / coverage / solve seconds under
the explicit name ``fixed_geometry``.  This script is the only caller of the
fixed-geometry search; the main policy, trainer and ``main.py plan`` never call
it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def main(argv=None) -> int:
    from cleaning.decision.baselines.joint_cost import JointCostBaseline
    from cleaning.decision.cost_model import load_execution_cost_model
    from cleaning.decision.evaluator import evaluate_decision
    from cleaning.decision.problem_builder import build_decision_problem
    from cleaning.decision.validator import validate_decision
    from cleaning.interfaces.candidate_task_set_io import load_candidate_task_set

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="CandidateTaskSet .json")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    npz = args.input.with_suffix(".npz")
    task_set = load_candidate_task_set(args.input, npz if npz.is_file() else None)
    cost_model = load_execution_cost_model(
        float(task_set.tool_profile["deployment_mm_per_px"])
    )
    problem = build_decision_problem(task_set, cost_model)
    started = time.perf_counter()
    result = JointCostBaseline().solve(problem)
    solve_seconds = time.perf_counter() - started
    validate_decision(problem, result)
    breakdown = evaluate_decision(problem, result) if result.legal else {}
    payload = {
        "arm": "fixed_geometry",
        "model_id": result.model_id,
        "task_id": task_set.task_id,
        "legal": bool(result.legal),
        "failure_reasons": list(result.failure_reasons),
        "selected_plans": len(result.selected_plan_ids),
        "selected_units": len(result.selected_unit_ids),
        "coverage_status": dict(result.coverage_status),
        "cost_breakdown": dict(breakdown),
        "total_s": breakdown.get("total_s"),
        "solve_seconds": solve_seconds,
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
    print(json.dumps({key: payload[key] for key in ("arm", "legal", "total_s", "solve_seconds")}))
    return 0 if result.legal else 1


if __name__ == "__main__":
    raise SystemExit(main())
