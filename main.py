"""Cleaning pipeline CLI: represent a mask, then plan over its task set.

    python main.py represent --input mask.png --output task_set.json
    python main.py plan      --input task_set.json --output route.json

``represent`` runs only the representation layer; ``plan`` runs only the
decision and trajectory layers and never regenerates plans or units. The
geometry archive is derived as the same-stem ``.npz`` next to the JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cleaning.configuration import load_representation_settings  # noqa: E402
from cleaning.contracts.pose import Pose  # noqa: E402
from cleaning.decision.baselines.declared_geometry import DeclaredGeometryBaseline  # noqa: E402
from cleaning.decision.baselines.joint_cost import JointCostBaseline  # noqa: E402
from cleaning.decision.cost_model import load_execution_cost_model  # noqa: E402
from cleaning.decision.evaluator import evaluate_decision  # noqa: E402
from cleaning.decision.models.rrnco.model import RrncoDecisionModel  # noqa: E402
from cleaning.decision.problem_builder import build_decision_problem  # noqa: E402
from cleaning.decision.validator import validate_decision  # noqa: E402
from cleaning.interfaces.candidate_task_set_io import (  # noqa: E402
    load_candidate_task_set,
    save_candidate_task_set,
)
from cleaning.representation.pipeline import build_candidate_task_set  # noqa: E402
from cleaning.trajectory.route_exporter import export_trajectory  # noqa: E402

_MODELS = {
    "declared_geometry": DeclaredGeometryBaseline,
    "joint_cost": JointCostBaseline,
    "rrnco": RrncoDecisionModel,
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prism",
        description="Represent a final cleaning mask, then jointly plan its route.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    represent = sub.add_parser(
        "represent", help="Build a CandidateTaskSet (targets, plans, units) from a final mask."
    )
    represent.add_argument("--input", required=True, type=Path, help="final binary mask image")
    represent.add_argument("--output", required=True, type=Path, help="output .json; .npz is derived")
    represent.add_argument("--task-id", default=None)
    represent.add_argument("--config-dir", type=Path, default=None)

    plan = sub.add_parser(
        "plan", help="Select plans/variants, order the route and export the trajectory."
    )
    plan.add_argument("--input", required=True, type=Path, help="CandidateTaskSet .json")
    plan.add_argument("--output", required=True, type=Path, help="output route .json")
    plan.add_argument(
        "--model",
        choices=sorted(_MODELS),
        default="rrnco",
        help=(
            "decision model (default: the joint neural model). A missing or "
            "unverifiable checkpoint is an error, never a silent fallback to a baseline."
        ),
    )
    plan.add_argument(
        "--initial-pose",
        nargs=3,
        type=float,
        metavar=("X", "Y", "HEADING_RAD"),
        default=None,
        help="optional open-route start pose",
    )
    return parser


def _derived_npz(json_path: Path) -> Path:
    return json_path.with_suffix(".npz")


def _represent(args) -> int:
    if not args.input.is_file():
        raise FileNotFoundError(f"mask not found: {args.input}")
    mask = np.asarray(Image.open(args.input)) > 0
    settings = load_representation_settings(args.config_dir)
    task_set = build_candidate_task_set(mask, settings, task_id=args.task_id or args.input.stem)
    save_candidate_task_set(task_set, args.output, _derived_npz(args.output))
    print(
        json.dumps(
            {
                "task_id": task_set.task_id,
                "targets": len(task_set.targets),
                "plans": sum(len(target.motion_plans) for target in task_set.targets),
                "motion_units": len(task_set.units()),
                "json": str(args.output),
                "npz": str(_derived_npz(args.output)),
            },
            ensure_ascii=False,
        )
    )
    return 0


def _plan(args) -> int:
    if not args.input.is_file():
        raise FileNotFoundError(f"task set not found: {args.input}")
    task_set = load_candidate_task_set(args.input, _derived_npz(args.input))
    cost_model = load_execution_cost_model(float(task_set.tool_profile["deployment_mm_per_px"]))
    initial_pose = Pose(*args.initial_pose) if args.initial_pose is not None else None
    problem = build_decision_problem(task_set, cost_model, initial_pose=initial_pose)
    decision = _MODELS[args.model]().solve(problem)
    validate_decision(problem, decision)
    decision.cost_breakdown = evaluate_decision(problem, decision)
    payload = export_trajectory(
        task_set, decision, initial_pose=initial_pose, cost_model=cost_model
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "task_id": task_set.task_id,
                "selected_plans": len(decision.selected_plan_ids),
                "selected_units": len(decision.selected_unit_ids),
                "legal": decision.legal,
                "total_s": decision.cost_breakdown.get("total_s"),
                "output": str(args.output),
            },
            ensure_ascii=False,
        )
    )
    return 0


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "represent":
        return _represent(args)
    if args.command == "plan":
        return _plan(args)
    raise ValueError(f"unsupported command {args.command!r}")


if __name__ == "__main__":
    raise SystemExit(main())
