"""Cleaning task representation and joint motion decision (dual-paper pipeline).

The canonical package name is ``cleaning``; the repository uses ``cleaning.*``
and ``utils.*`` imports consistently, with no namespace alias or forwarding
module.
"""

from __future__ import annotations

from .contracts.candidate_task_set import CandidateTaskSet, CoverageConstraint
from .contracts.cleaning_task import CleaningTaskRegion
from .contracts.motion_plan import MotionPlan
from .contracts.motion_unit import MotionUnit, Pose
from .contracts.planning_domain import PlanningDomain
from .representation.pipeline import build_candidate_task_set

__all__ = [
    "CandidateTaskSet",
    "CleaningTaskRegion",
    "CoverageConstraint",
    "MotionPlan",
    "MotionUnit",
    "PlanningDomain",
    "Pose",
    "build_candidate_task_set",
]


def plan_candidate_task_set(task_set, *, decision_model=None, cost_model=None, initial_pose=None):
    """Run the single joint motion policy and export the assembled route.

    Returns the final materialised problem, the decision result and the exported
    route.  A missing or unverifiable checkpoint raises instead of substituting a
    baseline.
    """

    from .decision.cost_model import load_execution_cost_model
    from .decision.evaluator import evaluate_decision
    from .decision.problem_builder import (
        build_decision_problem,
        materialize_decision_problem,
    )
    from .decision.validator import validate_decision
    from .trajectory.route_exporter import export_trajectory

    if cost_model is None:
        cost_model = load_execution_cost_model(
            float(task_set.tool_profile.get("deployment_mm_per_px", 0.0))
        )
    if decision_model is None:
        from .decision.models.rrnco.model import RrncoDecisionModel

        decision_model = RrncoDecisionModel()
    problem = build_decision_problem(task_set, cost_model, initial_pose=initial_pose)
    result = decision_model.solve(problem)
    final_problem = materialize_decision_problem(problem, result)
    validate_decision(final_problem, result)
    result.cost_breakdown = evaluate_decision(final_problem, result)
    return final_problem, result, export_trajectory(
        task_set, result, initial_pose=initial_pose, cost_model=cost_model
    )
