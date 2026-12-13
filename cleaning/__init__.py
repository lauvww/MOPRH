"""Cleaning task representation and joint routing (dual-paper pipeline).

The package is imported as ``cleaning``. Importing it under any other name
(for example ``PRISM.cleaning``) would create a second copy of every class,
so ``isinstance`` checks across the two names would silently fail. The guard
below turns that latent bug into an immediate, explicit error.
"""

from __future__ import annotations

import sys

# The canonical module name of this package. ``__name__`` is exactly this for
# ``import cleaning``; anything else means the package was reached through a
# different sys.path entry (``PRISM.cleaning``, an installed copy, ...).
_CANONICAL = "cleaning"

if __name__ != _CANONICAL:  # pragma: no cover - exercised by an explicit test
    raise ImportError(
        f"cleaning must be imported as {_CANONICAL!r}, not {__name__!r}: the "
        "same package under two module names creates duplicate class objects, "
        "so isinstance() checks between them fail. Import 'cleaning.*' instead "
        "(and keep the repository root on sys.path without a package-relative "
        "prefix)."
    )

# Fail fast if an earlier import already registered a second copy of this
# very package: that is the same duplication problem arriving from the other
# direction, and it must not pass silently either. Matching on the file path
# (not the name) keeps unrelated modules called "*.cleaning" out of it.
_this_file = globals().get("__file__")
_duplicates = sorted(
    name
    for name, module in list(sys.modules.items())
    if name != _CANONICAL
    and getattr(module, "__file__", None) == _this_file
)
if _duplicates:  # pragma: no cover - defensive
    raise ImportError(
        f"cleaning was already imported as another module name: {_duplicates}. "
        "Remove that import path; only 'cleaning.*' is supported."
    )

from .contracts.candidate_task_set import CandidateTaskSet, CoverageConstraint
from .contracts.cleaning_task import CleaningTaskRegion
from .contracts.motion_plan import MotionPlan
from .contracts.motion_unit import MotionUnit, Pose
from .representation.pipeline import build_candidate_task_set

__all__ = [
    "CandidateTaskSet",
    "CleaningTaskRegion",
    "CoverageConstraint",
    "MotionPlan",
    "MotionUnit",
    "Pose",
    "build_candidate_task_set",
]


def plan_candidate_task_set(task_set, *, decision_model=None, cost_model=None, initial_pose=None):
    """Run the joint decision layer and export the assembled route.

    The default is the neural joint model. A missing or unverifiable checkpoint
    raises instead of quietly substituting a baseline: a plan produced by a
    different method must never be returned under this function's name.
    """

    from .decision.cost_model import load_execution_cost_model
    from .decision.evaluator import evaluate_decision
    from .decision.problem_builder import build_decision_problem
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
    validate_decision(problem, result)
    result.cost_breakdown = evaluate_decision(problem, result)
    return problem, result, export_trajectory(
        task_set, result, initial_pose=initial_pose, cost_model=cost_model
    )
