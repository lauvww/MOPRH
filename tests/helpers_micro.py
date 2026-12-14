"""Shared micro-instance builders for the consolidated decision tests."""

from __future__ import annotations

import numpy as np

from cleaning.contracts.candidate_task_set import CandidateTaskSet, CoverageConstraint
from cleaning.contracts.cleaning_task import CleaningTaskRegion
from cleaning.contracts.geometry import coverage_geometry
from cleaning.decision.cost_model import ExecutionCostModel
from cleaning.decision.problem_builder import build_decision_problem
from cleaning.contracts.enums import ExecutionRole
from cleaning.primitives.parametric import ToolProfile
from cleaning.primitives.parametric.program import instantiate_component
from cleaning.representation.domain_builder import build_planning_domain

MODEL = ExecutionCostModel(50.0, 120.0, 0.4, 0.25, 0.2, 30.0)
TOOL_PROFILE = {
    "deployment_mm_per_px": 0.2,
    "effective_coverage_diameter_mm": 30.0,
    "effective_coverage_diameter_px": 150.0,
    "route_spacing_px": 120.0,
    "turn_threshold_deg": 30.0,
}


def micro_target_mask(kind: str = "disc", size: int = 260) -> np.ndarray:
    """A synthetic target mask that is genuinely actionable at 150 px tool."""

    yy, xx = np.mgrid[0:size, 0:size]
    if kind == "two_discs":
        first = (xx - 75.0) ** 2 + (yy - 130.0) ** 2 <= 58.0**2
        second = (xx - 185.0) ** 2 + (yy - 130.0) ** 2 <= 58.0**2
        return first | second
    if kind == "dumbbell":
        left = (xx - 65.0) ** 2 + (yy - 130.0) ** 2 <= 52.0**2
        right = (xx - 195.0) ** 2 + (yy - 130.0) ** 2 <= 52.0**2
        bar = (np.abs(yy - 130.0) <= 14.0) & (xx >= 65.0) & (xx <= 195.0)
        return left | right | bar
    return (xx - 130.0) ** 2 + (yy - 130.0) ** 2 <= 82.0**2


def micro_task_set(
    masks: dict[str, np.ndarray],
    *,
    origins: dict[str, tuple[int, int]] | None = None,
    tool_profile: dict | None = None,
    minimum_fraction: float = 0.9,
):
    """Build a CandidateTaskSet with planning_domain for synthetic targets."""

    origins = origins or {target: (0, 0) for target in masks}
    profile = dict(tool_profile or TOOL_PROFILE)
    domain_targets = [
        {
            "target_id": str(target),
            "mask": np.asarray(masks[target], dtype=bool),
            "origin_xy": [int(origins[target][0]), int(origins[target][1])],
            "branch_paths": [],
        }
        for target in masks
    ]
    domain = build_planning_domain(
        task_id="micro", targets=domain_targets, tool_profile=profile
    )
    targets = []
    constraints = []
    tool = ToolProfile.from_dict(
        {
            "radius_px": float(profile["effective_coverage_diameter_px"]) / 2.0,
            "spacing_px": float(profile["route_spacing_px"]),
            "turn_threshold_deg": float(profile.get("turn_threshold_deg", 30.0)),
        }
    )
    for target_id in sorted(masks):
        mask = np.asarray(masks[target_id], dtype=bool)
        origin = origins[target_id]
        # Declared candidate plans (paper one) give the static global context
        # real candidate nodes; the decision layer still generates its own
        # geometry and never consumes these units as choices.
        plans = []
        for primitive in ("area", "contour", "branch"):
            records = domain.parameter_records(str(target_id), primitive)
            if not records:
                continue
            component = instantiate_component(
                plan_id=f"{target_id}:candidate",
                target_id=str(target_id),
                primitive=primitive,
                parameters=dict(records[0]),
                region_mask=mask,
                origin=tuple(origin),
                tool_profile=tool,
                branch_paths=domain.branch_paths(str(target_id)),
                execution_role=ExecutionRole.REQUIRED.value,
            )
            plans.append(component.plan)
            break
        targets.append(
            CleaningTaskRegion(
                target_id=str(target_id),
                region_geometry=coverage_geometry(mask, origin),
                motion_plans=plans,
            )
        )
        constraints.append(
            CoverageConstraint(
                constraint_id=f"coverage:{target_id}",
                target_id=str(target_id),
                minimum_fraction=float(minimum_fraction),
                required_geometry={
                    "mask": mask.copy(),
                    "origin_xy": [int(origin[0]), int(origin[1])],
                },
            )
        )
    task_set = CandidateTaskSet(
        schema_version="candidate-task-set/2.1",
        task_id="micro",
        coordinate_frame="image_pixels",
        coordinate_unit="px",
        tool_profile=profile,
        targets=targets,
        coverage_constraints=constraints,
        planning_domain=domain,
    )
    return task_set, build_decision_problem(task_set, MODEL, initial_pose=None)


_SOLVE_CACHE = {}


def solve_with_joint_policy(problem, *, seed: int = 0):
    """Cached greedy solve by the single joint motion policy (tests only)."""

    key = (str(problem.task_id), seed, len(problem.nodes))
    cached = _SOLVE_CACHE.get(key)
    if cached is not None:
        return cached
    from cleaning.decision.models.rrnco.model import RrncoDecisionModel
    from cleaning.decision.problem_builder import materialize_decision_problem

    decision = RrncoDecisionModel(seed=seed).solve(problem)
    final_problem = materialize_decision_problem(problem, decision)
    _SOLVE_CACHE[key] = (decision, final_problem)
    return _SOLVE_CACHE[key]
