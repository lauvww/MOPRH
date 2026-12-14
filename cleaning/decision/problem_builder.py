"""Problem construction: CandidateTaskSet -> DecisionProblem.

A pure data mapping. It copies declared numbers (descriptors, poses, masks
by reference) and computes the two things the contract does not carry: the
internal cost of each node and the directed transition matrix. It never
re-rasterizes coverage and never edits geometry.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from ..contracts.candidate_task_set import CandidateTaskSet
from ..contracts.pose import Pose, continues_motion_pass
from dataclasses import dataclass
from typing import Tuple

from .contracts.decision_problem import DecisionNode, DecisionProblem, PlanGroup
from .coverage_constraints import build_coverage_constraints
from .transition_model import build_transition_costs, initial_transition_costs


def _plan_groups(task_set: CandidateTaskSet) -> List[PlanGroup]:
    """One group per (target, alternative_group_id); lone plans become required."""

    groups: List[PlanGroup] = []
    for target in task_set.targets:
        by_group: dict = {}
        required: List[str] = []
        for plan in target.motion_plans:
            if plan.alternative_group_id:
                by_group.setdefault(str(plan.alternative_group_id), []).append(plan.plan_id)
            else:
                required.append(plan.plan_id)
        for group_id, plan_ids in by_group.items():
            groups.append(
                PlanGroup(
                    group_id=str(group_id),
                    target_id=target.target_id,
                    plan_ids=list(plan_ids),
                    select_count=1,
                )
            )
        # Required plans still need a group so "select all of them" is
        # checkable rather than implicit: a one-plan group with select_count 1.
        for plan_id in required:
            groups.append(
                PlanGroup(
                    group_id=f"{plan_id}:required",
                    target_id=target.target_id,
                    plan_ids=[plan_id],
                    select_count=1,
                )
            )
    return groups


def source_problem_cost(model, sweep_length_px: float, turn_count: int) -> float:
    return float(
        model.time_s(
            sweep_length_px=float(sweep_length_px),
            transfer_length_px=0.0,
            turn_count=int(turn_count),
            contact_switch_count=0,
        )
    )


def source_problem_cost_model(problem):
    model = getattr(problem, "cost_model", None)
    if model is None:
        raise ValueError("the decision problem carries no cost model")
    return model


def build_decision_problem(
    task_set: CandidateTaskSet,
    cost_model,
    *,
    initial_pose: Optional[Pose] = None,
) -> DecisionProblem:
    """Map the contract into a decision instance without reconstructing geometry."""

    nodes: List[DecisionNode] = []
    selectable_plans = {
        plan.plan_id: bool(plan.geometry_validity.valid)
        for target in task_set.targets
        for plan in target.motion_plans
    }
    for target in task_set.targets:
        for plan in target.motion_plans:
            for unit in plan.motion_units:
                descriptors = unit.raw_descriptors
                internal = cost_model.time_s(
                    sweep_length_px=float(descriptors.get("sweep_length_px", 0.0)),
                    transfer_length_px=0.0,
                    turn_count=int(descriptors.get("turn_count", 0)),
                    contact_switch_count=0,
                )
                nodes.append(
                    DecisionNode(
                        unit_id=unit.unit_id,
                        target_id=unit.target_id,
                        plan_id=unit.plan_id,
                        primitive_type=unit.primitive_type,
                        geometry=unit.geometry,
                        entry_pose=unit.entry_pose,
                        exit_pose=unit.exit_pose,
                        execution_role=unit.execution_role,
                        alternative_group_id=unit.alternative_group_id,
                        variant_id=unit.variant_id,
                        geometry_unit_id=unit.geometry_unit_id,
                        coverage_geometry=unit.coverage_geometry,
                        internal_cost_s=float(internal),
                        geometry_valid=bool(unit.geometry_validity.valid),
                        target_coverage_fraction=float(
                            descriptors.get("target_coverage_fraction", 0.0)
                        ),
                        plan_selectable=selectable_plans.get(unit.plan_id, True),
                        pass_id=str(descriptors.get("pass_id", "")),
                        fragment_index=int(descriptors.get("fragment_index", 0)),
                        motion_direction=unit.motion_direction,
                        sweep_length_px=float(descriptors.get("sweep_length_px", 0.0)),
                        local_turn_count=int(descriptors.get("turn_count", 0)),
                        invalid_reasons=list(unit.geometry_validity.reasons),
                    )
                )
    entries = [node.entry_pose for node in nodes]
    exits = [node.exit_pose for node in nodes]
    node_valid = np.asarray([node.geometry_valid and node.plan_selectable for node in nodes], dtype=bool)
    feasible = (
        np.logical_and(node_valid[:, None], node_valid[None, :])
        if nodes
        else np.zeros((0, 0), dtype=bool)
    )
    continuous = np.asarray([
        [continues_motion_pass(a.fragment_key, b.fragment_key, a.exit_pose, b.entry_pose)
         for b in nodes]
        for a in nodes
    ], dtype=bool).reshape(len(nodes), len(nodes))
    costs, feasible = build_transition_costs(
        entries,
        exits,
        cost_model,
        feasible=feasible,
        continuous=continuous,
    )
    initial_costs = initial_transition_costs(initial_pose, entries, cost_model)
    return DecisionProblem(
        task_id=task_set.task_id,
        nodes=nodes,
        plan_groups=_plan_groups(task_set),
        transition_cost_s=costs,
        transition_feasible=feasible,
        initial_pose=initial_pose,
        initial_cost_s=initial_costs,
        coverage_constraints=build_coverage_constraints(task_set),
        coordinate_frame=task_set.coordinate_frame,
        coordinate_unit=task_set.coordinate_unit,
        metadata={
            "tool_profile": dict(task_set.tool_profile),
            "candidate_schema_version": task_set.schema_version,
            "plan_count": sum(len(target.motion_plans) for target in task_set.targets),
        },
        planning_domain=getattr(task_set, "planning_domain", None),
        skill_graph=build_static_skill_graph(task_set),
        cost_model=cost_model,
    )


@dataclass
class StaticSkillGraph:
    """Static global context from the original candidate nodes of one task set.

    The upstream candidate nodes plus their directed relations are the *static*
    global context the frozen encoder consumes.  Original candidate costs are
    never used as the transition matrix of newly generated geometry; only the
    node locations (real millimetre poses of the declared candidates) and the
    directed neighbourhood structure are carried.
    """

    node_target_ids: Tuple[str, ...]
    node_positions_mm: np.ndarray
    node_features: np.ndarray
    target_ids: Tuple[str, ...]
    target_areas_px: np.ndarray
    target_origins: np.ndarray
    edges: Tuple[Tuple[int, int], ...]


def build_static_skill_graph(task_set: CandidateTaskSet) -> StaticSkillGraph:
    profile = dict(getattr(task_set, "tool_profile", None) or {})
    mm_per_px = float(profile.get("deployment_mm_per_px", 0.0))
    if mm_per_px <= 0.0:
        # A hand-built problem without calibration still gets a finite static
        # graph (pixel units); the RRNCO encoder itself refuses a problem whose
        # tool profile lacks the real scale.
        mm_per_px = 1.0
    targets = list(getattr(task_set, "targets", []) or [])
    target_ids = [str(target.target_id) for target in targets]
    target_index = {target_id: index for index, target_id in enumerate(target_ids)}
    areas = []
    origins = []
    for target in targets:
        raw_region = getattr(target, "region_geometry", None)
        region = raw_region if isinstance(raw_region, dict) else {}
        mask = region.get("mask")
        area = int(np.asarray(mask, dtype=bool).sum()) if mask is not None else 0
        origin = region.get("origin_xy", [0, 0])
        areas.append(area)
        origins.append([int(origin[0]), int(origin[1])])
    node_target_ids: List[str] = []
    positions: List[List[float]] = []
    node_features: List[List[float]] = []
    max_area = max(1.0, float(max(areas) if areas else 1.0))
    target_area_lookup = dict(zip(target_ids, [float(a) for a in areas]))
    for target in targets:
        for plan in target.motion_plans:
            for unit in plan.motion_units:
                if unit.entry_pose is None or unit.exit_pose is None:
                    continue
                node_target_ids.append(str(target.target_id))
                positions.append(
                    [
                        0.5 * (unit.entry_pose.x + unit.exit_pose.x) * mm_per_px,
                        0.5 * (unit.entry_pose.y + unit.exit_pose.y) * mm_per_px,
                    ]
                )
                raw_primitive = str(getattr(unit, "primitive_type", "area"))
                if raw_primitive in ("branch_sweep", "branch"):
                    raw_primitive = "branch"
                elif raw_primitive in ("contour_follow", "contour"):
                    raw_primitive = "contour"
                elif raw_primitive in ("area_sweep", "area"):
                    raw_primitive = "area"
                primitive = raw_primitive
                descriptors = dict(unit.raw_descriptors or {})
                node_features.append(
                    [
                        1.0 if primitive == "area" else 0.0,
                        1.0 if primitive == "contour" else 0.0,
                        1.0 if primitive == "branch" else 0.0,
                        float(target_area_lookup[str(target.target_id)]) / max_area,
                        1.0 if getattr(unit, "variant_id", "forward") == "forward" else 0.0,
                        float(descriptors.get("target_coverage_fraction", 0.0)),
                        float(descriptors.get("sweep_length_px", 0.0)) / 2000.0,
                        float(descriptors.get("turn_count", 0)) / 64.0,
                    ]
                )
    edges: List[Tuple[int, int]] = []
    for index, node in enumerate(node_target_ids):
        for other in range(len(node_target_ids)):
            if index != other and node_target_ids[other] == node:
                # Directed within-target candidate relation (declared order).
                if index < other:
                    edges.append((index, other))
    return StaticSkillGraph(
        node_target_ids=tuple(node_target_ids),
        node_positions_mm=np.asarray(positions, dtype=np.float32).reshape(-1, 2),
        node_features=np.asarray(node_features, dtype=np.float32).reshape(-1, 8),
        target_ids=tuple(target_ids),
        target_areas_px=np.asarray(areas, dtype=np.float64),
        target_origins=np.asarray(origins, dtype=np.int64).reshape(-1, 2),
        edges=tuple(edges),
    )


def materialize_decision_problem(source_problem, result):
    """Final evaluation view from the decision's *real* generated plans.

    Maps data and costs only: the original coverage requirements and target
    ownership stay; geometry comes from ``result.generated_plans``; nothing is
    regenerated.  Validator, evaluator and trajectory all consume this final
    view.
    """

    from .transition_model import build_transition_costs, initial_transition_costs

    nodes: List[DecisionNode] = []
    plan_groups: List[PlanGroup] = []
    for program_id in sorted(result.generated_plans):
        program = result.generated_plans[program_id]
        program_plan_ids: List[str] = []
        for component in program.components:
            plan = component.plan
            plan_id = plan.plan_id
            program_plan_ids.append(plan_id)
            for unit in plan.motion_units:
                descriptors = unit.raw_descriptors
                internal = source_problem_cost(
                    source_problem_cost_model(source_problem),
                    float(descriptors.get("sweep_length_px", 0.0)),
                    int(descriptors.get("turn_count", 0)),
                )
                nodes.append(
                    DecisionNode(
                        unit_id=unit.unit_id,
                        target_id=unit.target_id,
                        plan_id=plan_id,
                        primitive_type=unit.primitive_type,
                        geometry=unit.geometry,
                        entry_pose=unit.entry_pose,
                        exit_pose=unit.exit_pose,
                        execution_role=unit.execution_role,
                        alternative_group_id=unit.alternative_group_id,
                        variant_id=unit.variant_id,
                        geometry_unit_id=unit.geometry_unit_id,
                        coverage_geometry=unit.coverage_geometry,
                        internal_cost_s=float(internal),
                        geometry_valid=bool(unit.geometry_validity.valid),
                        target_coverage_fraction=float(
                            descriptors.get("target_coverage_fraction", 0.0)
                        ),
                        plan_selectable=True,
                        pass_id=str(descriptors.get("pass_id", "")),
                        fragment_index=int(descriptors.get("fragment_index", 0)),
                        motion_direction=unit.motion_direction,
                        sweep_length_px=float(descriptors.get("sweep_length_px", 0.0)),
                        local_turn_count=int(descriptors.get("turn_count", 0)),
                        invalid_reasons=list(unit.geometry_validity.reasons),
                        program_id=str(program.program_id),
                        source_target_ids=tuple(program.source_target_ids),
                        coverage_target_ids=tuple(program.source_target_ids),
                    )
                )
        for plan_id in program_plan_ids:
            plan_groups.append(
                PlanGroup(
                    group_id=f"{plan_id}:required",
                    target_id=str(program.source_target_ids[0]),
                    plan_ids=[plan_id],
                    select_count=1,
                )
            )
    entries = [node.entry_pose for node in nodes]
    exits = [node.exit_pose for node in nodes]
    node_valid = np.asarray([node.geometry_valid for node in nodes], dtype=bool)
    feasible = (
        np.logical_and(node_valid[:, None], node_valid[None, :])
        if nodes
        else np.zeros((0, 0), dtype=bool)
    )
    continuous = np.asarray(
        [
            [
                continues_motion_pass(a.fragment_key, b.fragment_key, a.exit_pose, b.entry_pose)
                for b in nodes
            ]
            for a in nodes
        ],
        dtype=bool,
    ).reshape(len(nodes), len(nodes))
    costs, feasible = build_transition_costs(
        entries,
        exits,
        source_problem_cost_model(source_problem),
        feasible=feasible,
        continuous=continuous,
    )
    initial_costs = initial_transition_costs(
        source_problem.initial_pose, entries, source_problem_cost_model(source_problem)
    )
    return DecisionProblem(
        task_id=source_problem.task_id,
        nodes=nodes,
        plan_groups=plan_groups,
        transition_cost_s=costs,
        transition_feasible=feasible,
        initial_pose=source_problem.initial_pose,
        initial_cost_s=initial_costs,
        coverage_constraints=list(source_problem.coverage_constraints),
        coordinate_frame=source_problem.coordinate_frame,
        coordinate_unit=source_problem.coordinate_unit,
        metadata={**dict(source_problem.metadata), "materialized_from_result": True},
        planning_domain=source_problem.planning_domain,
        skill_graph=source_problem.skill_graph,
    )
