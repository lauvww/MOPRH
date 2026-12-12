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
from ..contracts.pose import Pose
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
                    transfer_length_px=float(descriptors.get("transfer_length_px", 0.0)),
                    turn_count=int(descriptors.get("turn_count", 0)),
                    contact_switch_count=int(descriptors.get("contact_switch_count", 0)),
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
    # A node that continues a previously started pass is priced as a
    # continuation no matter which unit precedes it in the route: the flag is a
    # property of the arrival node. The hop matrix reads it per arrival node;
    # the opening cost is separate because the route's first unit has no
    # predecessor at all.
    continuous = [node.continues_previous_pass for node in nodes]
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
    )
