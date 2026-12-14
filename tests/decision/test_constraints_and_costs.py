"""Decision-layer constraints and cost facts on real generated decisions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cleaning.decision.candidate_evaluator import coverage_ratio
from cleaning.decision.cost_model import ExecutionCostModel
from cleaning.decision.evaluator import evaluate_decision
from cleaning.decision.problem_builder import (
    build_decision_problem,
    materialize_decision_problem,
)
from cleaning.decision.validator import validate_decision
from cleaning.representation.pipeline import build_candidate_task_set
from tests.helpers_micro import solve_with_joint_policy
from utils.settings import resolve_action_point_settings

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "golden_00c1387"
MASK_REL = "masks/test/204-20260829.png"
MODEL = ExecutionCostModel(50.0, 120.0, 0.4, 0.25, 0.2, 30.0)

_SETTINGS_CONFIG = {
    "action_points": {
        "mode": "hardware_aware",
        "hardware_profile": "PROVISIONAL_SIMULATION_30MM_0P20MM_PER_PX",
        "tool_effective_coverage_diameter_mm": 30.0,
        "deployment_mm_per_px": 0.2,
        "route_overlap_ratio": 0.2,
        "min_actionable_dirt_area_mm2": 8.0,
        "route_processing_max_size": 1024,
    }
}


@pytest.fixture(scope="module")
def task_set():
    mask = np.array(Image.open(FIXTURES / MASK_REL)) > 0
    return build_candidate_task_set(
        mask, resolve_action_point_settings(_SETTINGS_CONFIG), task_id="test-204"
    )


@pytest.fixture(scope="module")
def problem(task_set):
    return build_decision_problem(task_set, MODEL)


@pytest.fixture(scope="module")
def solved(problem):
    result, final_problem = solve_with_joint_policy(problem)
    validate_decision(final_problem, result)
    result.cost_breakdown = evaluate_decision(final_problem, result)
    return result, final_problem


def test_problem_keeps_the_declared_parameter_domain(problem, task_set):
    plan_ids_in_contract = {plan.plan_id for plan in task_set.plans()}
    plan_ids_in_problem = {node.plan_id for node in problem.nodes}
    assert plan_ids_in_problem == plan_ids_in_contract
    assert problem.planning_domain is not None
    assert set(problem.planning_domain.targets) == {t.target_id for t in task_set.targets}


def test_joint_result_is_legal_and_covers_every_program(solved):
    result, final_problem = solved
    assert result.legal, result.failure_reasons
    assert len(result.selected_plan_ids) == len(final_problem.plan_groups)
    by_id = {node.unit_id: node for node in final_problem.nodes}
    chosen_slots = {by_id[unit_id].slot for unit_id in result.selected_unit_ids}
    assert len(chosen_slots) == len(result.selected_unit_ids)
    assert set(result.execution_order) == set(result.selected_unit_ids)


def test_missing_mandatory_unit_is_reported(solved):
    result, final_problem = solved
    from cleaning.decision.contracts.decision_result import DecisionResult

    dropped = result.execution_order[1]
    tampered = DecisionResult(
        task_id=result.task_id,
        selected_plan_ids=list(result.selected_plan_ids),
        selected_unit_ids=[u for u in result.selected_unit_ids if u != dropped],
        selected_variant_ids={
            k: v for k, v in result.selected_variant_ids.items() if k != dropped
        },
        execution_order=[u for u in result.execution_order if u != dropped],
    )
    validate_decision(final_problem, tampered)
    assert tampered.legal is False
    assert any("mandatory motion unit" in reason and "is missing" in reason for reason in tampered.failure_reasons)


def test_two_variants_of_one_geometry_are_reported(solved):
    result, final_problem = solved
    from cleaning.decision.contracts.decision_result import DecisionResult

    chosen = result.execution_order[0]
    node = next(item for item in final_problem.nodes if item.unit_id == chosen)
    siblings = [
        other for other in final_problem.nodes
        if other.slot == node.slot and other.unit_id != node.unit_id
    ]
    if not siblings:
        pytest.skip("this slot has no second direction variant")
    sibling = siblings[0]
    tampered = DecisionResult(
        task_id=result.task_id,
        selected_plan_ids=list(result.selected_plan_ids),
        selected_unit_ids=list(result.selected_unit_ids) + [sibling.unit_id],
        selected_variant_ids={**result.selected_variant_ids, sibling.unit_id: sibling.variant_id},
        execution_order=list(result.execution_order) + [sibling.unit_id],
    )
    validate_decision(final_problem, tampered)
    assert tampered.legal is False
    assert any("exactly one variant" in reason for reason in tampered.failure_reasons)


def test_undercoverage_is_reported_with_numbers(solved):
    result, final_problem = solved
    from cleaning.decision.contracts.decision_result import DecisionResult

    target_id = next(
        constraint["target_id"]
        for constraint in final_problem.coverage_constraints
        if any(node.target_id == constraint["target_id"] for node in final_problem.nodes)
    )
    keep = [
        unit_id
        for unit_id in result.execution_order
        if next(node for node in final_problem.nodes if node.unit_id == unit_id).target_id != target_id
    ]
    tampered = DecisionResult(
        task_id=result.task_id,
        selected_plan_ids=list(result.selected_plan_ids),
        selected_unit_ids=list(keep),
        selected_variant_ids={k: v for k, v in result.selected_variant_ids.items() if k in keep},
        execution_order=list(keep),
    )
    validate_decision(final_problem, tampered)
    assert tampered.legal is False
    assert any("coverage constraint" in reason and "unmet" in reason for reason in tampered.failure_reasons)
    status = tampered.coverage_status[f"coverage:{target_id}"]
    assert status["missing_pixels"] > 0


def test_order_that_is_not_the_selection_is_reported(solved):
    result, final_problem = solved
    from cleaning.decision.contracts.decision_result import DecisionResult

    tampered = DecisionResult(
        task_id=result.task_id,
        selected_plan_ids=list(result.selected_plan_ids),
        selected_unit_ids=list(result.selected_unit_ids),
        selected_variant_ids=dict(result.selected_variant_ids),
        execution_order=list(result.execution_order)[:-1],
    )
    validate_decision(final_problem, tampered)
    assert tampered.legal is False
    assert any("execution_order must contain each selected unit exactly once" in reason for reason in tampered.failure_reasons)


def test_evaluator_recomputes_and_costs_the_open_route(solved):
    result, final_problem = solved
    breakdown = evaluate_decision(final_problem, result)
    assert breakdown["unit_count"] == len(result.execution_order)
    assert breakdown["initial_transition_s"] >= 0.0
    assert breakdown["total_s"] == pytest.approx(
        breakdown["internal_execution_s"]
        + breakdown["transition_s"]
        + breakdown["initial_transition_s"]
    )
    costs = final_problem.transition_cost_s
    assert not np.array_equal(costs, costs.T)


def test_transition_costs_are_asymmetric_on_real_geometry(solved):
    result, final_problem = solved
    costs = final_problem.transition_cost_s
    feasible = final_problem.transition_feasible
    pairs = [
        (i, j)
        for i in range(len(final_problem.nodes))
        for j in range(len(final_problem.nodes))
        if feasible[i, j] and feasible[j, i] and abs(costs[i, j] - costs[j, i]) > 1e-9
    ]
    assert pairs, "directed transition costs must differ in the two directions"


def test_coverage_ratio_is_measured_in_the_requirement_frame(solved):
    result, final_problem = solved
    by_id = {node.unit_id: node for node in final_problem.nodes}
    selected = [by_id[unit_id] for unit_id in result.selected_unit_ids]
    constraint = final_problem.coverage_constraints[0]
    ratio = coverage_ratio(selected, constraint["required_geometry"])
    assert 0.0 <= ratio <= 1.0
    status = result.coverage_status[constraint["constraint_id"]]
    assert status["coverage_fraction"] == pytest.approx(ratio, abs=1e-12)


def test_posed_problem_solves_and_adds_approach(task_set):
    from cleaning.contracts.pose import Pose
    from tests.helpers_micro import solve_with_joint_policy

    posed = build_decision_problem(task_set, MODEL, initial_pose=Pose(0.0, 0.0, 0.0))
    result, final_problem = solve_with_joint_policy(posed)
    validate_decision(final_problem, result)
    assert result.legal, result.failure_reasons
    breakdown = evaluate_decision(final_problem, result)
    assert breakdown["initial_transition_s"] >= MODEL.contact_switch_time_s
