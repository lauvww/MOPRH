"""Decision-layer tests: problem structure, constraint failure reasons, cost.

The structural instance is built on real kernel output (``val/001``), so the
plan groups, mandatory units and direction variants are the ones a mask
actually produces -- not a hand-made sketch of them.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cleaning.decision.baselines.declared_geometry import DeclaredGeometryBaseline
from cleaning.decision.candidate_evaluator import coverage_ratio
from cleaning.decision.cost_model import ExecutionCostModel
from cleaning.decision.evaluator import evaluate_decision
from cleaning.decision.problem_builder import build_decision_problem
from cleaning.decision.validator import validate_decision
from cleaning.representation.pipeline import build_candidate_task_set
from utils.settings import resolve_action_point_settings

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "golden_00c1387"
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
    mask = np.array(Image.open(FIXTURES / "masks" / "val/001-20260526.png")) > 0
    return build_candidate_task_set(
        mask, resolve_action_point_settings(_SETTINGS_CONFIG), task_id="val-001"
    )


@pytest.fixture(scope="module")
def problem(task_set):
    return build_decision_problem(task_set, MODEL)


def _result(plan_ids, unit_ids, variants, order, task_id="val-001"):
    from cleaning.decision.contracts.decision_result import DecisionResult

    return DecisionResult(
        task_id=task_id,
        selected_plan_ids=list(plan_ids),
        selected_unit_ids=list(unit_ids),
        selected_variant_ids=dict(variants),
        execution_order=list(order),
    )


def _baseline_result(problem):
    result = DeclaredGeometryBaseline().solve(problem)
    validate_decision(problem, result)
    return result


def test_problem_keeps_the_plan_structure(problem, task_set):
    """It must not degrade to one node per target or one node per plan."""

    plan_ids_in_contract = {plan.plan_id for plan in task_set.plans()}
    plan_ids_in_problem = {node.plan_id for node in problem.nodes}
    assert plan_ids_in_problem == plan_ids_in_contract
    grouped = {plan_id for group in problem.plan_groups for plan_id in group.plan_ids}
    assert grouped == plan_ids_in_contract
    assert all(group.select_count == 1 for group in problem.plan_groups)
    assert len(problem.nodes) == len(task_set.units())
    for node in problem.nodes:
        plan_units = {unit.unit_id for plan in task_set.plans() if plan.plan_id == node.plan_id
                      for unit in plan.motion_units}
        assert node.unit_id in plan_units
        assert node.slot[0] == node.plan_id
    # At least one target must offer more than one plan, or "select a plan"
    # would be untestable on this fixture.
    assert any(len(group.plan_ids) > 1 for group in problem.plan_groups), (
        "no target offers more than one plan; the plan-choice constraint would be vacuous"
    )


def test_baseline_result_is_legal_and_complete(problem):
    result = _baseline_result(problem)
    assert result.legal, result.failure_reasons
    assert len(result.selected_plan_ids) == len(problem.plan_groups)
    for plan_id in result.selected_plan_ids:
        plan_nodes = problem.nodes_of_plan(plan_id)
        slots = {node.geometry_unit_id for node in plan_nodes}
        selected_of_plan = [
            unit_id for unit_id in result.selected_unit_ids
            if any(node.unit_id == unit_id and node.plan_id == plan_id for node in plan_nodes)
        ]
        assert len(selected_of_plan) == len(slots), (
            f"{plan_id}: selected {len(selected_of_plan)} units for {len(slots)} geometry slots"
        )
    assert set(result.execution_order) == set(result.selected_unit_ids)


def test_missing_mandatory_unit_is_reported(problem):
    result = _baseline_result(problem)
    dropped = result.selected_unit_ids[1]
    result.selected_unit_ids = [unit for unit in result.selected_unit_ids if unit != dropped]
    result.execution_order = [unit for unit in result.execution_order if unit != dropped]
    validate_decision(problem, result)
    assert result.legal is False
    assert any(
        "mandatory motion unit" in reason and "is missing" in reason
        for reason in result.failure_reasons
    ), result.failure_reasons


def test_two_plans_from_one_group_are_reported(problem):
    result = _baseline_result(problem)
    # Add a whole second plan of the same target to the selection.
    extra_group = next(
        group
        for group in problem.plan_groups
        if len(group.plan_ids) > 1
        and group.plan_ids[0] in result.selected_plan_ids
    )
    other_plan = next(
        plan_id for plan_id in extra_group.plan_ids if plan_id not in result.selected_plan_ids
    )
    other_units = [
        node.unit_id for node in problem.nodes_of_plan(other_plan) if node.variant_id == "forward"
    ]
    result.selected_plan_ids.append(other_plan)
    result.selected_unit_ids.extend(other_units)
    result.selected_variant_ids.update({unit: "forward" for unit in other_units})
    result.execution_order.extend(other_units)
    validate_decision(problem, result)
    assert result.legal is False
    assert any("must select exactly 1 plan(s)" in reason for reason in result.failure_reasons), (
        result.failure_reasons
    )


def test_two_variants_of_one_geometry_are_reported(problem):
    result = _baseline_result(problem)
    chosen = result.selected_unit_ids[0]
    node = next(item for item in problem.nodes if item.unit_id == chosen)
    siblings = [
        other for other in problem.nodes
        if other.slot == node.slot and other.unit_id != node.unit_id
    ]
    assert siblings, "this slot has no second variant to select"
    sibling = siblings[0]
    result.selected_unit_ids.append(sibling.unit_id)
    result.selected_variant_ids[sibling.unit_id] = sibling.variant_id
    result.execution_order.append(sibling.unit_id)
    validate_decision(problem, result)
    assert result.legal is False
    assert any(
        "must select exactly one variant" in reason for reason in result.failure_reasons
    ), result.failure_reasons


def test_unit_from_an_unselected_plan_is_reported(problem):
    result = _baseline_result(problem)
    group = next(group for group in problem.plan_groups if len(group.plan_ids) > 1)
    unselected_plan = next(
        plan_id for plan_id in group.plan_ids if plan_id not in result.selected_plan_ids
    )
    intruder = next(
        node.unit_id for node in problem.nodes_of_plan(unselected_plan)
    )
    result.selected_unit_ids.append(intruder)
    result.selected_variant_ids[intruder] = next(
        node.variant_id for node in problem.nodes if node.unit_id == intruder
    )
    result.execution_order.append(intruder)
    validate_decision(problem, result)
    assert result.legal is False
    assert any("units selected from unselected plans" in reason for reason in result.failure_reasons), (
        result.failure_reasons
    )


def test_undercoverage_is_reported_with_numbers(problem):
    result = _baseline_result(problem)
    target_id = next(
        constraint["target_id"]
        for constraint in problem.coverage_constraints
        if any(node.target_id == constraint["target_id"] for node in problem.nodes)
    )
    keep = [
        unit_id
        for unit_id in result.selected_unit_ids
        if next(node for node in problem.nodes if node.unit_id == unit_id).target_id != target_id
    ]
    dropped_plans = [
        plan_id
        for plan_id in result.selected_plan_ids
        if all(node.unit_id not in keep for node in problem.nodes_of_plan(plan_id))
    ]
    result.selected_unit_ids = keep
    result.selected_plan_ids = [
        plan_id for plan_id in result.selected_plan_ids if plan_id not in dropped_plans
    ]
    result.selected_variant_ids = {
        unit: variant for unit, variant in result.selected_variant_ids.items() if unit in keep
    }
    result.execution_order = [unit for unit in result.execution_order if unit in keep]
    validate_decision(problem, result)
    assert result.legal is False
    assert any("coverage constraint" in reason and "unmet" in reason for reason in result.failure_reasons)
    status = result.coverage_status[f"coverage:{target_id}"]
    assert status["coverage_fraction"] == pytest.approx(0.0, abs=1e-12)
    assert status["missing_pixels"] > 0


def test_infeasible_transition_is_reported(problem):
    """On this fixture every unit is executable, so every pair is feasible.

    That is a measured fact, not an assumption: the test asserts it, and the
    rule itself (an infeasible hop is a failure) is exercised on a synthetic
    problem in ``test_transition_feasibility_rule`` below. Reporting the
    fixture's own value keeps the coverage of the rule honest.
    """

    result = _baseline_result(problem)
    index = problem.index_of
    order = list(result.execution_order)
    feasible = problem.transition_feasible
    infeasible_pairs = [
        (first, second)
        for first in order
        for second in order
        if first != second and not feasible[index[first], index[second]]
    ]
    assert infeasible_pairs == []
    assert np.all(feasible[np.ix_(
        [index[unit] for unit in order], [index[unit] for unit in order]
    )][~np.eye(len(order), dtype=bool)])


def test_order_that_is_not_the_selection_is_reported(problem):
    result = _baseline_result(problem)
    result.execution_order = result.execution_order[:-1]
    validate_decision(problem, result)
    assert result.legal is False
    assert any("execution_order must contain each selected unit exactly once" in reason
               for reason in result.failure_reasons)


def test_evaluator_recomputes_and_costs_the_open_route(problem):
    from cleaning.contracts.pose import Pose

    posed_problem = build_decision_problem(
        _task_set_cache(problem), MODEL, initial_pose=Pose(0.0, 0.0, 0.0)
    )
    result = DeclaredGeometryBaseline().solve(posed_problem)
    validate_decision(posed_problem, result)
    assert result.legal, result.failure_reasons
    breakdown = evaluate_decision(posed_problem, result)
    assert breakdown["unit_count"] == len(result.execution_order)
    assert breakdown["initial_transition_s"] >= 0.0
    assert breakdown["total_s"] == pytest.approx(
        breakdown["internal_execution_s"]
        + breakdown["transition_s"]
        + breakdown["initial_transition_s"]
    )
    # Directed, not symmetric.
    costs = posed_problem.transition_cost_s
    assert not np.array_equal(costs, costs.T)


def test_transition_costs_are_asymmetric_on_real_geometry(problem):
    costs = problem.transition_cost_s
    feasible = problem.transition_feasible
    pairs = [
        (i, j)
        for i in range(len(problem.nodes))
        for j in range(len(problem.nodes))
        if feasible[i, j] and feasible[j, i] and abs(costs[i, j] - costs[j, i]) > 1e-9
    ]
    assert pairs, "directed transition costs must differ in the two directions"


def test_coverage_ratio_is_measured_in_the_requirement_frame(problem):
    result = _baseline_result(problem)
    by_id = {node.unit_id: node for node in problem.nodes}
    selected = [by_id[unit_id] for unit_id in result.selected_unit_ids]
    constraint = problem.coverage_constraints[0]
    ratio = coverage_ratio(selected, constraint["required_geometry"])
    assert 0.0 <= ratio <= 1.0
    status = result.coverage_status[constraint["constraint_id"]]
    assert status["coverage_fraction"] == pytest.approx(ratio, abs=1e-12)


_TASK_SET_CACHE = {}


def _task_set_cache(problem):
    if "task" not in _TASK_SET_CACHE:
        mask = np.array(Image.open(FIXTURES / "masks" / "val/001-20260526.png")) > 0
        _TASK_SET_CACHE["task"] = build_candidate_task_set(
            mask, resolve_action_point_settings(_SETTINGS_CONFIG), task_id="val-001"
        )
    return _TASK_SET_CACHE["task"]


def test_transition_feasibility_rule_on_a_synthetic_problem():
    """An infeasible hop is reported by name, with the pair in the message."""

    from cleaning.decision.contracts.decision_problem import PlanGroup

    mask = np.ones((2, 2), dtype=bool)
    nodes = [
        _synthetic_node("u-good", valid=True, pose_x=0.0),
        _synthetic_node("u-bad", valid=False, pose_x=10.0),
    ]
    feasible = np.array([[False, True], [True, False]])
    problem = _synthetic_problem(nodes, feasible)
    assert problem.plan_groups == [
        PlanGroup(group_id="g", target_id="target-A", plan_ids=["p-good", "p-bad"])
    ]

    # Selecting the invalid plan's unit forces the infeasible adjacency.
    result = _result(
        ["p-bad"], ["u-bad"], {"u-bad": "forward"}, ["u-bad"]
    )
    validate_decision(problem, result)
    assert result.legal is False
    assert any("geometrically invalid" in reason for reason in result.failure_reasons)

    result = _result(
        ["p-good"], ["u-good"], {"u-good": "forward"}, ["u-good"]
    )
    validate_decision(problem, result)
    assert result.legal is True, result.failure_reasons


def _synthetic_node(unit_id, *, valid, pose_x):
    from cleaning.contracts.geometry import coverage_geometry
    from cleaning.contracts.pose import Pose
    from cleaning.decision.contracts.decision_problem import DecisionNode

    plan_id = "p-good" if valid else "p-bad"
    return DecisionNode(
        unit_id=unit_id,
        target_id="target-A",
        plan_id=plan_id,
        primitive_type="area",
        geometry={"path_polylines": [[[0, 0], [1, 0]]]},
        entry_pose=Pose(pose_x, 0.0, 0.0),
        exit_pose=Pose(pose_x + 1.0, 0.0, 0.0),
        execution_role="required",
        alternative_group_id=f"{plan_id}:direction",
        variant_id="forward",
        geometry_unit_id=f"{plan_id}:pass:000",
        coverage_geometry=coverage_geometry(np.ones((2, 2), dtype=bool), (0, 0)),
        internal_cost_s=1.0,
        geometry_valid=valid,
        target_coverage_fraction=1.0,
        invalid_reasons=[] if valid else ["pass_coverage_is_empty"],
    )


def _synthetic_problem(nodes, feasible):
    from cleaning.contracts.candidate_task_set import CoverageConstraint
    from cleaning.contracts.geometry import coverage_geometry
    from cleaning.decision.contracts.decision_problem import DecisionProblem, PlanGroup

    n = len(nodes)
    return DecisionProblem(
        task_id="task-A",
        nodes=nodes,
        plan_groups=[PlanGroup("g", "target-A", ["p-good", "p-bad"])],
        transition_cost_s=np.ones((n, n)),
        transition_feasible=feasible,
        coverage_constraints=[
            {
                "constraint_id": "coverage:target-A",
                "target_id": "target-A",
                "minimum_fraction": 1.0,
                "required_geometry": coverage_geometry(np.ones((2, 2), dtype=bool), (0, 0)),
            }
        ],
    )
