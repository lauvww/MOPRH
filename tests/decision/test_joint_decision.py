"""Decision-layer cost, coverage and constraint facts on hand-built problems.

These instances are deliberately minimal: they isolate the arithmetic of the
cost model, the coverage union and the three MotionPlan constraint levels.  The
joint policy's own behaviour is tested in ``test_joint_motion_policy.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cleaning.contracts.candidate_task_set import CandidateTaskSet, CoverageConstraint
from cleaning.contracts.cleaning_task import CleaningTaskRegion
from cleaning.contracts.enums import ExecutionRole
from cleaning.contracts.geometry import coverage_geometry
from cleaning.contracts.motion_plan import MotionPlan
from cleaning.contracts.motion_unit import MotionUnit
from cleaning.contracts.pose import Pose
from cleaning.decision.candidate_evaluator import coverage_ratio, coverage_union
from cleaning.decision.constraint_manager import (
    constraint_failures,
    coverage_shortfall,
)
from cleaning.decision.contracts.decision_problem import (
    DecisionNode,
    DecisionProblem,
    PlanGroup,
)
from cleaning.decision.contracts.decision_result import DecisionResult
from cleaning.decision.cost_model import ExecutionCostModel
from cleaning.decision.evaluator import evaluate_decision
from cleaning.decision.problem_builder import build_decision_problem
from cleaning.decision.validator import validate_decision

MODEL = ExecutionCostModel(50.0, 120.0, 0.4, 0.25, 0.2, 30.0)
REPO_ROOT = Path(__file__).resolve().parents[2]


def _unit(plan_id, geometry_id, variant, entry, exit_, mask, *, sweep=3.0, turns=0):
    return MotionUnit(
        unit_id=f"{plan_id}:{geometry_id}:{variant}",
        target_id="target-A",
        plan_id=plan_id,
        primitive_type="area",
        geometry={"path_polylines": [[[0, 0], [sweep, 0]]], "coverage_origin_xy": [0, 0]},
        entry_pose=Pose(*entry),
        exit_pose=Pose(*exit_),
        motion_direction="reverse" if variant == "reverse" else "forward",
        coverage_geometry=coverage_geometry(mask, (0, 0)),
        raw_descriptors={
            "sweep_length_px": float(sweep),
            "turn_count": int(turns),
            "target_coverage_fraction": 1.0,
            "pass_id": geometry_id,
            "fragment_index": 0,
        },
        variant_id=variant,
        geometry_unit_id=f"{plan_id}:{geometry_id}",
    )


def _plan(plan_id, units, *, required=False, group="target-A:plan", mask=None):
    return MotionPlan(
        plan_id=plan_id,
        target_id="target-A",
        primitive_type="area",
        motion_units=units,
        execution_role=(
            ExecutionRole.REQUIRED.value if required else ExecutionRole.ALTERNATIVE.value
        ),
        alternative_group_id=None if required else group,
        coverage_geometry=coverage_geometry(mask, (0, 0)) if mask is not None else None,
    )


def _task_set(plans, mask):
    return CandidateTaskSet(
        schema_version="candidate-task-set/2.1",
        task_id="joint-toy",
        coordinate_frame="image_pixels",
        tool_profile={"deployment_mm_per_px": 0.2, "effective_coverage_diameter_px": 150.0},
        targets=[
            CleaningTaskRegion(
                target_id="target-A",
                region_geometry=coverage_geometry(mask, (0, 0)),
                motion_plans=plans,
            )
        ],
        coverage_constraints=[
            CoverageConstraint(
                constraint_id="coverage:target-A",
                target_id="target-A",
                minimum_fraction=1.0,
                required_geometry=coverage_geometry(mask, (0, 0)),
            )
        ],
    )


def _two_plan_problem(*, sweep_a=1.0, sweep_b=1.0, initial_pose=None):
    mask = np.ones((4, 4), dtype=bool)
    plans = []
    for plan_id, x, sweep in (
        ("target-A:plan:a", 0.0, sweep_a),
        ("target-A:plan:b", 100.0, sweep_b),
    ):
        plans.append(
            _plan(
                plan_id,
                [
                    _unit(plan_id, "pass0", "forward", (x, 0), (x + 1, 0), mask, sweep=sweep),
                    _unit(plan_id, "pass0", "reverse", (x + 1, 0), (x, 0), mask, sweep=sweep),
                ],
                mask=mask,
            )
        )
    return build_decision_problem(
        _task_set(plans, mask), MODEL, initial_pose=initial_pose
    )


def _result(plan_ids, unit_ids, variants, order):
    return DecisionResult(
        task_id="joint-toy",
        selected_plan_ids=list(plan_ids),
        selected_unit_ids=list(unit_ids),
        selected_variant_ids=dict(variants),
        execution_order=list(order),
    )


def test_problem_keeps_the_declared_plan_structure():
    problem = _two_plan_problem()
    declared = {
        node.plan_id for node in problem.nodes
    }
    assert declared == {"target-A:plan:a", "target-A:plan:b"}
    grouped = {plan_id for group in problem.plan_groups for plan_id in group.plan_ids}
    assert grouped == declared


def test_missing_mandatory_unit_is_reported():
    problem = _two_plan_problem()
    result = _result(["target-A:plan:a"], [], {}, [])
    errors = constraint_failures(problem, result)
    assert any("mandatory" in reason for reason in errors)


def test_two_plans_from_one_group_are_reported():
    problem = _two_plan_problem()
    nodes = [node for node in problem.nodes if node.variant_id == "forward"]
    result = _result(
        ["target-A:plan:a", "target-A:plan:b"],
        [node.unit_id for node in nodes],
        {node.unit_id: node.variant_id for node in nodes},
        [node.unit_id for node in nodes],
    )
    errors = constraint_failures(problem, result)
    assert any("must select exactly 1 plan" in reason for reason in errors)


def test_two_variants_of_one_geometry_are_reported():
    problem = _two_plan_problem()
    nodes = [node for node in problem.nodes if node.plan_id == "target-A:plan:a"]
    result = _result(
        ["target-A:plan:a"],
        [node.unit_id for node in nodes],
        {node.unit_id: node.variant_id for node in nodes},
        [node.unit_id for node in nodes],
    )
    errors = constraint_failures(problem, result)
    assert any("exactly one variant" in reason for reason in errors)


def test_infeasible_transition_is_reported():
    problem = _two_plan_problem()
    forward = [node for node in problem.nodes if node.variant_id == "forward"][0]
    reverse = [
        node
        for node in problem.nodes
        if node.plan_id != forward.plan_id and node.variant_id == "reverse"
    ][0]
    problem.transition_feasible[problem.index_of[forward.unit_id], problem.index_of[reverse.unit_id]] = False
    result = _result(
        [forward.plan_id, reverse.plan_id],
        [forward.unit_id, reverse.unit_id],
        {forward.unit_id: forward.variant_id, reverse.unit_id: reverse.variant_id},
        [forward.unit_id, reverse.unit_id],
    )
    errors = constraint_failures(problem, result)
    assert any("infeasible" in reason for reason in errors)


def test_order_that_is_not_the_selection_is_reported():
    problem = _two_plan_problem()
    node = next(node for node in problem.nodes if node.variant_id == "forward")
    result = _result([node.plan_id], [node.unit_id], {node.unit_id: node.variant_id}, [])
    errors = constraint_failures(problem, result)
    assert any("execution_order" in reason for reason in errors)


def test_evaluator_recomputes_and_costs_the_open_route():
    problem = _two_plan_problem()
    node = next(node for node in problem.nodes if node.variant_id == "forward")
    result = _result([node.plan_id], [node.unit_id], {node.unit_id: node.variant_id}, [node.unit_id])
    breakdown = evaluate_decision(problem, result)
    assert breakdown["internal_execution_s"] == pytest.approx(node.internal_cost_s)
    assert breakdown["initial_transition_s"] == pytest.approx(MODEL.contact_switch_time_s)
    assert breakdown["total_s"] == pytest.approx(
        breakdown["internal_execution_s"]
        + breakdown["transition_s"]
        + breakdown["initial_transition_s"]
    )


def test_transition_costs_are_asymmetric_on_real_geometry():
    problem = _two_plan_problem()
    costs = problem.transition_cost_s
    feasible = problem.transition_feasible
    pairs = [
        (i, j)
        for i in range(len(problem.nodes))
        for j in range(len(problem.nodes))
        if feasible[i, j] and feasible[j, i] and abs(costs[i, j] - costs[j, i]) > 1e-9
    ]
    assert pairs, "a symmetric transition matrix would hide the directed cost"


def test_coverage_uses_the_geometric_union_not_a_sum_of_fractions():
    mask = np.zeros((5, 5), dtype=bool)
    mask[0:3, 0:3] = True
    left = np.zeros((5, 5), dtype=bool)
    left[0:3, 0:2] = True
    right = np.zeros((5, 5), dtype=bool)
    right[1:3, 0:3] = True
    problem = _coverage_problem(mask, [("u-left", left), ("u-right", right)], minimum=1.0)
    union = coverage_union(problem.nodes, problem.coverage_constraints[0]["required_geometry"])
    assert int(union.sum()) < int(left.sum()) + int(right.sum())
    assert int(union.sum()) == int(np.logical_or(left, right).sum())
    status = validate_decision(problem, _result_for(problem)).coverage_status["coverage:A"]
    assert status["covered_pixels"] == int(np.logical_or(left, right).sum())
    assert status["coverage_shortfall_px"] == int(
        np.logical_and(mask, np.logical_not(np.logical_or(left, right))).sum()
    )


def test_coverage_shortfall_is_not_rounded_up_to_one():
    mask = np.ones((4, 4), dtype=bool)
    half = np.zeros((4, 4), dtype=bool)
    half[:, :2] = True
    problem = _coverage_problem(mask, [("u-left", half)], minimum=0.75)
    result = _result_for(problem)
    validate_decision(problem, result)
    status = result.coverage_status["coverage:A"]
    assert status["coverage_fraction"] == pytest.approx(0.5, abs=1e-12)
    assert status["coverage_shortfall_px"] == 8
    assert result.legal is False
    assert any("unmet" in reason for reason in result.failure_reasons)
    lower = _coverage_problem(mask, [("u-left", half)], minimum=0.5)
    relaxed = _result_for(lower)
    validate_decision(lower, relaxed)
    assert relaxed.legal is True, relaxed.failure_reasons


def _coverage_problem(required, footprints, *, minimum):
    nodes = []
    for unit_id, footprint in footprints:
        nodes.append(
            DecisionNode(
                unit_id=unit_id, target_id="A", plan_id="P", primitive_type="area",
                geometry={}, entry_pose=Pose(0, 0, 0), exit_pose=Pose(1, 0, 0),
                execution_role="required", alternative_group_id=None,
                variant_id="forward", geometry_unit_id=unit_id,
                coverage_geometry=coverage_geometry(footprint, (0, 0)),
                internal_cost_s=0.01, geometry_valid=True, target_coverage_fraction=1.0,
            )
        )
    count = len(nodes)
    return DecisionProblem(
        task_id="coverage-toy",
        nodes=nodes,
        plan_groups=[PlanGroup("g", "A", ["P"])],
        transition_cost_s=np.zeros((count, count)),
        transition_feasible=np.ones((count, count), dtype=bool)
        & np.logical_not(np.eye(count, dtype=bool)),
        initial_cost_s=np.full(count, 0.25),
        coverage_constraints=[
            {
                "constraint_id": "coverage:A",
                "target_id": "A",
                "minimum_fraction": minimum,
                "required_geometry": coverage_geometry(required, (0, 0)),
            }
        ],
    )


def _result_for(problem):
    unit_ids = [node.unit_id for node in problem.nodes]
    return DecisionResult(
        task_id=problem.task_id,
        selected_plan_ids=["P"],
        selected_unit_ids=unit_ids,
        selected_variant_ids={unit_id: "forward" for unit_id in unit_ids},
        execution_order=unit_ids,
    )


def test_continuous_fragment_seam_pays_nothing_and_a_real_gap_pays_once():
    from cleaning.decision.transition_model import build_transition_costs, transition_events

    seam = transition_events(Pose(10, 0, 0), Pose(10, 0), MODEL, continuous=True)
    assert seam["turn_count"] == 0
    assert seam["contact_switch_count"] == 0
    assert seam["transfer_length_px"] == 0.0

    gap = transition_events(Pose(10, 0, 0), Pose(200, 0), MODEL)
    assert gap["contact_switch_count"] == 1
    assert gap["transfer_length_px"] == pytest.approx(190.0)

    costs, _ = build_transition_costs(
        [Pose(0, 0), Pose(10, 0)],
        [Pose(10, 0), Pose(210, 0)],
        MODEL,
        feasible=np.array([[False, True], [True, False]]),
        continuous=np.array([[False, True], [False, False]]),
    )
    assert costs[0, 1] == 0.0
    assert costs[1, 0] == pytest.approx(210 * 0.2 / 120 + 0.25)


def test_split_invariance_still_holds():
    from cleaning.decision.transition_model import build_transition_costs

    unsplit_internal = MODEL.time_s(
        sweep_length_px=100.0, transfer_length_px=0.0, turn_count=0, contact_switch_count=0
    )
    costs, _ = build_transition_costs(
        [Pose(0, 0), Pose(50, 0)],
        [Pose(50, 0), Pose(100, 0)],
        MODEL,
        feasible=np.array([[False, True], [True, False]]),
        continuous=np.array([[False, True], [False, False]]),
    )
    fragment_internal = 2 * MODEL.time_s(
        sweep_length_px=50.0, transfer_length_px=0.0, turn_count=0, contact_switch_count=0
    )
    assert fragment_internal == pytest.approx(unsplit_internal)
    assert costs[0, 1] == 0.0, "the seam must be free, not a second engagement"


def test_open_path_without_a_start_pose_pays_exactly_one_engagement():
    problem = _two_plan_problem()
    assert problem.initial_pose is None
    assert np.allclose(problem.initial_cost_s, MODEL.contact_switch_time_s)
    node = next(node for node in problem.nodes if node.variant_id == "forward")
    result = _result([node.plan_id], [node.unit_id], {node.unit_id: node.variant_id}, [node.unit_id])
    breakdown = evaluate_decision(problem, result)
    assert breakdown["initial_transition_s"] == pytest.approx(
        MODEL.contact_switch_time_s, abs=1e-12
    )


def test_open_path_with_a_start_pose_adds_the_approach():
    posed = _two_plan_problem(initial_pose=Pose(1000.0, 1000.0, 0.0))
    assert min(posed.initial_cost_s) > MODEL.contact_switch_time_s
    node = next(node for node in posed.nodes if node.variant_id == "forward")
    result = _result(
        [node.plan_id], [node.unit_id], {node.unit_id: node.variant_id}, [node.unit_id]
    )
    breakdown = evaluate_decision(posed, result)
    assert breakdown["initial_transition_s"] == pytest.approx(
        posed.initial_cost_s[posed.index_of[node.unit_id]], abs=1e-12
    )
    assert breakdown["initial_transition_s"] >= MODEL.contact_switch_time_s


def test_coverage_shortfall_reports_raw_pixels():
    mask = np.ones((4, 4), dtype=bool)
    half = np.zeros((4, 4), dtype=bool)
    half[:, :2] = True
    problem = _coverage_problem(mask, [("u-left", half)], minimum=0.75)
    result = _result_for(problem)
    shortfall = coverage_shortfall(problem, result)
    assert shortfall["coverage:A"] == 8
    assert coverage_ratio(problem.nodes, problem.coverage_constraints[0]["required_geometry"]) == pytest.approx(0.5)


def test_order_refinement_never_reselects_and_stays_feasible():
    from cleaning.decision.route_refinement import improve_order

    problem = _two_plan_problem()
    forward = [n for n in problem.nodes if n.variant_id == "forward"]
    order = [forward[0].unit_id, forward[1].unit_id]
    from cleaning.decision.constraint_manager import JointState

    state = JointState(
        order=tuple(problem.index_of[unit_id] for unit_id in order),
        chosen=tuple(range(len(problem.plan_groups))),
        visited_slots=frozenset(),
        current=problem.index_of[order[-1]],
        cost=0.0,
    )
    refined, moves = improve_order(problem, state)
    assert set(refined.order) == set(state.order)
    for first, second in zip(refined.order, refined.order[1:]):
        assert problem.transition_feasible[first, second]


def test_pretrained_weights_are_frozen_by_construction():
    from cleaning.decision.models.rrnco.loader import load_policy

    checkpoint = REPO_ROOT / "checkpoints" / "ATSP" / "epoch_199.ckpt"
    if not checkpoint.is_file():
        pytest.skip("pinned RRNCO checkpoint is not present in this working copy")
    policy, report = load_policy()
    assert report.pretrained_parameters == 3379495
    assert {name for name, p in policy.named_parameters() if p.requires_grad} == {
        name for name, _ in policy.named_parameters() if name.startswith("adapter.")
    }


def test_decoding_is_reproducible():
    from cleaning.decision.models.rrnco.model import RrncoDecisionModel
    from tests.helpers_micro import micro_target_mask, micro_task_set

    task_set, problem = micro_task_set({"A": micro_target_mask("disc")})
    first = RrncoDecisionModel(seed=0).solve(problem)
    second = RrncoDecisionModel(seed=0).solve(problem)
    assert first.execution_order == second.execution_order
    assert [program.program_id for program in first.motion_programs] == [
        program.program_id for program in second.motion_programs
    ]
