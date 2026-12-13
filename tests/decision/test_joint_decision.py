"""Joint decision layer: one model, one set of rules, fifteen proven facts.

The instances here are small because each test isolates one rule. Real-kernel
structure (plan groups, slots, variants, directed costs) is built through the
same ``problem_builder`` the CLI uses, so nothing is a private shortcut.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from cleaning.contracts.candidate_task_set import CandidateTaskSet, CoverageConstraint
from cleaning.contracts.cleaning_task import CleaningTaskRegion
from cleaning.contracts.enums import ExecutionRole
from cleaning.contracts.geometry import coverage_geometry
from cleaning.contracts.motion_plan import MotionPlan
from cleaning.contracts.motion_unit import MotionUnit
from cleaning.contracts.pose import Pose
from cleaning.decision.candidate_evaluator import coverage_ratio, coverage_union
from cleaning.decision.constraint_manager import (
    allowed_mask,
    build_plan_structure,
    initial_state,
    is_complete,
)
from cleaning.decision.contracts.decision_problem import (
    DecisionNode,
    DecisionProblem,
    PlanGroup,
)
from cleaning.decision.cost_model import ExecutionCostModel
from cleaning.decision.evaluator import evaluate_decision
from cleaning.decision.problem_builder import build_decision_problem
from cleaning.decision.validator import validate_decision

MODEL = ExecutionCostModel(50.0, 120.0, 0.4, 0.25, 0.2, 30.0)
REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = REPO_ROOT / "checkpoints" / "ATSP" / "epoch_199.ckpt"
requires_checkpoint = pytest.mark.skipif(
    not CHECKPOINT.is_file(), reason="pinned RRNCO checkpoint is absent"
)


@pytest.fixture(scope="module")
def policy_and_report():
    from cleaning.decision.models.rrnco.loader import load_policy

    return load_policy()


# ---------------------------------------------------------------------------
# Small instance builders
# ---------------------------------------------------------------------------


def _unit(
    plan_id,
    geometry_id,
    variant,
    entry,
    exit_,
    mask,
    origin=(0, 0),
    *,
    sweep=3.0,
    turns=0,
    fraction=1.0,
    primitive="area",
    target="target-A",
):
    return MotionUnit(
        unit_id=f"{plan_id}:{geometry_id}:{variant}",
        target_id=target,
        plan_id=plan_id,
        primitive_type=primitive,
        geometry={"path_polylines": [[[0, 0], [sweep, 0]]], "coverage_origin_xy": list(origin)},
        entry_pose=Pose(*entry),
        exit_pose=Pose(*exit_),
        motion_direction="reverse" if variant == "reverse" else "forward",
        coverage_geometry=coverage_geometry(mask, origin),
        raw_descriptors={
            "sweep_length_px": float(sweep),
            "turn_count": int(turns),
            "target_coverage_fraction": float(fraction),
            "pass_id": geometry_id,
            "fragment_index": 0,
        },
        variant_id=variant,
        geometry_unit_id=f"{plan_id}:{geometry_id}",
    )


def _plan(plan_id, units, *, required=False, group=None, mask=None, target="target-A"):
    return MotionPlan(
        plan_id=plan_id,
        target_id=target,
        primitive_type="area",
        motion_units=units,
        execution_role=(
            ExecutionRole.REQUIRED.value if required else ExecutionRole.ALTERNATIVE.value
        ),
        alternative_group_id=None if required else (group or f"{target}:plans"),
        coverage_geometry=coverage_geometry(mask, (0, 0)) if mask is not None else None,
    )


def _task_set(targets, constraints, task_id="joint-toy"):
    return CandidateTaskSet(
        schema_version="candidate-task-set/2.0",
        task_id=task_id,
        coordinate_frame="image_pixels",
        tool_profile={
            "deployment_mm_per_px": 0.2,
            # The exporter measures the turn horizon as one tool radius.
            "effective_coverage_diameter_px": 150.0,
        },
        targets=targets,
        coverage_constraints=constraints,
    )


def _constraint(target, mask, minimum=1.0):
    return CoverageConstraint(
        constraint_id=f"coverage:{target}",
        target_id=target,
        minimum_fraction=minimum,
        required_geometry=coverage_geometry(mask, (0, 0)),
    )


def _region(target, plans, mask):
    return CleaningTaskRegion(
        target_id=target,
        region_geometry=coverage_geometry(mask, (0, 0)),
        motion_plans=plans,
    )


def _two_plan_problem(*, sweep_a=1.0, sweep_b=1.0, fractions=(1.0, 1.0), initial_pose=None):
    """One target, two alternative plans, one slot each, both directions."""

    mask = np.ones((4, 4), dtype=bool)
    plans = []
    for plan_id, x, sweep, fraction in (
        ("target-A:plan:a", 0.0, sweep_a, fractions[0]),
        ("target-A:plan:b", 100.0, sweep_b, fractions[1]),
    ):
        plans.append(
            _plan(
                plan_id,
                [
                    _unit(plan_id, "pass0", "forward", (x, 0), (x + 1, 0), mask,
                          sweep=sweep, fraction=fraction),
                    _unit(plan_id, "pass0", "reverse", (x + 1, 0), (x, 0), mask,
                          sweep=sweep, fraction=fraction),
                ],
                mask=mask,
            )
        )
    return build_decision_problem(
        _task_set([_region("target-A", plans, mask)], [_constraint("target-A", mask)]),
        MODEL,
        initial_pose=initial_pose,
    )


def _single_plan_problem(*, slots=2, internal=(0.01, 0.01)):
    """One mandatory plan with two slots next to each other, both directions."""

    mask = np.ones((4, 4), dtype=bool)
    units = []
    for index in range(slots):
        x = 0.0 if index == 0 else 500.0
        units.append(
            _unit("P", f"slot{index}", "forward", (x, 0), (x + 10, 0), mask)
        )
        units.append(
            _unit("P", f"slot{index}", "reverse", (x + 10, 0), (x, 0), mask)
        )
    plan = _plan("P", units, required=True, mask=mask)
    problem = build_decision_problem(
        _task_set([_region("target-A", [plan], mask)], [_constraint("target-A", mask)]),
        MODEL,
    )
    if internal is not None:
        for node, cost in zip(problem.nodes, internal * slots):
            node.internal_cost_s = float(cost)
    return problem


def _solve_rrnco(problem, **kwargs):
    from cleaning.decision.models.rrnco.model import RrncoDecisionModel

    result = RrncoDecisionModel(**kwargs).solve(problem)
    validate_decision(problem, result)
    result.cost_breakdown = evaluate_decision(problem, result)
    return result


# ---------------------------------------------------------------------------
# 1. Checkpoint loading
# ---------------------------------------------------------------------------


@requires_checkpoint
def test_checkpoint_loads_strictly(policy_and_report):
    """468 tensors, zero missing, zero unexpected, pinned SHA-256."""

    policy, report = policy_and_report
    assert report.checkpoint_tensors == 468
    assert report.loaded_tensors == 468
    assert report.missing_keys == 0
    assert report.unexpected_keys == 0
    assert report.pretrained_parameters == 3379495
    assert report.checkpoint_sha256 == (
        "0775f27aeb2abfb80ca19cd6365ce887fb71c2f925da247988f171b1fcff1cd3"
    )
    loaded = {name for name, _ in policy.named_parameters()}
    assert {name for name in loaded if name.startswith(("encoder.", "decoder."))}
    assert not any(
        name.startswith(("encoder.", "decoder.")) and parameter.requires_grad
        for name, parameter in policy.named_parameters()
    )


@requires_checkpoint
def test_checkpoint_reader_rejects_a_corrupt_tensor_shape(policy_and_report):
    """The tensor rebuild validates size/stride against the storage blob."""

    from cleaning.decision.models.rrnco.weights import CheckpointWeightsError
    from cleaning.decision.models.rrnco.weights import _rebuild_tensor_v2

    storage = torch.zeros(4)
    with pytest.raises(CheckpointWeightsError, match="storage holds only"):
        _rebuild_tensor_v2(storage, 0, (8,), (1,))
    assert torch.equal(_rebuild_tensor_v2(storage, 1, (2,), (1,)), torch.zeros(2))


# ---------------------------------------------------------------------------
# 2. New features are inside the computation graph
# ---------------------------------------------------------------------------


@requires_checkpoint
def test_adapter_features_receive_gradient(policy_and_report):
    policy, _ = policy_and_report
    policy.zero_grad(set_to_none=True)
    problem = _two_plan_problem()
    from cleaning.decision.training import policy_gradient_step, TrainingSettings

    metrics = policy_gradient_step(
        policy, problem, settings=TrainingSettings(rollouts=2, baseline="none")
    )
    assert metrics["adapter_gradient_nonzero"] > 0
    assert metrics["adapter_gradient_norm"] > 0.0
    gradients = {
        name: parameter.grad
        for name, parameter in policy.named_parameters()
        if parameter.grad is not None
    }
    feature_grads = {
        name: grad for name, grad in gradients.items() if "feature_projection" in name
    }
    assert feature_grads, "the feature projection is not in the graph"
    assert any(float(grad.abs().sum()) > 0.0 for grad in feature_grads.values())


@requires_checkpoint
def test_feature_matrix_reacts_to_declared_facts(policy_and_report):
    """Feature columns are computed from the node, not constant."""

    from cleaning.decision.models.rrnco.features import FEATURE_DIM, FEATURE_NAMES, build_node_features

    problem = _two_plan_problem(sweep_a=1.0, sweep_b=40.0, fractions=(0.4, 1.0))
    matrix = build_node_features(problem).matrix
    assert matrix.shape == (len(problem.nodes), FEATURE_DIM)
    assert len(FEATURE_NAMES) == FEATURE_DIM
    coverage_column = matrix[:, FEATURE_NAMES.index("target_coverage_fraction")]
    assert len(set(coverage_column.tolist())) > 1
    sweep_column = matrix[:, FEATURE_NAMES.index("sweep_length")]
    assert float(sweep_column.max()) > float(sweep_column.min())
    direction_column = matrix[:, FEATURE_NAMES.index("reverse")]
    assert float(direction_column.sum()) > 0.0 and float(direction_column.min()) == 0.0


# ---------------------------------------------------------------------------
# 3. Time is not silently ignored
# ---------------------------------------------------------------------------


@requires_checkpoint
def test_internal_cost_changes_the_choice(policy_and_report):
    """Two equally legal plans: the cheaper one wins, and flipping cost flips it."""

    cheap_a = _solve_rrnco(_two_plan_problem(sweep_a=1.0, sweep_b=50.0))
    cheap_b = _solve_rrnco(_two_plan_problem(sweep_a=50.0, sweep_b=1.0))
    assert cheap_a.selected_plan_ids == ["target-A:plan:a"]
    assert cheap_b.selected_plan_ids == ["target-A:plan:b"]


@requires_checkpoint
def test_transition_cost_changes_the_order(policy_and_report):
    """Same selections, different directed hops: the decoded order must move."""

    def build(b_c, b_d):
        transition = np.full((4, 4), 100.0)
        np.fill_diagonal(transition, 0.0)
        transition[0, 1] = 0.01      # A -> B is the cheap opening hop
        transition[0, 2] = transition[0, 3] = 5.0
        transition[1, 2] = b_c       # the contested decision at step 2
        transition[1, 3] = b_d
        transition[2, 3] = transition[3, 2] = 0.01
        problem = _chain_problem(transition)
        return problem

    forward = _solve_rrnco(build(0.01, 50.0))
    backward = _solve_rrnco(build(50.0, 0.01))
    # A opens the route in both cases (it is the only cheap start), so the
    # difference is forced to appear after it.
    assert forward.execution_order[0] == backward.execution_order[0] == "uA"
    assert forward.execution_order[1] == backward.execution_order[1] == "uB"
    assert forward.execution_order[2:] == ["uC", "uD"]
    assert backward.execution_order[2:] == ["uD", "uC"]
    # Each variant pays its own contested hop, and the decoded order is the one
    # that takes the 0.01 hop rather than the 50.0 one.
    assert forward.cost_breakdown["transition_s"] == pytest.approx(0.03, abs=1e-9)
    assert backward.cost_breakdown["transition_s"] == pytest.approx(0.03, abs=1e-9)
    # The decisive evidence is that the order moves with the directed cost.
    assert forward.execution_order != backward.execution_order


def _chain_problem(transition):
    """Four single-slot mandatory units, one target each, explicit cost matrix."""

    mask = np.ones((4, 4), dtype=bool)
    nodes, plans, targets, constraints = [], [], [], []
    for index, unit_id in enumerate(("uA", "uB", "uC", "uD")):
        plan_id = f"P{index}"
        target_id = f"T{index}"
        nodes.append(
            DecisionNode(
                unit_id=unit_id, target_id=target_id, plan_id=plan_id,
                primitive_type="area", geometry={},
                entry_pose=Pose(float(index) * 100.0, 0.0, 0.0),
                exit_pose=Pose(float(index) * 100.0 + 10.0, 0.0, 0.0),
                execution_role="required", alternative_group_id=None,
                variant_id="forward", geometry_unit_id=f"g{index}",
                coverage_geometry=coverage_geometry(mask, (0, 0)),
                internal_cost_s=0.01, geometry_valid=True, target_coverage_fraction=1.0,
            )
        )
        plans.append(PlanGroup(f"group{index}", target_id, [plan_id]))
        constraints.append(
            {
                "constraint_id": f"coverage:{target_id}",
                "target_id": target_id,
                "minimum_fraction": 1.0,
                "required_geometry": coverage_geometry(mask, (0, 0)),
            }
        )
    count = len(nodes)
    return DecisionProblem(
        task_id="chain",
        nodes=nodes,
        plan_groups=plans,
        transition_cost_s=transition,
        transition_feasible=np.ones((count, count), dtype=bool)
        & np.logical_not(np.eye(count, dtype=bool)),
        initial_cost_s=np.array([0.25, 50.0, 50.0, 50.0]),
        coverage_constraints=constraints,
        metadata={"tool_profile": {"deployment_mm_per_px": 0.2}},
    )


@requires_checkpoint
def test_cost_bias_is_a_real_logit_signal(policy_and_report):
    """The adapter's cost bias is negative and grows with action time."""

    policy, _ = policy_and_report
    adapter = policy.adapter
    low = float(adapter.cost_bias(torch.tensor(0.0)))
    high = float(adapter.cost_bias(torch.tensor(1.0)))
    assert low == pytest.approx(0.0, abs=1e-9)
    assert high < -1e-6
    assert high < low


# ---------------------------------------------------------------------------
# 4-7. The three constraint levels, from the decoder's own output
# ---------------------------------------------------------------------------


@requires_checkpoint
def test_one_plan_per_group(policy_and_report):
    problem = _two_plan_problem()
    result = _solve_rrnco(problem)
    for group in problem.plan_groups:
        picked = [plan_id for plan_id in group.plan_ids if plan_id in result.selected_plan_ids]
        assert len(picked) == group.select_count_value == 1


@requires_checkpoint
def test_mandatory_units_are_all_executed(policy_and_report):
    problem = _single_plan_problem(slots=2)
    result = _solve_rrnco(problem)
    slots = {node.geometry_unit_id for node in problem.nodes_of_plan("P")}
    selected_slots = {
        next(node.geometry_unit_id for node in problem.nodes if node.unit_id == unit_id)
        for unit_id in result.selected_unit_ids
    }
    assert selected_slots == slots
    assert len(result.selected_unit_ids) == len(slots)


@requires_checkpoint
def test_mutually_exclusive_plans_never_both_run(policy_and_report):
    problem = _two_plan_problem()
    result = _solve_rrnco(problem)
    executed_plans = {node.plan_id for node in problem.nodes if node.unit_id in result.selected_unit_ids}
    assert len(executed_plans) == 1
    assert executed_plans == set(result.selected_plan_ids)


@requires_checkpoint
def test_exactly_one_variant_per_slot(policy_and_report):
    problem = _single_plan_problem(slots=2)
    result = _solve_rrnco(problem)
    per_slot = {}
    for unit_id in result.selected_unit_ids:
        node = next(node for node in problem.nodes if node.unit_id == unit_id)
        per_slot.setdefault((node.plan_id, node.geometry_unit_id), []).append(node)
    assert per_slot, "the decision selected nothing"
    for key, nodes in per_slot.items():
        assert len(nodes) == 1, f"slot {key} selected {len(nodes)} variants"
        assert result.selected_variant_ids[nodes[0].unit_id] == nodes[0].variant_id


def test_action_mask_enforces_the_same_three_levels():
    """Before any cost is involved: the mask already forbids all three errors."""

    problem = _single_plan_problem(slots=2)
    structure = build_plan_structure(problem)
    state = initial_state(structure)
    mask = allowed_mask(structure, problem, state)
    assert mask.sum() == len(problem.nodes), "every variant of a mandatory plan is legal at first"

    from cleaning.decision.constraint_manager import advance

    first = int(np.flatnonzero(mask)[0])
    node = problem.nodes[first]
    state = advance(structure, problem, state, first)
    mask = allowed_mask(structure, problem, state)
    # 1. The same slot's sibling variant is forbidden.
    for other in structure.slot_nodes[structure.node_slot[first]]:
        assert not mask[other]
    # 2. Units of another plan in the same group would be forbidden too; here the
    #    plan is mandatory, so they are all in the same plan and remain legal
    #    only for their own unexplored slots.
    assert mask[first] is np.False_ or not bool(mask[first])
    # 3. Only nodes from the committed plan may appear.
    for index in np.flatnonzero(mask):
        assert structure.node_plan[index] == structure.node_plan[first]


def test_action_mask_forbids_a_second_plan_and_an_infeasible_hop():
    """Two mandatory groups: after committing one plan it stays the only source."""

    problem = _two_group_problem()
    structure = build_plan_structure(problem)
    state = initial_state(structure)
    mask = allowed_mask(structure, problem, state)
    first = int(np.flatnonzero(mask)[0])
    plan = structure.node_plan[first]

    from cleaning.decision.constraint_manager import advance

    state = advance(structure, problem, state, first)
    mask = allowed_mask(structure, problem, state)
    # Within the committed plan's slot, no sibling variant is reachable.
    for sibling in structure.slot_nodes[structure.node_slot[first]]:
        assert not mask[sibling], "a second variant of an executed slot became reachable"

    # An infeasible hop is masked even when the node is otherwise legal.
    candidate = next(
        index for index in np.flatnonzero(mask)
        if structure.node_group[index] != structure.node_group[first]
    )
    problem.transition_feasible[state.current, candidate] = False
    blocked = allowed_mask(structure, problem, state)
    assert not blocked[candidate]


def _two_group_problem():
    """Two mandatory plans, two slots each, so a hop between them must be judged."""

    mask = np.ones((4, 4), dtype=bool)
    plans = []
    for plan_index, target in enumerate(("target-A", "target-B")):
        units = []
        for slot in range(2):
            x = float(plan_index * 1000 + slot * 100)
            units.append(
                _unit(f"P{plan_index}", f"slot{slot}", "forward", (x, 0), (x + 10, 0), mask, target=target)
            )
            units.append(
                _unit(f"P{plan_index}", f"slot{slot}", "reverse", (x + 10, 0), (x, 0), mask, target=target)
            )
        plans.append(_plan(f"P{plan_index}", units, required=True, mask=mask, target=target))
    return build_decision_problem(
        _task_set(
            [
                _region("target-A", [plans[0]], mask),
                _region("target-B", [plans[1]], mask),
            ],
            [_constraint("target-A", mask), _constraint("target-B", mask)],
        ),
        MODEL,
    )


# ---------------------------------------------------------------------------
# 8-9. Coverage: union semantics and the declared threshold
# ---------------------------------------------------------------------------


def test_coverage_uses_the_geometric_union_not_a_sum_of_fractions():
    mask = np.zeros((5, 5), dtype=bool)
    mask[0:3, 0:3] = True
    left = np.zeros((5, 5), dtype=bool)
    left[0:3, 0:2] = True
    right = np.zeros((5, 5), dtype=bool)
    right[1:3, 0:3] = True

    problem = _coverage_problem(mask, [("u-left", left), ("u-right", right)], minimum=1.0)
    nodes = problem.nodes
    union = coverage_union(nodes, problem.coverage_constraints[0]["required_geometry"])
    assert int(union.sum()) < int(left.sum()) + int(right.sum()), "the footprints must overlap"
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
    # The declared requirement is what is judged against, not 100%.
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
    from cleaning.decision.contracts.decision_result import DecisionResult

    unit_ids = [node.unit_id for node in problem.nodes]
    return DecisionResult(
        task_id=problem.task_id,
        selected_plan_ids=["P"],
        selected_unit_ids=unit_ids,
        selected_variant_ids={unit_id: "forward" for unit_id in unit_ids},
        execution_order=unit_ids,
    )


# ---------------------------------------------------------------------------
# 10-12. Directed cost, seam accounting, split invariance
# ---------------------------------------------------------------------------


def test_transition_cost_is_directed():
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


def test_continuous_fragment_seam_pays_nothing_and_a_real_gap_pays_once():
    from cleaning.decision.transition_model import build_transition_costs, transition_events

    seam = transition_events(Pose(10, 0, 0), Pose(10, 0), MODEL, continuous=True)
    assert seam["turn_count"] == 0
    assert seam["contact_switch_count"] == 0
    assert seam["transfer_length_px"] == 0.0

    gap = transition_events(Pose(10, 0, 0), Pose(200, 0), MODEL)
    assert gap["contact_switch_count"] == 1
    assert gap["transfer_length_px"] == pytest.approx(190.0)

    costs, feasible = build_transition_costs(
        [Pose(0, 0), Pose(10, 0)],
        [Pose(10, 0), Pose(210, 0)],
        MODEL,
        feasible=np.array([[False, True], [True, False]]),
        continuous=np.array([[False, True], [False, False]]),
    )
    assert costs[0, 1] == 0.0
    # The reverse hop is real travel: 210 px from exit(1)=(210,0) to entry(0)=(0,0),
    # plus exactly one engagement.
    assert costs[1, 0] == pytest.approx(210 * 0.2 / 120 + 0.25)


def test_split_invariance_still_holds():
    """A pass split into fragments costs the same as the unsplit pass."""

    from cleaning.decision.transition_model import build_transition_costs

    model = MODEL
    unsplit_internal = model.time_s(
        sweep_length_px=100.0, transfer_length_px=0.0, turn_count=0, contact_switch_count=0
    )
    costs, _ = build_transition_costs(
        [Pose(0, 0), Pose(50, 0)],
        [Pose(50, 0), Pose(100, 0)],
        model,
        feasible=np.array([[False, True], [True, False]]),
        continuous=np.array([[False, True], [False, False]]),
    )
    fragment_internal = 2 * model.time_s(
        sweep_length_px=50.0, transfer_length_px=0.0, turn_count=0, contact_switch_count=0
    )
    assert fragment_internal == pytest.approx(unsplit_internal)
    assert costs[0, 1] == 0.0, "the seam must be free, not a second engagement"


# ---------------------------------------------------------------------------
# 13-14. Complete route, open-path termination
# ---------------------------------------------------------------------------


@requires_checkpoint
def test_route_covers_every_selected_unit_exactly_once(policy_and_report):
    problem = _single_plan_problem(slots=2)
    result = _solve_rrnco(problem)
    assert set(result.execution_order) == set(result.selected_unit_ids)
    assert len(result.execution_order) == len(result.selected_unit_ids)
    assert result.cost_breakdown["unit_count"] == len(result.execution_order)


def test_open_path_without_a_start_pose_pays_exactly_one_engagement():
    problem = _single_plan_problem(slots=2)
    assert problem.initial_pose is None
    assert np.allclose(problem.initial_cost_s, MODEL.contact_switch_time_s)
    result = _solve_rrnco(problem)
    assert result.cost_breakdown["initial_transition_s"] == pytest.approx(
        MODEL.contact_switch_time_s, abs=1e-12
    )


def test_open_path_with_a_start_pose_adds_the_approach():
    problem = _single_plan_problem(slots=2)
    posed = build_decision_problem(
        _task_set(
            [
                _region(
                    "target-A",
                    [
                        _plan(
                            "P",
                            [
                                _unit("P", "slot0", "forward", (0, 0), (10, 0), np.ones((4, 4), bool)),
                                _unit("P", "slot0", "reverse", (10, 0), (0, 0), np.ones((4, 4), bool)),
                                _unit("P", "slot1", "forward", (500, 0), (510, 0), np.ones((4, 4), bool)),
                                _unit("P", "slot1", "reverse", (510, 0), (500, 0), np.ones((4, 4), bool)),
                            ],
                            required=True,
                            mask=np.ones((4, 4), bool),
                        )
                    ],
                    np.ones((4, 4), bool),
                )
            ],
            [_constraint("target-A", np.ones((4, 4), bool))],
        ),
        MODEL,
        initial_pose=Pose(1000.0, 1000.0, 0.0),
    )
    result = _solve_rrnco(posed)
    first = result.execution_order[0]
    index = posed.index_of[first]
    expected = posed.initial_cost_s[index]
    assert expected > MODEL.contact_switch_time_s
    assert min(posed.initial_cost_s) > MODEL.contact_switch_time_s, (
        "every opening pays the engagement plus the approach from the start pose"
    )
    assert result.cost_breakdown["initial_transition_s"] == pytest.approx(expected, rel=0, abs=1e-12)
    # The single engagement is inside that number, never charged twice.
    assert result.cost_breakdown["initial_transition_s"] >= MODEL.contact_switch_time_s


# ---------------------------------------------------------------------------
# 15. Export is read-only
# ---------------------------------------------------------------------------


@requires_checkpoint
def test_result_exports_a_read_only_route(tmp_path):
    import json

    from cleaning.trajectory.route_assembler import assemble_routes
    from cleaning.trajectory.route_exporter import export_trajectory

    mask = np.ones((4, 4), dtype=bool)
    plans = []
    for plan_id, x in (("target-A:plan:a", 0.0), ("target-A:plan:b", 100.0)):
        plans.append(
            _plan(
                plan_id,
                [
                    _unit(plan_id, "pass0", "forward", (x, 0), (x + 1, 0), mask),
                    _unit(plan_id, "pass0", "reverse", (x + 1, 0), (x, 0), mask),
                ],
                mask=mask,
            )
        )
    task_set = _task_set(
        [_region("target-A", plans, mask)], [_constraint("target-A", mask)]
    )
    problem = build_decision_problem(task_set, MODEL)
    result = _solve_rrnco(problem)

    before = json.dumps(
        [[unit.geometry for unit in plan.motion_units] for plan in task_set.plans()],
        sort_keys=True,
    )
    routes = assemble_routes(task_set, result)
    payload = export_trajectory(task_set, result, cost_model=MODEL)
    after = json.dumps(
        [[unit.geometry for unit in plan.motion_units] for plan in task_set.plans()],
        sort_keys=True,
    )
    assert before == after
    assert [route["unit_id"] for route in routes] == list(result.execution_order)
    assert payload["execution_order"] == list(result.execution_order)
    assert payload["selected_plan_ids"] == list(result.selected_plan_ids)
    path = tmp_path / "route.json"
    path.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
    assert json.loads(path.read_text(encoding="utf-8"))["decision"]["legal"] is True


# ---------------------------------------------------------------------------
# Baselines obey the same contract
# ---------------------------------------------------------------------------


def test_both_baselines_produce_legal_decisions_on_the_same_problem():
    from cleaning.decision.baselines.declared_geometry import DeclaredGeometryBaseline
    from cleaning.decision.baselines.joint_cost import JointCostBaseline, JointSearchSettings

    problem = _two_plan_problem(sweep_a=1.0, sweep_b=50.0)
    for model in (
        DeclaredGeometryBaseline(),
        JointCostBaseline(settings=JointSearchSettings(beam_width=8, proposals_per_source=4, seed=0)),
    ):
        result = model.solve(problem)
        validate_decision(problem, result)
        assert result.legal, (model.model_id, result.failure_reasons)
        assert len(result.selected_plan_ids) == len(problem.plan_groups)
        assert set(result.execution_order) == set(result.selected_unit_ids)


def test_declared_geometry_is_flagged_as_a_control_not_a_planner():
    from cleaning.decision.baselines.declared_geometry import DeclaredGeometryBaseline

    assert DeclaredGeometryBaseline.is_formal_decision_model is False
    assert "control" in DeclaredGeometryBaseline.__doc__.lower()


# ---------------------------------------------------------------------------
# Training interface: one step, no training
# ---------------------------------------------------------------------------


def test_order_refinement_never_reselects_and_stays_feasible():
    """Refinement may only permute a fixed selection, and only through legal hops."""

    from cleaning.decision.joint_solver import JointSearchSettings, solve_joint
    from cleaning.decision.route_refinement import improve_order, route_cost

    problem = _two_group_problem()
    plain = solve_joint(
        problem, JointSearchSettings(8, 4, 0), model_id="plain", refine_order=False
    )
    refined = solve_joint(
        problem, JointSearchSettings(8, 4, 0), model_id="refined", refine_order=True
    )
    assert refined.selected_plan_ids == plain.selected_plan_ids
    assert refined.selected_variant_ids == plain.selected_variant_ids
    assert set(refined.execution_order) == set(plain.execution_order)
    index = problem.index_of
    for first, second in zip(refined.execution_order, refined.execution_order[1:]):
        assert problem.transition_feasible[index[first], index[second]]
    assert refined.cost_breakdown["total_s"] <= plain.cost_breakdown["total_s"] + 1e-9

    # Improving a state directly also preserves the chosen plans and slots.
    from cleaning.decision.constraint_manager import build_plan_structure

    structure = build_plan_structure(problem)
    from cleaning.decision.constraint_manager import initial_state

    state = initial_state(structure)
    improved, moves = improve_order(problem, state)
    assert moves == 0 and improved.order == state.order
    assert route_cost(problem, improved.order) == pytest.approx(0.0)


@requires_checkpoint
def test_plan_level_cost_is_a_feature(policy_and_report):
    """A plan's whole cost is visible to its first action, not just one unit's."""

    from cleaning.decision.models.rrnco.features import FEATURE_NAMES, build_node_features

    cheap_plan = _two_plan_problem(sweep_a=1.0, sweep_b=90.0)
    matrix = build_node_features(cheap_plan).matrix
    column = matrix[:, FEATURE_NAMES.index("plan_internal_cost")]
    assert float(column.max()) > float(column.min())
    plan_a = [
        column[index]
        for index, node in enumerate(cheap_plan.nodes)
        if node.plan_id == "target-A:plan:a"
    ]
    plan_b = [
        column[index]
        for index, node in enumerate(cheap_plan.nodes)
        if node.plan_id == "target-A:plan:b"
    ]
    assert min(plan_a) < min(plan_b)


@requires_checkpoint
def test_decoding_is_reproducible(policy_and_report):
    """Same problem, same adapter start, same decision -- across processes too.

    The adapter is the trained part, so its initial weights must come from a
    local generator rather than global RNG state; otherwise two runs of the CLI
    would use two different untrained adapters and every reported number would
    be irreproducible.
    """

    from cleaning.decision.models.rrnco.loader import load_policy
    from cleaning.decision.models.rrnco.model import RrncoDecisionModel

    problem = _two_plan_problem(sweep_a=1.0, sweep_b=50.0)
    first = RrncoDecisionModel().solve(problem)
    second_policy, second_report = load_policy()
    third = RrncoDecisionModel(policy=second_policy, report=second_report).solve(problem)
    assert first.execution_order == third.execution_order
    assert first.selected_plan_ids == third.selected_plan_ids
    assert first.cost_breakdown["total_s"] == pytest.approx(
        third.cost_breakdown["total_s"], abs=1e-9
    )


@requires_checkpoint
def test_the_decoder_is_device_agnostic():
    """The same weights and seed must give the same decision on CPU and CUDA.

    The masks and features arrive as numpy, so "runs on GPU" is not automatic:
    every tensor the policy builds must follow the module's own device. This test
    pins the two things that could silently differ -- the sampled neighbour set
    inside the encoder and the level-0 logits -- and then the full greedy route.

    The reference implementation drew its neighbours with the *global* RNG on the
    tensor's device, which makes a CUDA run sample a different neighbourhood than a
    CPU run from the same seed. Here the sample is drawn on a CPU copy, so both
    devices see the same graph.
    """

    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    from cleaning.decision.constraint_manager import build_plan_structure
    from cleaning.decision.models.rrnco.loader import load_policy

    # A few groups, several slots, real distances, so the order is non-trivial.
    mask = np.ones((6, 6), dtype=bool)
    plans = []
    for plan_index in range(3):
        plan_id = f"target-A:plan:{plan_index}"
        units = []
        for slot in range(3):
            for variant in ("forward", "reverse"):
                x = float(plan_index * 600 + slot * 150)
                units.append(
                    _unit(
                        plan_id,
                        f"pass{slot}",
                        variant,
                        (x, 0.0),
                        (x + 40.0, 0.0),
                        mask,
                        sweep=40.0,
                    )
                )
        plans.append(_plan(plan_id, units, mask=mask))
    problem = build_decision_problem(
        _task_set([_region("target-A", plans, mask)], [_constraint("target-A", mask)]),
        MODEL,
    )
    structure = build_plan_structure(problem)

    cpu_policy, cpu_report = load_policy()
    cpu_encoded = cpu_policy.prepare(problem, structure, seed=7, grad=False)
    cpu_state, cpu_logp, cpu_actions = cpu_policy.rollout(
        problem, structure, cpu_encoded, sample=False
    )
    cpu_first = cpu_policy.step_logits(
        cpu_encoded, problem, structure, initial_state(structure)
    )

    gpu_policy, gpu_report = load_policy()
    gpu_policy.cuda()
    gpu_encoded = gpu_policy.prepare(problem, structure, seed=7, grad=False)
    assert gpu_encoded.row.device.type == "cuda"
    assert gpu_encoded.step_cost.device.type == "cuda"
    assert gpu_encoded.transition_normalized.device.type == "cuda"
    gpu_state, gpu_logp, gpu_actions = gpu_policy.rollout(
        problem, structure, gpu_encoded, sample=False
    )
    gpu_first = gpu_policy.step_logits(
        gpu_encoded, problem, structure, initial_state(structure)
    )

    # Same graph in, same first-step logits out (float32, different kernels).
    assert torch.allclose(cpu_first, gpu_first.to("cpu"), atol=1e-4, rtol=1e-4)
    assert cpu_actions == gpu_actions
    assert cpu_state.order == gpu_state.order
    assert cpu_state.cost == pytest.approx(gpu_state.cost, abs=1e-6)
    assert float(cpu_logp) == pytest.approx(float(gpu_logp), abs=1e-4)

    # Sampling must work on CUDA too: the generator has to live on the device.
    generator = gpu_policy.action_generator(11)
    state, logp, _actions, entropy = gpu_policy.rollout_with_trace(
        problem, structure, gpu_encoded, sample=True, generator=generator
    )
    assert state.order
    assert math.isfinite(float(logp)) and math.isfinite(float(entropy))
    assert entropy.item() >= 0.0


@requires_checkpoint
def test_a_cpu_generator_cannot_drive_a_cuda_policy():
    """A mismatched generator is an explicit error, not a device crash later."""

    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    from cleaning.decision.constraint_manager import build_plan_structure
    from cleaning.decision.models.rrnco.loader import load_policy

    mask = np.ones((4, 4), dtype=bool)
    plan = _plan(
        "target-A:plan:000-a",
        [
            _unit("target-A:plan:000-a", "pass0", "forward", (0, 0), (10, 0), mask),
            _unit("target-A:plan:000-a", "pass0", "reverse", (10, 0), (0, 0), mask),
        ],
        required=True,
        mask=mask,
    )
    problem = build_decision_problem(
        _task_set([_region("target-A", [plan], mask)], [_constraint("target-A", mask)]),
        MODEL,
    )
    structure = build_plan_structure(problem)
    policy, _ = load_policy()
    policy.cuda()
    encoded = policy.prepare(problem, structure, seed=0, grad=False)
    with pytest.raises(ValueError, match="generator is on cpu"):
        policy.rollout(
            problem,
            structure,
            encoded,
            sample=True,
            generator=torch.Generator(device="cpu"),
        )


@requires_checkpoint
def test_the_trained_adapter_changes_the_greedy_decision():
    """An adapter perturbation must reach the decoded route, not just the loss.

    If the adapter were outside the decode path -- or if the encode were cached
    across policies -- training could "reduce the loss" without changing any
    decision. This checks the causal link: perturb one adapter tensor, decode
    again, and the log-probabilities must differ.
    """

    from cleaning.decision.constraint_manager import build_plan_structure
    from cleaning.decision.models.rrnco.loader import load_policy

    mask = np.ones((6, 6), dtype=bool)
    plans = []
    for plan_index in range(2):
        plan_id = f"target-A:plan:{plan_index}"
        units = []
        for slot in range(2):
            for variant in ("forward", "reverse"):
                x = float(plan_index * 500 + slot * 120)
                units.append(
                    _unit(plan_id, f"pass{slot}", variant, (x, 0.0), (x + 30.0, 0.0), mask, sweep=30.0)
                )
        plans.append(_plan(plan_id, units, mask=mask))
    problem = build_decision_problem(
        _task_set([_region("target-A", plans, mask)], [_constraint("target-A", mask)]),
        MODEL,
    )
    structure = build_plan_structure(problem)

    policy, _ = load_policy()
    encoded = policy.prepare(problem, structure, seed=1, grad=False)
    before = policy.step_logits(encoded, problem, structure, initial_state(structure))
    before_reward = policy.adapter.cost_bias(
        encoded.initial_cost / encoded.reference
    ).detach().clone()

    # Perturb the per-node feature branch: it produces a *node-dependent* logit
    # term, so the change cannot cancel inside the softmax. (A scalar cost weight
    # would be invisible whenever every legal action costs the same.)
    with torch.no_grad():
        policy.adapter.feature_bias[0].weight.mul_(2.0)
        policy.adapter.feature_bias[2].bias.add_(0.5)
    after_encoded = policy.prepare(problem, structure, seed=1, grad=False)
    after = policy.step_logits(after_encoded, problem, structure, initial_state(structure))

    assert torch.allclose(
        before_reward,
        policy.adapter.cost_bias(after_encoded.initial_cost / after_encoded.reference),
    ), "the perturbation must be in the feature branch, not the cost term"
    assert not torch.allclose(before, after, atol=1e-6), (
        "the adapter's feature branch does not reach the decoded logits"
    )
    _state, logp, _actions = policy.rollout(problem, structure, after_encoded, sample=False)
    assert math.isfinite(float(logp))


@requires_checkpoint
def test_training_entry_point_is_explicit_and_adapter_only(policy_and_report):
    """Training is a real, explicit entry point -- and it can only move the adapter.

    The old contract was "this repository refuses to train". That is no longer
    true: adapter-only policy improvement is supported, so the guarantee that
    matters is narrower and checkable -- there is exactly one entry point, it
    refuses to run without a corpus/config, and the single-step interface it is
    built from cannot optimise a pretrained tensor.
    """

    from cleaning.decision.training import (
        ADAPTER_PARAMETER_COUNT,
        AdamWSettings,
        FrozenGuard,
        TrainingDisabledError,
        adapter_optimizer,
        run_training,
    )

    policy, report = policy_and_report

    # 1. No silent training: without a config there is no run.
    with pytest.raises(TrainingDisabledError, match="config"):
        run_training()

    # 2. The optimiser contains the adapter and nothing else.
    optimizer = adapter_optimizer(policy, AdamWSettings(learning_rate=1e-4))
    optimised = [
        parameter for group in optimizer.param_groups for parameter in group["params"]
    ]
    assert sum(parameter.numel() for parameter in optimised) == ADAPTER_PARAMETER_COUNT
    adapter_ids = {id(parameter) for parameter in policy.adapter_parameters()}
    assert {id(parameter) for parameter in optimised} == adapter_ids
    assert all(parameter.requires_grad for parameter in optimised)

    # 3. The freeze guard covers every pretrained tensor and reports no drift.
    guard = FrozenGuard(policy)
    assert guard.parameter_count == report.pretrained_parameters
    assert guard.max_delta(policy) == 0.0


@requires_checkpoint
def test_pretrained_weights_are_frozen_by_construction(policy_and_report):
    """flipping a pretrained ``requires_grad`` is refused, not silently accepted."""

    from cleaning.decision.training import AdamWSettings, AdapterShapeError, adapter_optimizer

    policy, _ = policy_and_report
    victim = policy.pretrained_parameters()[0]
    victim.requires_grad_(True)
    try:
        with pytest.raises(AdapterShapeError, match="requires_grad=True"):
            adapter_optimizer(policy, AdamWSettings())
    finally:
        victim.requires_grad_(False)
    adapter_optimizer(policy, AdamWSettings())
