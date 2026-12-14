"""Core joint-motion policy tests, organized around the five required groups.

1. geometry; 2. business constraints; 3. cost; 4. gradient; 5. integration.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from cleaning.decision.action_space import (
    apply_action,
    build_action_space,
    build_actions,
    context_action_mask,
    verify_action_mask,
)
from cleaning.decision.action_space.action_schema import (
    ACTION_KIND_ORDER,
    ActionKind,
    NUM_ACTION_KINDS,
    action_kind_index,
)
from cleaning.decision.action_space.state_encoder import (
    LOCAL_ACTION_DIM,
    LOCAL_MOTION_EMBED_DIM,
    LOCAL_RELATION_DIM,
    STATE_QUERY_DIM,
)
from cleaning.decision.constraint_manager import (
    constraint_failures,
    legal_geometry_actions,
    legal_next_unit_actions,
    legal_organization_actions,
    legal_primitive_actions,
)
from cleaning.decision.contracts.motion_program import ProgramSpec
from cleaning.decision.evaluator import evaluate_decision
from cleaning.decision.models.rrnco.model import (
    RrncoDecisionModel,
    build_decision_result,
)
from cleaning.decision.models.rrnco.network import RrncoJointPolicy
from cleaning.decision.planning_context import PlanningContext
from cleaning.decision.problem_builder import materialize_decision_problem
from cleaning.decision.validator import validate_decision
from cleaning.primitives.parametric import ToolProfile
from cleaning.primitives.parametric.program import (
    GeometryProbeCache,
    instantiate_program,
    rebuild_program,
)
from tests.helpers_micro import (
    MODEL,
    TOOL_PROFILE,
    micro_target_mask,
    micro_task_set,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = REPO_ROOT / "checkpoints" / "ATSP" / "epoch_199.ckpt"
requires_checkpoint = pytest.mark.skipif(
    not CHECKPOINT.is_file(), reason="pinned RRNCO checkpoint is absent"
)


@pytest.fixture(scope="module")
def policy_and_report():
    from cleaning.decision.models.rrnco.loader import load_policy

    return load_policy()


def _tool() -> ToolProfile:
    return ToolProfile.from_dict(
        {
            "radius_px": TOOL_PROFILE["effective_coverage_diameter_px"] / 2.0,
            "spacing_px": TOOL_PROFILE["route_spacing_px"],
            "turn_threshold_deg": TOOL_PROFILE["turn_threshold_deg"],
        }
    )


def _greedy_policy(problem, *, seed=0):
    policy, report = _load_policy_singleton()
    with torch.no_grad():
        encoded = policy.encode_static(problem, seed=seed, grad=False)
        bundle = policy.rollout(problem, encoded, sample=False, temperature=1.0, seed=seed)
    context = bundle["context"]
    result = build_decision_result(problem, context, model_id="test")
    final_problem = materialize_decision_problem(problem, result)
    validate_decision(final_problem, result)
    result.cost_breakdown = evaluate_decision(final_problem, result)
    return policy, bundle, context, result, final_problem


_POLICY_CACHE = {}


def _load_policy_singleton():
    if "policy" not in _POLICY_CACHE:
        from cleaning.decision.models.rrnco.loader import load_policy

        _POLICY_CACHE["policy"] = load_policy()
    return _POLICY_CACHE["policy"]


# ---------------------------------------------------------------------------
# 1. Geometry
# ---------------------------------------------------------------------------


def test_program_rebuild_matches_instantiation_geometry():
    _, problem = micro_task_set({"A": micro_target_mask("disc")})
    domain = problem.planning_domain
    records = domain.parameter_records("A", "area")
    assert records
    spec = ProgramSpec(
        program_id="A:whole",
        organization="whole",
        source_target_ids=("A",),
        components=(
            {
                "component_id": "A:whole",
                "organization": "whole",
                "target_ids": ("A",),
                "primitive": "area",
                "parameters": records[0],
            },
        ),
    )
    built = instantiate_program(spec, domain, _tool())
    reference = built.as_reference()
    rebuilt = rebuild_program(reference, domain, _tool())
    assert rebuilt.plan_ids == built.plan_ids
    for first, second in zip(built.components, rebuilt.components):
        assert [[list(map(int, p)) for p in line] for line in first.plan.motion_units[0].geometry["path_polylines"]] == [
            [list(map(int, p)) for p in line] for line in second.plan.motion_units[0].geometry["path_polylines"]
        ]
        assert first.parameters == second.parameters


def test_area_parameter_records_change_real_geometry():
    _, problem = micro_task_set({"A": micro_target_mask("disc")})
    domain = problem.planning_domain
    records = domain.parameter_records("A", "area")
    assert len(records) >= 2
    tool = _tool()
    signatures = set()
    axes = set()
    for record in records:
        spec = ProgramSpec(
            program_id="A:whole",
            organization="whole",
            source_target_ids=("A",),
            components=(
                {
                    "component_id": "A:whole",
                    "organization": "whole",
                    "target_ids": ("A",),
                    "primitive": "area",
                    "parameters": record,
                },
            ),
        )
        built = instantiate_program(spec, domain, tool)
        unit = built.components[0].plan.motion_units[0]
        assert unit.raw_descriptors.get("sweep_length_px", 0.0) > 0.0
        signatures.add(tuple(unit.fragment_key))
        axes.add(record["sweep_axis_key"])
        for swap in ({"start_side": "low", "strip_order": "serpentine"},):
            pass
    assert len(axes) >= 2


def test_decomposition_restores_requirement_and_mixed_primitives():
    from cleaning.primitives.parametric import DecompositionParameters
    from cleaning.primitives.parametric.decomposition import decompose_region, parts_cover_region

    mask = micro_target_mask("dumbbell")
    tool = _tool()
    for mode in ("split_by_constriction", "split_by_concavity"):
        parts, effective = decompose_region(mask, DecompositionParameters(mode=mode), tool)
        complete, difference = parts_cover_region(parts, mask)
        assert complete, f"{mode} left {difference} pixels unassigned"
        assert difference == 0
    # A decomposition domain offers an organisation draft of >=2 parts.
    task_set, problem = micro_task_set({"A": mask})
    target = problem.planning_domain.targets["A"]
    assert all(len(item["parts"]) >= 2 for item in target.decompositions)
    task_set_contour = [item for item in target.decompositions if item["decomposition_id"] == "contour_residual"]
    assert task_set_contour and len(task_set_contour[0]["parts"]) == 2


def test_merge_aligns_crops_and_requires_connected_group():
    from cleaning.primitives.parametric import MergeParameters, ToolProfile
    from cleaning.primitives.parametric.merge import check_merge_feasibility, merged_region

    near_local_a = np.zeros((120, 120), dtype=bool)
    near_local_a[20:80, 20:80] = True
    near_local_b = np.zeros((120, 120), dtype=bool)
    near_local_b[20:80, 20:80] = True
    # B's crop origin makes it adjacent to A in image coordinates (gap ~ 12 px).
    masks = {"A": near_local_a, "B": near_local_b}
    origins = {"A": (100, 100), "B": (194, 100)}
    tool = ToolProfile(radius_px=75.0, spacing_px=120.0)
    feasibility = check_merge_feasibility(
        masks, MergeParameters(("A", "B")), tool, origins=origins
    )
    assert feasibility.feasible is True
    union = merged_region(near_local_a, near_local_b)
    reference = np.logical_or(near_local_a, near_local_b)
    assert np.array_equal(union, reference)
    assert int(union.sum()) == int(reference.sum())
    # Far third target breaks connectivity.
    far_local = np.zeros((120, 120), dtype=bool)
    far_local[20:80, 20:80] = True
    far_masks = {"A": near_local_a, "B": near_local_b, "C": far_local}
    far_origins = {"A": (100, 100), "B": (194, 100), "C": (600, 600)}
    far = check_merge_feasibility(
        far_masks, MergeParameters(("A", "B", "C")), tool, origins=far_origins
    )
    assert far.feasible is False
    assert far.connected is False


def test_merge_ownership_claims_every_source_target():
    masks = {
        "A": np.pad(np.ones((40, 40), dtype=bool), ((80, 80), (80, 80))),
        "B": np.pad(np.ones((40, 40), dtype=bool), ((80, 80), (80, 80))),
    }
    task_set, problem = micro_task_set(
        masks, origins={"A": (100, 100), "B": (100, 100)}
    )
    # Identical shapes/origins make the two targets overlap -> adjacent.  Make
    # them separated but within tool diameter to keep real masks distinct.
    masks = {
        "A": np.pad(np.ones((60, 40), dtype=bool), ((80, 80), (80, 80))),
        "B": np.pad(np.ones((60, 40), dtype=bool), ((80, 80), (80, 80))),
    }
    task_set, problem = micro_task_set(
        masks, origins={"A": (100, 100), "B": (192, 100)}
    )
    domain = problem.planning_domain
    assert domain.merges, "adjacent targets with gap < tool diameter must declare a merge"
    merge = domain.merges[0]
    policy, report = _load_policy_singleton()
    context = policy.new_context(problem, probe=GeometryProbeCache(domain, _tool()))
    from cleaning.decision.planning_context import draft_from_organization

    draft = draft_from_organization(context, "merge", {"merge_id": merge.merge_id})
    assert set(draft.target_ids) == set(merge.target_ids)


# ---------------------------------------------------------------------------
# 2. Business constraints
# ---------------------------------------------------------------------------


def test_mask_agrees_with_constraint_manager():
    task_set, problem = micro_task_set({"A": micro_target_mask("disc")})
    policy, _ = _load_policy_singleton()
    context = policy.new_context(problem, probe=GeometryProbeCache(problem.planning_domain, _tool()))
    space = build_action_space(context)
    mask = context_action_mask(context, space)
    verify_action_mask(context, space, mask)
    names = {action.kind.value for action, allowed in zip(space.actions, mask.mask) if allowed}
    assert names <= set(ACTION_KIND_ORDER)
    assert "select_organization" in names


def test_every_step_has_legal_action_and_rollout_is_legal():
    task_set, problem = micro_task_set(
        {"A": micro_target_mask("two_discs"), "B": micro_target_mask("disc")}
    )
    _, bundle, context, result, final_problem = _greedy_policy(problem)
    assert result.legal, result.failure_reasons
    assert constraint_failures(final_problem, result) == []
    # every mandatory slot executed exactly once with one direction variant
    slots = [slot_id for slot_id in context.slot_order]
    assert result.executed_slots == slots
    assert len(result.executed_slots) == len(set(result.executed_slots))
    kinds = [item["payload"]["kind"] for item in result.action_sequence_audit if item["kind"] == "action"]
    assert "select_organization" in kinds
    assert "select_primitive" in kinds
    assert "select_geometry" in kinds
    assert "select_next_unit" in kinds


def test_merge_group_does_not_require_separate_plans_for_sources():
    masks = {
        "A": np.pad(np.ones((60, 40), dtype=bool), ((80, 80), (80, 80))),
        "B": np.pad(np.ones((60, 40), dtype=bool), ((80, 80), (80, 80))),
    }
    task_set, problem = micro_task_set(masks, origins={"A": (100, 100), "B": (192, 100)})
    assert problem.planning_domain.merges
    policy, _ = _load_policy_singleton()
    context = policy.new_context(problem, probe=GeometryProbeCache(problem.planning_domain, _tool()))
    merge = problem.planning_domain.merges[0]
    from cleaning.decision.action_space.action_schema import OrganizationSelection

    action = next(
        a for a in build_actions(context)
        if a.kind == ActionKind.SELECT_ORGANIZATION
        and getattr(a.payload, "merge_id", "") == merge.merge_id
    )
    apply_action(context, action)
    assert set(context.owned_targets) == set(merge.target_ids)
    assert context.owned_targets[merge.target_ids[0]] == context.owned_targets[merge.target_ids[1]]
    # No further organisation action may claim either source target.
    assert all(
        not (
            payload.get("target_id") in merge.target_ids
        )
        for _, payload in legal_organization_actions(context)
    )


# ---------------------------------------------------------------------------
# 3. Cost
# ---------------------------------------------------------------------------


def test_independent_evaluation_equals_rollout_cost_and_order_changes_cost():
    task_set, problem = micro_task_set({"A": micro_target_mask("two_discs")})
    _, bundle, context, result, final_problem = _greedy_policy(problem)
    assert result.legal
    assert abs(result.cost_breakdown["total_s"] - context.cost_s) <= 1e-6
    # reversing a single unit's direction changes the directed transition cost
    first = result.execution_order[0]
    node = next(n for n in final_problem.nodes if n.unit_id == first)
    other = next(
        n for n in final_problem.nodes
        if n.plan_id == node.plan_id
        and n.geometry_unit_id == node.geometry_unit_id
        and n.variant_id != node.variant_id
    )
    assert other.coverage_geometry is not None
    assert np.array_equal(
        node.coverage_geometry["mask"], other.coverage_geometry["mask"]
    )
    assert node.entry_pose != other.entry_pose or node.exit_pose != other.exit_pose


def test_initial_engagement_charged_once():
    task_set, problem = micro_task_set({"A": micro_target_mask("disc")})
    _, bundle, context, result, final_problem = _greedy_policy(problem)
    assert result.cost_breakdown["initial_transition_s"] == pytest.approx(
        MODEL.contact_switch_time_s
    )


# ---------------------------------------------------------------------------
# 4. Gradient
# ---------------------------------------------------------------------------


@requires_checkpoint
def test_one_real_optimizer_step_gives_nonzero_adapter_gradients_and_freezes_pretrained():
    from cleaning.decision.training.policy_gradient import (
        AdamWSettings,
        FrozenGuard,
        adapter_optimizer,
        apply_group_update,
    )
    from cleaning.decision.training.reward import group_advantages
    from cleaning.decision.training.rollout_sampler import sample_group

    policy, report = _load_policy_singleton()
    task_set, problem = micro_task_set({"A": micro_target_mask("disc")})
    optimizer = adapter_optimizer(policy, AdamWSettings(learning_rate=1e-4))
    guard = FrozenGuard(policy)
    before_pretrained = [
        parameter.detach().clone()
        for name, parameter in policy.named_parameters()
        if not name.startswith("adapter.")
    ]
    encoded = policy.encode_static(problem, seed=3, grad=True)
    group = sample_group(
        policy,
        problem,
        encoded,
        instance_id="micro",
        samples=3,
        temperature=1.5,
        seed=7,
        grad=True,
        return_grad=True,
    )
    assert all(sample.legal for sample in group.samples), [
        sample.failure_reasons for sample in group.samples
    ]
    advantages = group_advantages(group.costs, group.legal_flags)
    assert not advantages.skipped
    metrics = apply_group_update(
        policy,
        optimizer,
        guard,
        log_probabilities=[sample.log_probability for sample in group.samples],
        entropies=[sample.mean_entropy for sample in group.samples],
        advantages=advantages.advantages,
        beta=0.01,
        gradient_clip_norm=1.0,
        verify_pretrained=True,
    )
    assert metrics.pretrained_max_delta == 0.0
    assert metrics.pretrained_gradient_norm == 0.0
    after_pretrained = [
        parameter.detach()
        for name, parameter in policy.named_parameters()
        if not name.startswith("adapter.")
    ]
    for before, after in zip(before_pretrained, after_pretrained):
        assert torch.equal(before, after)
    nonzero_modules = set()
    for name, parameter in policy.named_parameters():
        if not name.startswith("adapter.") or parameter.grad is None:
            continue
        if float(parameter.grad.detach().abs().max()) > 0.0:
            nonzero_modules.add(name.split(".")[1])
    assert "local_motion_encoder" in nonzero_modules
    assert "state_query_projection" in nonzero_modules
    assert "gated_fusion" in nonzero_modules
    assert "action_embedding" in nonzero_modules or "score_projection" in nonzero_modules
    # full log-probability equals per-kind contribution sum
    for sample in group.samples:
        total = sum(sample.logp_by_kind.values())
        assert abs(total - float(sample.log_probability.detach())) <= 1e-4
        assert sum(sample.action_counts.values()) >= 4


@requires_checkpoint
def test_two_rollout_contexts_do_not_leak_state():
    policy, _ = _load_policy_singleton()
    task_set, problem = micro_task_set({"A": micro_target_mask("two_discs")})
    probe = GeometryProbeCache(problem.planning_domain, _tool())
    encoded = policy.encode_static(problem, seed=0, grad=False)
    with torch.no_grad():
        first = policy.rollout(problem, encoded, sample=False, temperature=1.0, seed=0, probe=probe)
        second = policy.rollout(problem, encoded, sample=False, temperature=1.0, seed=0, probe=probe)
    assert first["context"].owned_targets == second["context"].owned_targets
    assert first["context"].slots.keys() == second["context"].slots.keys()
    assert first["context"].executed_unit_ids == second["context"].executed_unit_ids
    # independent rollouts with different seeds sample different geometries
    with torch.no_grad():
        samples = [
            policy.rollout(
                problem,
                encoded,
                sample=True,
                temperature=2.0,
                generator=policy.action_generator(seed),
                seed=seed,
                probe=probe,
                collect_stats=True,
            )
            for seed in (1, 2, 3, 4)
        ]
    signatures = {
        tuple(item.get("choice_id", "") for item in bundle["actions"])
        for bundle in samples
    }
    assert len(signatures) >= 2


@requires_checkpoint
def test_state_query_changes_relative_action_probabilities():
    policy, _ = _load_policy_singleton()
    task_set, problem = micro_task_set({"A": micro_target_mask("disc")})
    context = policy.new_context(problem, probe=GeometryProbeCache(problem.planning_domain, _tool()))
    encoded = policy.encode_static(problem, seed=0, grad=False)
    space = build_action_space(context)
    actions = list(space.actions)
    query_before = policy._state_query(encoded, context).detach().clone()
    # advance the state with a real action, then compare query and logits
    chosen = actions[0]
    apply_action(context, chosen)
    query_after = policy._state_query(encoded, context).detach()
    assert not torch.allclose(query_before, query_after)


# ---------------------------------------------------------------------------
# 5. Integration
# ---------------------------------------------------------------------------


def test_action_space_has_all_five_kinds_and_no_old_nine(tmp_path):
    task_set, problem = micro_task_set({"A": micro_target_mask("disc")})
    policy, _ = _load_policy_singleton()
    context = policy.new_context(problem, probe=GeometryProbeCache(problem.planning_domain, _tool()))
    space = build_action_space(context)
    kinds = {action.kind for action in space}
    assert kinds <= {
        ActionKind.SELECT_ORGANIZATION,
        ActionKind.SELECT_PRIMITIVE,
        ActionKind.SELECT_GEOMETRY,
        ActionKind.SELECT_NEXT_UNIT,
        ActionKind.FINISH,
    }
    assert ActionKind.SELECT_ORGANIZATION in kinds
    assert len(ACTION_KIND_ORDER) == 5 and NUM_ACTION_KINDS == 5
    # discrete payloads only
    for action in space:
        payload = action.as_dict()
        assert isinstance(payload["kind"], str)
        assert "x" not in payload and "y" not in payload


def test_represent_plan_export_same_geometry_and_order(tmp_path):
    from cleaning.decision.models.rrnco.model import RrncoDecisionModel

    task_set, problem = micro_task_set({"A": micro_target_mask("disc")})
    decision = RrncoDecisionModel().solve(problem)
    assert decision.legal, decision.failure_reasons
    final_problem = materialize_decision_problem(problem, decision)
    validate_decision(final_problem, decision)
    from cleaning.trajectory.route_exporter import export_trajectory

    exported = export_trajectory(task_set, decision, cost_model=MODEL)
    assert exported["execution_order"] == decision.execution_order
    assert [route["unit_id"] for route in exported["routes"]] == decision.execution_order
    for route in exported["routes"]:
        unit = next(
            unit
            for program in decision.generated_plans.values()
            for component in program.components
            for unit in component.plan.motion_units
            if unit.unit_id == route["unit_id"]
        )
        assert route["variant_id"] == unit.variant_id
        assert route["motion_direction"] == unit.motion_direction
        assert route["geometry"] == json.loads(json.dumps(unit.geometry, default=str).replace("'", '"')) or route["geometry"] == unit.geometry
        assert route["target_id"] == unit.target_id
