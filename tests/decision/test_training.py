"""Adapter-only training: rewards, group split, freeze guard, checkpoint hygiene.

The instances are tiny on purpose. Each test isolates one rule of the training
contract, and every one of them is cheap enough to run in the normal suite:

1. the reward is the cost relative to the reference, and it is not the cost;
2. a group with no spread contributes nothing -- and does not produce NaN;
3. an illegal rollout is dropped, not punished;
4. the split never puts one scene group on two sides;
5. the optimiser only contains ``adapter.*``, and only 22,530 parameters;
6. pretrained weights are proven unmoved and unmoved-gradiented;
7. an adapter checkpoint round-trips and refuses a different base checkpoint;
8. the entropy coefficient and temperature decay are linear and floor at 0.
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
from cleaning.decision.cost_model import ExecutionCostModel
from cleaning.decision.problem_builder import build_decision_problem
from cleaning.decision.training.reward import (
    MIN_COST_SPREAD_S,
    ReferenceCostCache,
    RewardError,
    build_loss,
    entropy_coefficient,
    group_advantages,
    relative_reward,
    sampling_temperature,
)

MODEL = ExecutionCostModel(50.0, 120.0, 0.4, 0.25, 0.2, 30.0)
REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = REPO_ROOT / "checkpoints" / "ATSP" / "epoch_199.ckpt"
requires_checkpoint = pytest.mark.skipif(
    not CHECKPOINT.is_file(), reason="pinned RRNCO checkpoint is absent"
)


# ---------------------------------------------------------------------------
# Small instance, built through the real problem_builder
# ---------------------------------------------------------------------------


def _unit(plan_id, geometry_id, variant, x, mask, *, sweep=10.0, target="T"):
    return MotionUnit(
        unit_id=f"{plan_id}:{geometry_id}:{variant}",
        target_id=target,
        plan_id=plan_id,
        primitive_type="area",
        geometry={"path_polylines": [[[0, 0], [sweep, 0]]], "coverage_origin_xy": [0, 0]},
        entry_pose=Pose(x, 0.0, 0.0),
        exit_pose=Pose(x + sweep, 0.0, 0.0),
        motion_direction="reverse" if variant == "reverse" else "forward",
        coverage_geometry=coverage_geometry(mask, (0, 0)),
        raw_descriptors={
            "sweep_length_px": float(sweep),
            "turn_count": 0,
            "target_coverage_fraction": 1.0,
            "pass_id": geometry_id,
            "fragment_index": 0,
        },
        variant_id=variant,
        geometry_unit_id=f"{plan_id}:{geometry_id}",
    )


def _problem(*, plans=2):
    mask = np.ones((6, 6), dtype=bool)
    motion_plans = []
    for index in range(plans):
        plan_id = f"T:plan:{index}"
        units = []
        for slot in range(2):
            x = float(index * 800 + slot * 200)
            units.append(_unit(plan_id, f"pass{slot}", "forward", x, mask))
            units.append(_unit(plan_id, f"pass{slot}", "reverse", x, mask))
        motion_plans.append(
            MotionPlan(
                plan_id=plan_id,
                target_id="T",
                primitive_type="area",
                motion_units=units,
                execution_role=ExecutionRole.ALTERNATIVE.value,
                alternative_group_id="T:plans",
                coverage_geometry=coverage_geometry(mask, (0, 0)),
            )
        )
    task_set = CandidateTaskSet(
        schema_version="candidate-task-set/2.0",
        task_id="training-toy",
        coordinate_frame="image_pixels",
        tool_profile={
            "deployment_mm_per_px": 0.2,
            "effective_coverage_diameter_px": 150.0,
        },
        targets=[
            CleaningTaskRegion(
                target_id="T",
                region_geometry=coverage_geometry(mask, (0, 0)),
                motion_plans=motion_plans,
            )
        ],
        coverage_constraints=[
            CoverageConstraint(
                constraint_id="coverage:T",
                target_id="T",
                minimum_fraction=1.0,
                required_geometry=coverage_geometry(mask, (0, 0)),
            )
        ],
    )
    return build_decision_problem(task_set, MODEL)


# ---------------------------------------------------------------------------
# 1. The reward is relative, not the raw cost
# ---------------------------------------------------------------------------


def test_reward_is_relative_to_the_reference_not_the_raw_cost():
    assert relative_reward(100.0, 90.0) == pytest.approx(0.1)
    assert relative_reward(100.0, 110.0) == pytest.approx(-0.1)
    assert relative_reward(100.0, 100.0) == pytest.approx(0.0)
    # Scale-free: doubling both sides leaves the reward unchanged.
    assert relative_reward(200.0, 180.0) == pytest.approx(relative_reward(100.0, 90.0))
    with pytest.raises(RewardError, match="positive and finite"):
        relative_reward(0.0, 1.0)
    with pytest.raises(RewardError, match="finite"):
        relative_reward(1.0, float("nan"))


def test_group_advantages_are_standardised_inside_the_group():
    costs = [90.0, 95.0, 100.0, 105.0]
    actions = [[0, 1], [0, 1, 2], [1, 0, 2], [2, 0, 1]]
    result = group_advantages(costs, [True] * 4, actions, reference_cost_s=100.0)
    assert not result.skipped
    assert result.rewards[0] == pytest.approx(0.10)
    assert result.rewards[2] == pytest.approx(0.0)
    mean = sum(result.advantages) / len(result.advantages)
    assert mean == pytest.approx(0.0, abs=1e-9)
    # Cheaper than reference => positive advantage, dearer => negative.
    assert result.advantages[0] > 0 > result.advantages[3]
    assert result.cost_spread_s == pytest.approx(15.0)


def test_a_group_with_no_spread_is_skipped_and_never_produces_nan():
    identical_costs = [100.0, 100.0, 100.0]
    distinct_actions = [[0, 1], [0, 1, 2], [1, 0]]
    same_cost = group_advantages(
        identical_costs, [True] * 3, distinct_actions, reference_cost_s=100.0
    )
    assert same_cost.skipped
    assert "spread" in same_cost.reason
    assert all(value == 0.0 for value in same_cost.advantages)

    spread_costs = [100.0, 100.0 + MIN_COST_SPREAD_S / 2.0, 100.0]
    tiny = group_advantages(
        spread_costs, [True] * 3, distinct_actions, reference_cost_s=100.0
    )
    assert tiny.skipped

    same_actions = group_advantages(
        [90.0, 95.0, 100.0], [True] * 3, [[0, 1]] * 3, reference_cost_s=100.0
    )
    assert same_actions.skipped
    assert "same action sequence" in same_actions.reason
    for value in same_actions.advantages:
        assert math.isfinite(value)


def test_an_illegal_rollout_is_dropped_not_punished():
    costs = [90.0, float("nan"), 100.0]
    legal = [True, False, True]
    actions = [[0, 1], [], [1, 0]]
    result = group_advantages(costs, legal, actions, reference_cost_s=100.0)
    assert not result.skipped
    assert result.legal_count == 2
    assert result.advantages[1] == 0.0
    assert math.isnan(result.rewards[1])

    # Fewer than two legal samples is not enough to standardise against.
    one_legal = group_advantages(costs, [True, False, False], actions, reference_cost_s=100.0)
    assert one_legal.skipped
    assert all(value == 0.0 for value in one_legal.advantages)


def test_the_loss_is_the_advantage_times_log_probability_minus_entropy():
    logp = torch.tensor([-1.0, -2.0], requires_grad=True)
    entropy = torch.tensor([0.5, 0.25], requires_grad=True)
    advantages = [1.0, -1.0]
    beta = 0.1
    loss = build_loss([logp[0], logp[1]], [entropy[0], entropy[1]], advantages, beta=beta)
    expected = -((-1.0 * 1.0) + (-2.0 * -1.0)) / 2.0 - beta * (0.375)
    assert float(loss) == pytest.approx(expected)
    loss.backward()
    # d/dlogp_i = -A_i / 2
    assert float(logp.grad[0]) == pytest.approx(-0.5)
    assert float(logp.grad[1]) == pytest.approx(0.5)
    # d/dH_i = -beta / 2 (the mean over two samples)
    assert float(entropy.grad[0]) == pytest.approx(-beta / 2.0)
    assert float(entropy.grad[1]) == pytest.approx(-beta / 2.0)


def test_entropy_and_temperature_decay_are_linear_and_floor():
    assert entropy_coefficient(0.01, epoch=0, max_epochs=10, decay="linear") == pytest.approx(0.01)
    assert entropy_coefficient(0.01, epoch=9, max_epochs=10, decay="linear") == pytest.approx(0.0)
    assert entropy_coefficient(0.01, epoch=5, max_epochs=10, decay="linear") < 0.01
    assert entropy_coefficient(0.01, epoch=5, max_epochs=10, decay="none") == pytest.approx(0.01)
    assert sampling_temperature(1.0, epoch=0, max_epochs=10, decay="none") == pytest.approx(1.0)
    assert sampling_temperature(1.0, epoch=9, max_epochs=10, decay="linear") == pytest.approx(0.5)
    with pytest.raises(ValueError, match="unknown entropy_decay"):
        entropy_coefficient(0.01, epoch=0, max_epochs=2, decay="cosine")


# ---------------------------------------------------------------------------
# 2. Freeze guard
# ---------------------------------------------------------------------------


@requires_checkpoint
def test_the_freeze_guard_detects_a_moved_pretrained_tensor():
    from cleaning.decision.models.rrnco.loader import load_policy
    from cleaning.decision.training.policy_gradient import FrozenGuard, FrozenParameterError

    policy, report = load_policy()
    guard = FrozenGuard(policy)
    assert guard.parameter_count == report.pretrained_parameters == 3379495
    assert guard.assert_unchanged(policy, where="at load") == 0.0

    name, parameter = next(
        (name, value)
        for name, value in policy.named_parameters()
        if not name.startswith("adapter.")
    )
    with torch.no_grad():
        parameter.add_(1e-7)
    with pytest.raises(FrozenParameterError, match="freeze is broken"):
        guard.assert_unchanged(policy, where="after a bad step")
    with torch.no_grad():
        parameter.sub_(1e-7)
    assert guard.assert_unchanged(policy, where="after restoring") == 0.0
    assert guard.pretrained_gradient_norm(policy) == 0.0


@requires_checkpoint
def test_a_pretrained_gradient_is_a_hard_error():
    from cleaning.decision.models.rrnco.loader import load_policy
    from cleaning.decision.training.policy_gradient import FrozenGuard, FrozenParameterError

    policy, _ = load_policy()
    guard = FrozenGuard(policy)
    victim = policy.pretrained_parameters()[0]
    victim.grad = torch.ones_like(victim)
    try:
        with pytest.raises(FrozenParameterError, match="received gradient"):
            guard.pretrained_gradient_norm(policy)
    finally:
        victim.grad = None


# ---------------------------------------------------------------------------
# 3. Adapter-only optimiser
# ---------------------------------------------------------------------------


@requires_checkpoint
def test_the_optimiser_holds_exactly_the_declared_adapter():
    from cleaning.decision.models.rrnco.loader import load_policy
    from cleaning.decision.training.policy_gradient import (
        ADAPTER_PARAMETER_COUNT,
        AdamWSettings,
        adapter_optimizer,
    )

    policy, _ = load_policy()
    optimizer = adapter_optimizer(policy, AdamWSettings())
    parameters = [
        parameter for group in optimizer.param_groups for parameter in group["params"]
    ]
    assert len(parameters) == len(policy.adapter_parameters())
    assert sum(parameter.numel() for parameter in parameters) == ADAPTER_PARAMETER_COUNT
    assert all(parameter.requires_grad for parameter in parameters)


# ---------------------------------------------------------------------------
# 4. Checkpoint round trip and base-checkpoint binding
# ---------------------------------------------------------------------------


@requires_checkpoint
def test_an_adapter_checkpoint_round_trips_and_binds_its_base(tmp_path):
    from cleaning.decision.models.rrnco.checkpoint_loader import CHECKPOINT_SHA256
    from cleaning.decision.models.rrnco.loader import load_policy
    from cleaning.decision.training.checkpoint import (
        CheckpointCompatibilityError,
        CheckpointMetadata,
        adapter_hash,
        load_adapter_checkpoint,
        save_adapter_checkpoint,
    )

    policy, report = load_policy()
    before = adapter_hash(policy)
    with torch.no_grad():
        policy.adapter.cost_weight.add_(0.5)
    trained = adapter_hash(policy)
    assert trained != before

    metadata = CheckpointMetadata(
        base_checkpoint_sha256=CHECKPOINT_SHA256,
        model_config=report.as_dict(),
        training_config={"learning_rate": 1e-4},
        epoch=7,
        random_seed=0,
        dataset_manifest_hash="deadbeef",
        code_version="test",
        validation_metrics={"mean_total_s": 1.0},
    )
    path = save_adapter_checkpoint(tmp_path / "adapter.ckpt", policy, metadata=metadata)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert set(payload["adapter_state_dict"]) == {
        name for name in policy.state_dict() if name.startswith("adapter.")
    }
    assert payload["metadata"]["epoch"] == 7
    assert payload["metadata"]["base_checkpoint_sha256"] == CHECKPOINT_SHA256

    # A fresh policy loads the trained adapter exactly.
    fresh, fresh_report = load_policy()
    assert adapter_hash(fresh) != trained
    restored = load_adapter_checkpoint(path, fresh)
    assert restored.epoch == 7
    assert adapter_hash(fresh) == trained

    # A checkpoint trained against another base is refused, not half-applied.
    with pytest.raises(CheckpointCompatibilityError, match="pins"):
        load_adapter_checkpoint(
            path, fresh, expected_base_sha256="0" * 64
        )


@requires_checkpoint
def test_a_checkpoint_with_a_foreign_adapter_key_is_refused(tmp_path):
    from cleaning.decision.models.rrnco.loader import load_policy
    from cleaning.decision.training.checkpoint import (
        CheckpointCompatibilityError,
        CheckpointMetadata,
        load_adapter_checkpoint,
        save_adapter_checkpoint,
    )

    policy, report = load_policy()
    metadata = CheckpointMetadata(
        base_checkpoint_sha256=report.checkpoint_sha256,
        model_config=report.as_dict(),
        training_config={},
        epoch=0,
        random_seed=0,
        dataset_manifest_hash="",
        code_version="test",
        validation_metrics={},
    )
    path = save_adapter_checkpoint(tmp_path / "adapter.ckpt", policy, metadata=metadata)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["adapter_state_dict"]["adapter.mystery"] = torch.zeros(3)
    torch.save(payload, path)
    with pytest.raises(CheckpointCompatibilityError, match="keys do not match"):
        load_adapter_checkpoint(path, policy)


# ---------------------------------------------------------------------------
# 5. Group split
# ---------------------------------------------------------------------------


def _synthetic_corpus(tmp_path, groups):
    """Write a manifest-only corpus: the split test needs no geometry."""

    instances = []
    for instance_id, empty in groups:
        name = instance_id.replace("/", "__")
        (tmp_path / f"{name}.json").write_text("{}", encoding="utf-8")
        (tmp_path / f"{name}.npz").write_bytes(b"")
        instances.append(
            {
                "instance_id": instance_id,
                "split": instance_id.split("/")[0],
                "json": f"{name}.json",
                "npz": f"{name}.npz",
                "mask_sha256": "0" * 64,
                "json_sha256": _hash(tmp_path / f"{name}.json"),
                "npz_sha256": _hash(tmp_path / f"{name}.npz"),
                "targets": 0 if empty else 1,
                "plans": 0 if empty else 1,
                "units": 0 if empty else 10,
                "empty": empty,
                "seconds": 0.0,
            }
        )
    import json

    (tmp_path / "MANIFEST.json").write_text(
        json.dumps({"instances": instances}, indent=2), encoding="utf-8"
    )
    return tmp_path


def _hash(path):
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_split_never_puts_one_scene_group_on_two_sides(tmp_path):
    import json

    from cleaning.decision.training.dataset import TaskSetCorpus
    from cleaning.decision.training.group_split import build_split

    # Two groups straddle the val/test directory names; a group contains 30
    # instances, so a naive 70/15/15 by instance would cut through it.
    membership = {}
    for index in range(20):
        membership[f"val/{index:03d}"] = "gA" if index < 10 else "gB"
    for index in range(20):
        membership[f"test/{index:03d}"] = "gA" if index < 20 else "gB"
    for index in range(20):
        membership[f"val/{100 + index:03d}"] = "gC"
    membership["val/999"] = "gD"
    membership["val/998"] = "gE"
    membership["test/997"] = "gE"

    corpus = _synthetic_corpus(
        tmp_path, [(instance_id, False) for instance_id in membership]
    )
    groups_path = tmp_path / "scene_groups.json"
    groups_path.write_text(json.dumps({"groups": membership}), encoding="utf-8")

    loaded = TaskSetCorpus(corpus, verify_hashes=True)
    split = build_split(loaded, scene_groups_path=groups_path, seed=0)

    assert set(split.assignment) == set(membership)
    sides = {}
    for instance_id, side in split.assignment.items():
        sides.setdefault(membership[instance_id], set()).add(side)
    for group_id, group_sides in sides.items():
        assert len(group_sides) == 1, f"group {group_id} leaked across {group_sides}"
    # The 30-instance group is not split, even though it crosses val/test.
    assert len(sides["gA"]) == 1 and len(sides["gE"]) == 1
    assert sum(entry["instances"] for entry in split.counts.values()) == len(membership)


def test_empty_instances_are_evaluation_only_and_never_split(tmp_path):
    import json

    from cleaning.decision.training.dataset import TaskSetCorpus
    from cleaning.decision.training.group_split import build_split

    membership = {}
    rows = []
    for index in range(10):
        instance_id = f"val/{index:03d}"
        membership[instance_id] = f"g{index}"
        rows.append((instance_id, False))
    for index in range(4):
        instance_id = f"test/{900 + index:03d}"
        membership[instance_id] = f"empty{index}"
        rows.append((instance_id, True))

    corpus = _synthetic_corpus(tmp_path, rows)
    groups_path = tmp_path / "scene_groups.json"
    groups_path.write_text(json.dumps({"groups": membership}), encoding="utf-8")
    split = build_split(TaskSetCorpus(corpus), scene_groups_path=groups_path, seed=0)

    assert split.evaluation_only == sorted(
        f"test/{900 + index:03d}" for index in range(4)
    )
    assert set(split.assignment) == {f"val/{index:03d}" for index in range(10)}


def test_a_corpus_hash_mismatch_is_refused(tmp_path):
    from cleaning.decision.training.dataset import CorpusError, TaskSetCorpus

    corpus = _synthetic_corpus(tmp_path, [("val/001", False)])
    (tmp_path / "val__001.json").write_text("{\"tampered\": true}", encoding="utf-8")
    with pytest.raises(CorpusError, match="hash differs"):
        TaskSetCorpus(corpus, verify_hashes=True)


# ---------------------------------------------------------------------------
# 6. The reference cost is computed once
# ---------------------------------------------------------------------------


def test_the_reference_cost_is_solved_once_per_problem():
    problem = _problem()
    cache = ReferenceCostCache()
    first = cache.get("toy", problem)
    assert first > 0.0
    assert "toy" in cache and len(cache) == 1
    second = cache.get("toy", problem)
    assert second == first
    assert len(cache) == 1


# ---------------------------------------------------------------------------
# The trained adapter must be attachable at inference, not just inspectable
# ---------------------------------------------------------------------------


def _cli_adapter(tmp_path):
    """A tiny adapter checkpoint whose base sha256 matches the pinned one."""

    import torch

    from cleaning.decision.models.rrnco.loader import load_policy
    from cleaning.decision.training.checkpoint import (
        CheckpointMetadata,
        adapter_state_dict,
        save_adapter_checkpoint,
    )

    policy, report = load_policy()
    metadata = CheckpointMetadata(
        base_checkpoint_sha256=report.checkpoint_sha256,
        model_config={"embed_dim": 128},
        training_config={"learning_rate": 1e-4},
        epoch=3,
        random_seed=0,
        dataset_manifest_hash="test-manifest",
        code_version="test",
        validation_metrics={"mean_total_s": 1.0},
    )
    path = tmp_path / "adapter.ckpt"
    save_adapter_checkpoint(path, policy, metadata=metadata)
    return path


def test_cli_attaches_a_matching_adapter(tmp_path):
    from main import main as cli

    adapter = _cli_adapter(tmp_path)
    task = tmp_path / "task.json"
    route = tmp_path / "route.json"
    assert cli(
        [
            "represent",
            "--input",
            str(REPO_ROOT / "tests" / "fixtures" / "golden_00c1387" / "masks" / "val/001-20260526.png"),
            "--output",
            str(task),
        ]
    ) == 0
    assert cli(
        ["plan", "--input", str(task), "--output", str(route), "--adapter", str(adapter)]
    ) == 0
    import json

    payload = json.loads(route.read_text(encoding="utf-8"))
    audit = payload["decision"]["metadata"]["decision_audit"]
    assert audit["adapter"]["epoch"] == 3
    assert audit["adapter"]["base_checkpoint_sha256"] == (
        "0775f27aeb2abfb80ca19cd6365ce887fb71c2f925da247988f171b1fcff1cd3"
    )
    assert audit["optimality_proven"] is False


def test_cli_refuses_an_adapter_whose_base_differs(tmp_path):
    import torch

    from cleaning.decision.training.checkpoint import CheckpointCompatibilityError

    adapter = _cli_adapter(tmp_path)
    payload = torch.load(adapter, map_location="cpu", weights_only=False)
    payload["metadata"]["base_checkpoint_sha256"] = "0" * 64
    torch.save(payload, adapter)
    from main import _decision_model

    with pytest.raises(CheckpointCompatibilityError, match="cannot be attached"):
        _decision_model("rrnco", adapter=adapter)
    # And a baseline has no adapter surface at all.
    with pytest.raises(ValueError, match="only applies to the rrnco model"):
        _decision_model("joint_cost", adapter=adapter)
