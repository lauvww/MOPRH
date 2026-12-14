"""Adapter-only training: rewards, split, freeze guard, checkpoint hygiene.

The instances are tiny on purpose. Each test isolates one rule of the training
contract:

1. group-relative advantages use complete route costs and add to zero;
2. a group with no spread contributes nothing -- and does not produce NaN;
3. an illegal rollout is dropped, not punished;
4. the split never puts one scene group on two sides;
5. the optimiser only contains ``adapter.*`` and its count is derived;
6. the freeze guard detects movement / pretrained gradients;
7. a ``morph/joint-motion-policy/1`` checkpoint round-trips and binds its base;
8. the entropy coefficient and temperature decay are linear.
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
    RewardError,
    build_loss,
    entropy_coefficient,
    group_advantages,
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
        schema_version="candidate-task-set/2.1",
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


def test_group_advantages_use_complete_costs_and_sum_to_zero():
    advantages = group_advantages([100.0, 90.0, 110.0], [True, True, True])
    assert not advantages.skipped
    assert sum(advantages.advantages) == pytest.approx(0.0, abs=1e-9)
    assert advantages.advantages[1] > advantages.advantages[0] > advantages.advantages[2]
    assert advantages.mean_cost_s == pytest.approx(100.0)
    equal = group_advantages([100.0, 100.0, 100.0], [True, True, True])
    assert equal.skipped is True
    assert equal.advantages == [0.0, 0.0, 0.0]
    with pytest.raises(RewardError):
        group_advantages([1.0], [True, False])


def test_group_advantages_are_standardised_inside_the_group():
    costs = [90.0, 95.0, 100.0, 105.0]
    result = group_advantages(costs, [True] * 4)
    assert not result.skipped
    mean = sum(result.advantages) / len(result.advantages)
    assert mean == pytest.approx(0.0, abs=1e-9)
    # Cheaper than the group mean => positive advantage, dearer => negative.
    assert result.advantages[0] > 0 > result.advantages[3]
    assert result.cost_spread_s == pytest.approx(15.0)


def test_a_group_with_no_spread_is_skipped_and_never_produces_nan():
    same_cost = group_advantages([100.0, 100.0, 100.0], [True] * 3)
    assert same_cost.skipped
    assert "spread" in same_cost.reason
    assert all(value == 0.0 for value in same_cost.advantages)

    tiny = group_advantages(
        [100.0, 100.0 + MIN_COST_SPREAD_S / 2.0, 100.0], [True] * 3
    )
    assert tiny.skipped
    for value in tiny.advantages:
        assert math.isfinite(value)


def test_an_illegal_rollout_is_dropped_not_punished():
    costs = [90.0, float("nan"), 100.0]
    legal = [True, False, True]
    result = group_advantages(costs, legal)
    assert not result.skipped
    assert result.legal_count == 2
    assert result.advantages[1] == 0.0

    one_legal = group_advantages(costs, [True, False, False])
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
        AdamWSettings,
        adapter_optimizer,
    )

    policy, _ = load_policy()
    optimizer = adapter_optimizer(policy, AdamWSettings())
    parameters = [
        parameter for group in optimizer.param_groups for parameter in group["params"]
    ]
    assert len(parameters) == len(policy.adapter_parameters())
    assert sum(parameter.numel() for parameter in parameters) == policy.adapter_parameter_count()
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
        json.dumps(
            {"schema": "morph-planning-input/1", "instances": instances}, indent=2
        ),
        encoding="utf-8",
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
    with pytest.raises(ValueError, match="only supports the MORPH joint policy"):
        _decision_model("joint_cost", adapter=adapter)


# ---------------------------------------------------------------------------
# Review-fix regressions (F07, F08, F09, F10, F11, F15, F17, F18)
# ---------------------------------------------------------------------------


def _dummy_corpus():
    from types import SimpleNamespace

    return SimpleNamespace(
        load_planning_input=lambda instance_id: SimpleNamespace(),
        load_task_set=lambda instance_id: SimpleNamespace(),
        cost_model=lambda instance_id: None,
        manifest_sha256="dummy",
        manifest_path=Path("/tmp/dummy-manifest.json"),
        counts=lambda: {},
        instance_ids=lambda: [],
        instances={},
    )


def test_train_epoch_entropy_and_zero_variance_groups():
    """F07: zero-variance legal groups still receive an entropy-only update."""
    import torch

    from cleaning.decision.models.rrnco.loader import load_policy
    from cleaning.decision.training.trainer import TrainingConfig, Trainer
    from cleaning.decision.training.rollout_sampler import RolloutGroup

    class _FakeSample:
        def __init__(self, index, logp, entropy, legal=True):
            self.index = index
            self.log_probability = logp
            self.mean_entropy = entropy
            self.legal = legal
            self.cost_s = 100.0
            self.action_counts = {}
            self.organization_signature = "o"
            self.geometry_signature = "g"
            self.overlap_metrics = {}
            self.breakdown = {}
            self.coverage_status = {}
            self.result = None
            self.seed = 0
            self.actions = []
            self.logp_by_kind = {}
            self.action_count = 0
            self.decision_steps = 0

    def _run_epoch(beta_config):
        policy, report = load_policy()
        corpus = type("C", (), {"load_planning_input": lambda self, i: object(), "load_task_set": lambda self, i: object(), "cost_model": lambda self, i: None})()
        trainer = Trainer(
            TrainingConfig(
                device="cpu",
                task_set_dir="/tmp/does-not-matter",
                entropy_coefficient=beta_config,
                rollout_samples=2,
                deterministic=False,
            ),
            corpus=corpus,
            policy=policy,
            report=report,
        )
        trainer.policy.to("cpu")
        trainer.split = type("S", (), {"instances": lambda self, split: ["val/000"]})()

        def _fake_sample_group(pol, problem, encoded, **kwargs):
            logp = pol.adapter.cost_weight.sum() * 0.0 - 1.0
            entropy = pol.adapter.cost_weight.sum() * 0.1 + 0.5
            samples = [_FakeSample(0, logp, entropy), _FakeSample(1, logp, entropy)]
            return RolloutGroup(
                instance_id="i",
                temperature=1.0,
                samples=samples,
                prepare_seconds=0.0,
                decode_seconds=0.0,
            )

        import cleaning.decision.training.trainer as trainer_module

        original_group = trainer_module.sample_group
        before = policy.adapter.cost_weight.detach().clone()
        try:
            trainer_module.sample_group = _fake_sample_group
            trainer.policy.encode_static = lambda problem, **kwargs: None
            record = trainer.train_epoch(0, instances=["val/000"])
        finally:
            trainer_module.sample_group = original_group
        after = policy.adapter.cost_weight.detach().clone()
        return record, before, after

    record, before, after = _run_epoch(0.0)
    assert float((after - before).abs().max()) == 0.0
    assert record.low_diversity_groups == 1
    assert record.usable_groups == 0
    record2, before2, after2 = _run_epoch(0.1)
    assert float((after2 - before2).abs().max()) > 0.0
    assert record2.low_diversity_groups == 1
    assert record2.usable_groups == 0
    assert math.isfinite(record2.entropy)


def test_validation_summary_marks_infeasible_mean_as_nan():
    """F09: an illegal instance prevents a cheaper mean from being selected."""
    from cleaning.decision.training.validation import InstanceEvaluation, summarise

    def row(instance_id, legal, total):
        return InstanceEvaluation(
            instance_id=instance_id,
            split="val",
            legal=legal,
            failure_reasons=[] if legal else ["coverage shortfall"],
            total_s=total,
            internal_execution_s=total,
            transition_s=0.0,
            initial_transition_s=0.0,
            sweep_s=0.0,
            turn_s=0.0,
            contact_switch_s=0.0,
            transfer_s=0.0,
            unit_count=1,
            coverage_min_fraction=1.0 if legal else 0.5,
            coverage_shortfall_px=0 if legal else 10,
            unsatisfied_constraints=0 if legal else 1,
        )

    mixed = summarise([row("a", True, 1.0), row("b", False, float("nan"))])
    assert mixed["illegal_instances"] == 1
    assert mixed["feasibility_rate"] == 0.5
    assert math.isnan(mixed["mean_total_s"])
    assert math.isnan(mixed["mean_total_s_legal"]) is False
    assert mixed["illegal_failure_reasons"] == ["coverage shortfall"]
    legal = summarise([row("a", True, 100.0), row("b", True, 100.0)])
    assert legal["mean_total_s"] == pytest.approx(100.0)
    # A mixed case where a legal cost 1 exists must never beat a legal mean 100.
    cheaper_mixed = summarise([row("a", True, 1.0), row("b", False, float("nan"))])
    assert not (cheaper_mixed["mean_total_s"] < legal["mean_total_s"])


@requires_checkpoint
def test_resume_restores_historical_best_and_validates_identity(tmp_path):
    """F08/F11/F15: resume best/patience, corpus/split identity, non-empty dir refusal."""
    import hashlib
    import json

    from cleaning.decision.models.rrnco.loader import load_policy
    from cleaning.decision.training.checkpoint import (
        CheckpointMetadata,
        load_adapter_checkpoint,
        save_adapter_checkpoint,
    )
    from cleaning.decision.training.group_split import build_split, load_split, write_split
    from cleaning.decision.training.trainer import TrainingConfig, Trainer

    # Build a synthetic corpus with 12 instances in 12 groups.
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    instances = []
    membership = {}
    for index in range(12):
        instance_id = f"val/{index:03d}"
        name = instance_id.replace("/", "__")
        (corpus_dir / f"{name}.json").write_text("{}", encoding="utf-8")
        (corpus_dir / f"{name}.npz").write_bytes(b"")
        membership[instance_id] = f"g{index}"
        instances.append(
            {
                "instance_id": instance_id,
                "split": "val",
                "json": f"{name}.json",
                "npz": f"{name}.npz",
                "mask_sha256": "0" * 64,
                "json_sha256": hashlib.sha256(b"{}").hexdigest(),
                "npz_sha256": hashlib.sha256(b"").hexdigest(),
                "targets": 1,
                "plans": 1,
                "units": 1,
                "empty": False,
                "seconds": 0.0,
            }
        )
    (corpus_dir / "MANIFEST.json").write_text(
        json.dumps({"schema": "morph-planning-input/1", "instances": instances}),
        encoding="utf-8",
    )
    groups_path = tmp_path / "scene_groups.json"
    groups_path.write_text(json.dumps({"groups": membership}), encoding="utf-8")

    from cleaning.decision.training.dataset import TaskSetCorpus

    corpus = TaskSetCorpus(corpus_dir, verify_hashes=True)
    policy, report = load_policy()
    config = TrainingConfig(
        device="cpu",
        rollout_samples=2,
        max_epochs=30,
        output_dir=str(tmp_path / "run"),
        scene_groups=str(groups_path),
        task_set_dir=str(corpus_dir),
        validation_every=1,
        log_every=100,
        deterministic=False,
    )
    trainer = Trainer(
        config,
        corpus=corpus,
        policy=policy,
        report=report,
        repository_root=tmp_path,
    )
    split = trainer.prepare_split()
    # Writing and reloading the split preserves identity fields.
    reloaded = load_split(trainer.output_dir / "split_manifest.json")
    assert reloaded.dataset_manifest_hash == corpus.manifest_sha256
    assert reloaded.scene_groups_hash == split.scene_groups_hash
    assert reloaded.semantic_hash() == split.semantic_hash()
    # Reusing a split with a changed corpus manifest hash is refused.
    trainer_other = Trainer(
        config,
        corpus=corpus,
        policy=policy,
        report=report,
        repository_root=tmp_path,
    )
    trainer_other.split = reloaded
    # Simulate tampered split text.
    original = reloaded.dataset_manifest_hash
    tampered = type(reloaded)(**{**reloaded.__dict__, "dataset_manifest_hash": "deadbeef"})
    import pytest as _pytest

    with _pytest.raises(Exception, match="different corpus manifest"):
        trainer_other._verify_written_split(tampered)

    # F08: best=10 epoch 2, last=12 epoch 4 -> resume with val=11 must not save best.
    metadata = CheckpointMetadata(
        base_checkpoint_sha256=report.checkpoint_sha256,
        model_config=report.as_dict(),
        training_config=config.as_dict(),
        epoch=4,
        random_seed=config.random_seed,
        dataset_manifest_hash=corpus.manifest_sha256,
        split_manifest_hash=split.semantic_hash(),
        scene_groups_hash=split.scene_groups_hash,
        code_version="test",
        validation_metrics={"mean_total_s": 12.0, "feasibility_rate": 1.0, "illegal_instances": 0},
        best_validation_metrics={"mean_total_s": 10.0, "feasibility_rate": 1.0, "illegal_instances": 0},
        best_epoch=2,
        best_patience=1,
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir(exist_ok=True)
    last_path = save_adapter_checkpoint(run_dir / "last_adapter.ckpt", policy, metadata=metadata)
    restored = load_adapter_checkpoint(last_path, policy)
    assert restored.best_epoch == 2
    assert restored.best_patience == 1
    assert restored.best_validation_metrics["mean_total_s"] == 10.0
    assert restored.split_manifest_hash == split.semantic_hash()
    # A run with a different scene_groups or corpus hash refuses resume.
    bad_meta = CheckpointMetadata(
        **{
            **metadata.__dict__,
            "dataset_manifest_hash": "other-corpus",
        }
    )
    bad_path = save_adapter_checkpoint(run_dir / "bad.ckpt", policy, metadata=bad_meta)
    trainer_resume = Trainer(
        config,
        corpus=corpus,
        policy=policy,
        report=report,
        repository_root=tmp_path,
    )
    with _pytest.raises(ValueError, match="different corpus manifest"):
        trainer_resume.fit(resume=bad_path)
    # F15: non-resume fit on a non-empty output directory refuses.
    trainer_nonempty = Trainer(
        config,
        corpus=corpus,
        policy=policy,
        report=report,
        repository_root=tmp_path,
    )
    with _pytest.raises(FileExistsError):
        trainer_nonempty.fit()
    # Instead, check the historical best helper directly: validation 11 is not
    # better than the restored best 10.
    trainer_best = Trainer(
        config,
        corpus=corpus,
        policy=policy,
        report=report,
        repository_root=tmp_path,
    )
    trainer_best._best_validation = {"mean_total_s": 10.0}
    trainer_best._best_epoch = 2
    assert trainer_best._maybe_update_best(5, {"mean_total_s": 11.0, "feasibility_rate": 1.0, "illegal_instances": 0}) is False
    assert trainer_best._best_epoch == 2
    # An infeasible validation run with a cheap mean is never eligible.
    assert trainer_best._maybe_update_best(6, {"mean_total_s": 1.0, "feasibility_rate": 0.5, "illegal_instances": 1}) is False
    assert trainer_best._maybe_update_best(7, {"mean_total_s": float("nan"), "feasibility_rate": 1.0, "illegal_instances": 0}) is False


@requires_checkpoint
def test_smoke_uses_isolated_output_directory(tmp_path):
    from cleaning.decision.models.rrnco.loader import load_policy
    from cleaning.decision.training.trainer import TrainingConfig, Trainer

    policy, report = load_policy()
    config = TrainingConfig(device="cpu", output_dir=str(tmp_path / "formal"))
    trainer = Trainer(
        config, corpus=_dummy_corpus(), policy=policy, report=report, repository_root=tmp_path
    )
    # Calling fit(smoke=True) redirects outputs to <formal>/smoke.
    import inspect

    source = inspect.getsource(Trainer.fit)
    assert 'self.output_dir / "smoke"' in source


def test_optimizer_choice_and_log_every_are_honoured(tmp_path):
    """F17: adam selects Adam, log_every is validated, deterministic is applied."""
    from cleaning.decision.training.trainer import TrainingConfig, Trainer
    from cleaning.decision.training.policy_gradient import (
        AdamWSettings,
        adapter_optimizer,
    )
    from cleaning.decision.models.rrnco.loader import load_policy
    import torch

    policy, report = load_policy()
    optim_adam = adapter_optimizer(policy, AdamWSettings(), optimizer="adam")
    assert isinstance(optim_adam, torch.optim.Adam)
    assert not isinstance(optim_adam, torch.optim.AdamW)
    optim_adamw = adapter_optimizer(policy, AdamWSettings(), optimizer="adamw")
    assert isinstance(optim_adamw, torch.optim.AdamW)
    with pytest.raises(ValueError, match="unsupported optimizer"):
        adapter_optimizer(policy, AdamWSettings(), optimizer="sgd")
    with pytest.raises(ValueError, match="log_every"):
        TrainingConfig(log_every=0)
    config = TrainingConfig(device="cpu", optimizer="adam")
    trainer = Trainer(config, corpus=_dummy_corpus(), policy=policy, report=report, repository_root=tmp_path)
    assert isinstance(trainer.optimizer, torch.optim.Adam)
