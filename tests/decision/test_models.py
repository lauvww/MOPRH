"""Decision model boundary: checkpoint verification and the single joint policy.

The old declared-order baseline is gone; what remains here is the pinned
checkpoint's verification and the joint policy's refusal to answer without it.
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
from cleaning.decision.cost_model import ExecutionCostModel
from cleaning.decision.problem_builder import build_decision_problem
from cleaning.decision.validator import validate_decision

MODEL = ExecutionCostModel(50.0, 120.0, 0.4, 0.25, 0.2, 30.0)
REPO_ROOT = Path(__file__).resolve().parents[2]


def _plan(plan_id, *, fraction, order, coverage_mask, origin=(0, 0), required=False):
    unit = MotionUnit(
        unit_id=f"{plan_id}:pass:000:forward",
        target_id="target-A",
        plan_id=plan_id,
        primitive_type="area",
        geometry={"path_polylines": [[[0, 0], [3, 0]]], "coverage_origin_xy": list(origin)},
        entry_pose=Pose(order, 0, 0),
        exit_pose=Pose(order + 3, 0, 0),
        coverage_geometry=coverage_geometry(coverage_mask, origin),
        raw_descriptors={
            "sweep_length_px": 3.0,
            "transfer_length_px": 0.0,
            "turn_count": 0,
            "contact_switch_count": 1,
            "target_coverage_fraction": fraction,
        },
        geometry_unit_id=f"{plan_id}:pass:000",
        alternative_group_id=f"{plan_id}:direction",
    )
    reverse = MotionUnit(
        unit_id=f"{plan_id}:pass:000:reverse",
        target_id="target-A",
        plan_id=plan_id,
        primitive_type="area",
        geometry={"path_polylines": [[[3, 0], [0, 0]]], "coverage_origin_xy": list(origin)},
        entry_pose=Pose(order + 3, 0, 0),
        exit_pose=Pose(order, 0, 0),
        coverage_geometry=coverage_geometry(coverage_mask, origin),
        raw_descriptors={
            "sweep_length_px": 3.0,
            "transfer_length_px": 0.0,
            "turn_count": 0,
            "contact_switch_count": 1,
            "target_coverage_fraction": fraction,
        },
        variant_id="reverse",
        geometry_unit_id=f"{plan_id}:pass:000",
        alternative_group_id=f"{plan_id}:direction",
    )
    design = MotionPlan(
        plan_id=plan_id,
        target_id="target-A",
        primitive_type="area",
        motion_units=[unit, reverse],
        execution_role=(
            ExecutionRole.REQUIRED.value if required else ExecutionRole.ALTERNATIVE.value
        ),
        alternative_group_id=None if required else "target-A:plan",
        coverage_geometry=coverage_geometry(coverage_mask, origin),
    )
    design.raw_descriptors["target_coverage_fraction"] = fraction
    return design


def _task_set(plans):
    mask = np.ones((4, 4), dtype=bool)
    return CandidateTaskSet(
        schema_version="candidate-task-set/2.1",
        task_id="task-A",
        coordinate_frame="image_pixels",
        tool_profile={"deployment_mm_per_px": 0.2},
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


def test_rrnco_loads_the_pinned_checkpoint_exactly():
    """Every pretrained tensor is loaded: no missing key, no unexpected key."""

    from cleaning.decision.models.rrnco.loader import load_policy

    checkpoint = REPO_ROOT / "checkpoints" / "ATSP" / "epoch_199.ckpt"
    if not checkpoint.is_file():
        pytest.skip("pinned RRNCO checkpoint is not present in this working copy")
    policy, report = load_policy()
    assert report.checkpoint_tensors == 468
    assert report.loaded_tensors == 468
    assert report.missing_keys == 0
    assert report.unexpected_keys == 0
    assert report.pretrained_parameters == 3379495
    assert report.checkpoint_sha256 == "0775f27aeb2abfb80ca19cd6365ce887fb71c2f925da247988f171b1fcff1cd3"
    # The adapter is new and separately accounted; it is never claimed to come
    # from the checkpoint.
    assert report.adapter_parameters > 0
    assert {name for name, p in policy.named_parameters() if p.requires_grad} == {
        name for name, _ in policy.named_parameters() if name.startswith("adapter.")
    }


def test_rrnco_solves_a_real_micro_task():
    """The joint policy answers a real domain task with a legal decision."""

    from cleaning.decision.models.rrnco.model import RrncoDecisionModel
    from tests.helpers_micro import micro_target_mask, micro_task_set

    task_set, problem = micro_task_set({"A": micro_target_mask("disc")})
    result = RrncoDecisionModel().solve(problem)
    from cleaning.decision.problem_builder import materialize_decision_problem

    final_problem = materialize_decision_problem(problem, result)
    validate_decision(final_problem, result)
    assert result.legal, result.failure_reasons
    assert result.motion_programs
    assert result.metadata["decision_audit"]["optimality_proven"] is False
    assert len(result.metadata["decision_audit"]["checkpoint"]["sha256"]) == 64


def test_rrnco_reports_missing_checkpoint_instead_of_falling_back(tmp_path):
    from cleaning.decision.models.rrnco.model import RrncoDecisionModel

    with pytest.raises(FileNotFoundError, match="checkpoint not found"):
        RrncoDecisionModel(checkpoint_root=tmp_path)


def test_rrnco_rejects_a_checkpoint_with_a_foreign_tensor():
    """A partial or padded weight mapping is an error, never a silent load."""

    from cleaning.decision.models.rrnco.loader import CheckpointLoadError, load_policy
    from cleaning.decision.models.rrnco.weights import load_verified_tensors

    checkpoint = REPO_ROOT / "checkpoints" / "ATSP" / "epoch_199.ckpt"
    if not checkpoint.is_file():
        pytest.skip("pinned RRNCO checkpoint is not present in this working copy")
    tensors, metadata = load_verified_tensors()
    padded = dict(tensors)
    padded["policy.encoder.not_a_real_layer.weight"] = tensors[
        "policy.encoder.init_embedding.init_embed.weight"
    ]
    with pytest.raises(CheckpointLoadError, match="missing|unexpected"):
        load_policy(metadata=metadata, tensors=padded)


def test_checkpoint_metadata_is_verified_against_the_manifest():
    from cleaning.decision.models.rrnco.checkpoint_loader import (
        CHECKPOINT_SHA256,
        load_checkpoint_metadata,
    )

    checkpoint = REPO_ROOT / "checkpoints" / "ATSP" / "epoch_199.ckpt"
    if not checkpoint.is_file():
        pytest.skip("pinned RRNCO checkpoint is not present in this working copy")
    metadata = load_checkpoint_metadata()
    assert metadata.sha256 == CHECKPOINT_SHA256
    assert metadata.byte_size == int(metadata.manifest["bytes"])
    assert metadata.manifest["sha256"] == CHECKPOINT_SHA256


def test_checkpoint_mismatch_is_an_error(tmp_path):
    from cleaning.decision.models.rrnco.checkpoint_loader import load_checkpoint_metadata

    (tmp_path / "checkpoints" / "ATSP").mkdir(parents=True)
    (tmp_path / "checkpoints" / "MANIFEST.json").write_text(
        '{"sha256": "deadbeef", "bytes": 4}', encoding="utf-8"
    )
    (tmp_path / "checkpoints" / "ATSP" / "epoch_199.ckpt").write_bytes(b"nope")
    with pytest.raises(ValueError, match="disagrees with the pinned"):
        load_checkpoint_metadata(tmp_path)


def test_missing_checkpoint_is_an_error(tmp_path):
    from cleaning.decision.models.rrnco.checkpoint_loader import load_checkpoint_metadata

    with pytest.raises(FileNotFoundError, match="checkpoint not found"):
        load_checkpoint_metadata(tmp_path)
