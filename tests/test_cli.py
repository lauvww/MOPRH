"""CLI end-to-end chain: represent -> plan -> plan with trained adapter."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
MASK = REPO_ROOT / "data" / "mask_64B" / "val" / "200-20260826.png"


def _run(args):
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "main.py"), *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"command failed: {' '.join(args)}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    payload = [line for line in result.stdout.strip().splitlines() if line.startswith("{")]
    assert payload, f"no JSON summary on stdout: {result.stdout!r}"
    return json.loads(payload[-1])


def _adapter(tmp_path):
    from cleaning.decision.models.rrnco.loader import load_policy
    from cleaning.decision.training.checkpoint import CheckpointMetadata, save_adapter_checkpoint

    policy, report = load_policy()
    metadata = CheckpointMetadata(
        base_checkpoint_sha256=report.checkpoint_sha256,
        model_config=report.as_dict(),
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


def test_represent_plan_and_adapter_plan_chain(tmp_path):
    if not MASK.is_file():
        pytest.skip(f"dataset mask not available: {MASK}")
    task_json = tmp_path / "scene.json"
    route_json = tmp_path / "route.json"
    adapter_json = tmp_path / "route_adapter.json"

    represent = _run(["represent", "--input", str(MASK), "--output", str(task_json)])
    assert represent["targets"] > 0
    assert represent["plans"] >= represent["targets"]
    assert represent["motion_units"] > represent["plans"]
    assert task_json.with_suffix(".npz").is_file()
    payload = json.loads(task_json.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "candidate-task-set/2.1"
    assert "planning_domain" in payload

    before_json = task_json.read_bytes()
    before_npz = task_json.with_suffix(".npz").read_bytes()
    plan = _run(
        ["plan", "--input", str(task_json), "--output", str(route_json), "--initial-pose", "0", "0", "0"]
    )
    assert plan["legal"] is True, plan
    assert plan["selected_plans"] > 0
    assert plan["selected_units"] >= plan["selected_plans"]
    assert task_json.read_bytes() == before_json
    assert task_json.with_suffix(".npz").read_bytes() == before_npz
    route = json.loads(route_json.read_text(encoding="utf-8"))
    assert route["schema_version"] == "cleaning-trajectory/1.0"
    assert route["decision_model"] == "rrnco/joint-motion-policy/1"
    assert route["execution_order"] == [item["unit_id"] for item in route["routes"]]
    assert route["initial_leg"] is not None
    audit = route["decision"]["metadata"]["decision_audit"]
    assert audit["optimality_proven"] is False
    assert len(audit["checkpoint"]["sha256"]) == 64
    assert "NaN" not in route_json.read_text(encoding="utf-8")

    # The same chain with an adapter checkpoint stays legal and records it.
    adapter = _adapter(tmp_path)
    adapted = _run(
        ["plan", "--input", str(task_json), "--output", str(adapter_json), "--adapter", str(adapter)]
    )
    assert adapted["legal"] is True
    adapted_route = json.loads(adapter_json.read_text(encoding="utf-8"))
    adapted_audit = adapted_route["decision"]["metadata"]["decision_audit"]
    assert adapted_audit["adapter"]["epoch"] == 3
    assert adapted_audit["adapter"]["base_checkpoint_sha256"] == (
        "0775f27aeb2abfb80ca19cd6365ce887fb71c2f925da247988f171b1fcff1cd3"
    )

    # A foreign base is refused rather than silently attached.
    forged = tmp_path / "forged.ckpt"
    blob = torch.load(adapter, map_location="cpu", weights_only=False)
    blob["metadata"]["base_checkpoint_sha256"] = "0" * 64
    torch.save(blob, forged)
    from main import _decision_model
    from cleaning.decision.training.checkpoint import CheckpointCompatibilityError

    with pytest.raises(CheckpointCompatibilityError, match="cannot be attached"):
        _decision_model("rrnco", adapter=forged)


def test_evaluate_test_output_dir_config_construction_is_valid(tmp_path):
    """F16: the --evaluate-test --output-dir config construction must not raise."""
    from cleaning.decision.training.trainer import TrainingConfig, load_training_config

    config = load_training_config(REPO_ROOT / "configs" / "training.yaml")
    rebuilt = type(config)(**{**config.as_dict(), "output_dir": str(tmp_path / "out")})
    assert isinstance(rebuilt, TrainingConfig)
    assert rebuilt.output_dir == str(tmp_path / "out")
    # The fixed term in main.py keeps the ** unpacking.
    source = (REPO_ROOT / "main.py").read_text(encoding="utf-8")
    assert "type(config)({**config.as_dict()" not in source


def test_empty_mask_represent_then_plan_succeeds(tmp_path):
    """F22: a legal zero-target task represents and plans without error."""
    import numpy as np
    from PIL import Image

    mask_path = tmp_path / "empty.png"
    Image.fromarray(np.zeros((64, 64), dtype=np.uint8)).save(mask_path)
    task_json = tmp_path / "empty_task.json"
    route_json = tmp_path / "empty_route.json"
    represented = _run(["represent", "--input", str(mask_path), "--output", str(task_json)])
    assert represented["targets"] == 0
    planned = _run(["plan", "--input", str(task_json), "--output", str(route_json)])
    assert planned["legal"] is True
    assert planned["selected_units"] == 0
    payload = json.loads(route_json.read_text(encoding="utf-8"))
    assert payload["routes"] == []
    assert payload["execution_order"] == []
