"""CLI end-to-end: a real mask through ``represent`` then ``plan``.

The mask is the repository's own ``data/mask_64B/val/001-20260526.png``, so the
test exercises the real pipeline rather than a synthetic square. The only
assertion about quality is the decision's own verdict: ``legal`` must be true,
which means structure, coverage and route feasibility all hold at once.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
MASK = REPO_ROOT / "data" / "mask_64B" / "val" / "001-20260526.png"


def _run(args, tmp_path):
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


def test_help_lists_only_the_two_commands():
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "main.py"), "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "represent" in result.stdout and "plan" in result.stdout
    assert "runner" not in result.stdout.lower()
    assert "--input" in result.stdout or "represent" in result.stdout


def test_represent_then_plan_is_legal(tmp_path):
    if not MASK.is_file():
        pytest.skip(f"dataset mask not available: {MASK}")
    task_json = tmp_path / "task" / "scene.json"
    route_json = tmp_path / "route" / "scene.json"

    represent = _run(
        ["represent", "--input", str(MASK), "--output", str(task_json)], tmp_path
    )
    assert represent["targets"] > 0
    assert represent["plans"] >= represent["targets"]
    assert represent["motion_units"] > represent["plans"]
    assert task_json.is_file()
    assert task_json.with_suffix(".npz").is_file()

    payload = json.loads(task_json.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "candidate-task-set/2.0"
    assert payload["geometry_archive"] == "scene.npz"
    first_target = payload["targets"][0]
    assert "motion_plans" in first_target
    first_plan = first_target["motion_plans"][0]
    assert "motion_units" in first_plan
    assert first_plan["execution_role"] in {"required", "alternative"}
    if len(first_target["motion_plans"]) > 1:
        assert first_plan["alternative_group_id"] is not None

    plan = _run(
        [
            "plan",
            "--input",
            str(task_json),
            "--output",
            str(route_json),
            "--model",
            "declared_geometry",
        ],
        tmp_path,
    )
    assert plan["legal"] is True, plan
    assert plan["selected_plans"] > 0
    assert plan["selected_units"] >= plan["selected_plans"]
    assert route_json.is_file()

    route = json.loads(route_json.read_text(encoding="utf-8"))
    assert route["schema_version"] == "cleaning-trajectory/1.0"
    assert route["execution_order"] == [item["unit_id"] for item in route["routes"]]
    assert route["decision"]["legal"] is True
    assert len(route["routes"]) == plan["selected_units"]
    assert len(route["transitions"]) == max(0, len(route["routes"]) - 1)
    assert route["decision"]["cost_breakdown"]["total_s"] >= 0.0

    # Finite numbers only: reload strictly and re-serialize without NaN.
    text = route_json.read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    json.dumps(route, allow_nan=False)


def test_plan_accepts_an_initial_pose(tmp_path):
    if not MASK.is_file():
        pytest.skip(f"dataset mask not available: {MASK}")
    task_json = tmp_path / "scene.json"
    route_json = tmp_path / "route.json"
    _run(["represent", "--input", str(MASK), "--output", str(task_json)], tmp_path)
    summary = _run(
        [
            "plan",
            "--input",
            str(task_json),
            "--output",
            str(route_json),
            "--initial-pose",
            "0",
            "0",
            "0",
        ],
        tmp_path,
    )
    assert summary["legal"] is True, summary
    route = json.loads(route_json.read_text(encoding="utf-8"))
    assert route["initial_leg"] is not None
    assert route["initial_leg"]["first_unit_id"] == route["execution_order"][0]
    assert route["decision"]["cost_breakdown"]["initial_transition_s"] >= 0.0


def test_plan_does_not_regenerate_the_task_set(tmp_path):
    if not MASK.is_file():
        pytest.skip(f"dataset mask not available: {MASK}")
    task_json = tmp_path / "scene.json"
    _run(["represent", "--input", str(MASK), "--output", str(task_json)], tmp_path)
    before_json = task_json.read_bytes()
    before_npz = task_json.with_suffix(".npz").read_bytes()
    _run(
        [
            "plan",
            "--input",
            str(task_json),
            "--output",
            str(tmp_path / "route.json"),
            "--model",
            "declared_geometry",
        ],
        tmp_path,
    )
    assert task_json.read_bytes() == before_json
    assert task_json.with_suffix(".npz").read_bytes() == before_npz


def test_plan_reports_a_missing_archive(tmp_path):
    if not MASK.is_file():
        pytest.skip(f"dataset mask not available: {MASK}")
    task_json = tmp_path / "scene.json"
    _run(["represent", "--input", str(MASK), "--output", str(task_json)], tmp_path)
    task_json.with_suffix(".npz").unlink()
    result = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "main.py"),
            "plan",
            "--input",
            str(task_json),
            "--output",
            str(tmp_path / "route.json"),
            "--model",
            "declared_geometry",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "geometry archive not found" in (result.stderr + result.stdout)


def test_the_default_model_is_the_joint_neural_decision_model(tmp_path):
    """An omitted ``--model`` must run the neural model, not a baseline.

    The default is asserted through its provenance record rather than through
    timing: ``decision.model_id`` is written by whichever model answered, so it
    is the one fact that cannot be mistaken for another model's output.
    """

    if not MASK.is_file():
        pytest.skip(f"dataset mask not available: {MASK}")
    checkpoint = REPO_ROOT / "checkpoints" / "ATSP" / "epoch_199.ckpt"
    if not checkpoint.is_file():
        pytest.skip("pinned RRNCO checkpoint is absent; the default model cannot load")
    task_json = tmp_path / "scene.json"
    route_json = tmp_path / "route.json"
    _run(["represent", "--input", str(MASK), "--output", str(task_json)], tmp_path)
    summary = _run(
        ["plan", "--input", str(task_json), "--output", str(route_json)], tmp_path
    )
    assert summary["legal"] is True, summary
    route = json.loads(route_json.read_text(encoding="utf-8"))
    assert route["decision_model"] == "rrnco/joint-decoder/1"
    audit = route["decision"]["metadata"]["decision_audit"]
    assert audit["optimality_proven"] is False
    assert len(audit["checkpoint"]["sha256"]) == 64


def test_missing_checkpoint_is_an_error_not_a_fallback(tmp_path):
    """The default model must refuse, never quietly answer as a baseline."""

    task_json = tmp_path / "scene.json"
    represent_mask = MASK if MASK.is_file() else None
    if represent_mask is None:
        pytest.skip(f"dataset mask not available: {MASK}")
    _run(["represent", "--input", str(represent_mask), "--output", str(task_json)], tmp_path)
    from cleaning.decision.models.rrnco.model import RrncoDecisionModel

    with pytest.raises(FileNotFoundError, match="checkpoint not found"):
        RrncoDecisionModel(checkpoint_root=tmp_path / "no-checkpoint-here")
