"""CandidateTaskSet JSON+NPZ round trip, including MotionPlan and units."""

from __future__ import annotations

import json

import numpy as np
import pytest

from cleaning.contracts.candidate_task_set import CandidateTaskSet, CoverageConstraint
from cleaning.contracts.cleaning_task import CleaningTaskRegion
from cleaning.contracts.enums import ExecutionRole
from cleaning.contracts.geometry import coverage_geometry
from cleaning.contracts.geometry_validity import GeometryValidity
from cleaning.contracts.motion_plan import MotionPlan
from cleaning.contracts.motion_unit import MotionUnit
from cleaning.contracts.pose import Pose
from cleaning.interfaces.candidate_task_set_io import (
    load_candidate_task_set,
    save_candidate_task_set,
)
from cleaning.representation.domain_builder import build_planning_domain


def _unit(plan_id, slot, variant, coverage_mask, origin=(8, 9)):
    forward = variant == "forward"
    points = [[0, 0], [1, 0]] if forward else [[1, 0], [0, 0]]
    return MotionUnit(
        unit_id=f"{plan_id}:pass:{slot:03d}:{variant}",
        target_id="target-A",
        plan_id=plan_id,
        primitive_type="area",
        geometry={"path_polylines": [points], "coverage_origin_xy": list(origin)},
        entry_pose=Pose(points[0][0] + origin[0], points[0][1] + origin[1], 0.0),
        exit_pose=Pose(points[-1][0] + origin[0], points[-1][1] + origin[1], 0.0),
        coverage_geometry=coverage_geometry(coverage_mask, origin),
        raw_descriptors={
            "sweep_length_px": 1.0,
            "transfer_length_px": 0.0,
            "turn_count": 0,
            "contact_switch_count": 1,
            "target_coverage_fraction": 0.5,
        },
        geometry_validity=GeometryValidity(True, []),
        variant_id=variant,
        geometry_unit_id=f"{plan_id}:pass:{slot:03d}",
        alternative_group_id=f"{plan_id}:direction",
    )


def _task_set():
    mask_a = np.array([[1, 0], [0, 0]], dtype=bool)
    mask_b = np.array([[0, 1], [1, 0]], dtype=bool)
    plans = []
    for index, (plan_name, mask) in enumerate((("000-skeleton", mask_a), ("001-lawnmower", mask_b))):
        plan_id = f"target-A:plan:{plan_name}"
        units = []
        for slot in range(2):
            units.append(_unit(plan_id, slot, "forward", mask))
            units.append(_unit(plan_id, slot, "reverse", mask))
        plans.append(
            MotionPlan(
                plan_id=plan_id,
                target_id="target-A",
                primitive_type="area",
                motion_units=units,
                execution_role=ExecutionRole.ALTERNATIVE.value,
                alternative_group_id="target-A:plan",
                coverage_geometry=coverage_geometry(np.ones((2, 2), dtype=bool), (8, 9)),
                raw_descriptors={"pattern": plan_name, "pass_count": 2},
            )
        )
    target = CleaningTaskRegion(
        target_id="target-A",
        region_geometry=coverage_geometry(np.ones((2, 2), dtype=bool), (8, 9)),
        topology_features={"components": 1},
        coverage_requirement={"minimum_fraction": 0.5},
        motion_plans=plans,
    )
    domain = build_planning_domain(
        task_id="task-A",
        targets=[
            {
                "target_id": "target-A",
                "mask": np.ones((2, 2), dtype=bool),
                "origin_xy": [8, 9],
                "branch_paths": [],
            }
        ],
        tool_profile={
            "deployment_mm_per_px": 0.2,
            "effective_coverage_diameter_px": 150.0,
            "route_spacing_px": 120.0,
            "turn_threshold_deg": 30.0,
        },
    )
    return CandidateTaskSet(
        schema_version="candidate-task-set/2.1",
        task_id="task-A",
        coordinate_frame="image_pixels",
        coordinate_unit="px",
        tool_profile={"deployment_mm_per_px": 0.2},
        targets=[target],
        coverage_constraints=[
            CoverageConstraint(
                constraint_id="coverage:target-A",
                target_id="target-A",
                minimum_fraction=0.5,
                required_geometry=coverage_geometry(np.ones((2, 2), dtype=bool), (8, 9)),
            )
        ],
        metadata={"generator": "test"},
        planning_domain=domain,
    )


def test_roundtrip_preserves_plans_units_and_geometry(tmp_path):
    original = _task_set()
    json_path = tmp_path / "task.json"
    save_candidate_task_set(original, json_path)
    assert (tmp_path / "task.npz").is_file()

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["geometry_archive"] == "task.npz"
    assert payload["schema_version"] == "candidate-task-set/2.1"

    restored = load_candidate_task_set(json_path)
    assert restored.task_id == original.task_id
    assert restored.metadata == original.metadata
    assert [plan.plan_id for plan in restored.plans()] == [plan.plan_id for plan in original.plans()]
    assert len(restored.units()) == len(original.units())
    for before, after in zip(original.plans(), restored.plans()):
        assert after.alternative_group_id == before.alternative_group_id
        assert after.execution_role == before.execution_role
        assert after.raw_descriptors == before.raw_descriptors
        np.testing.assert_array_equal(
            after.coverage_geometry["mask"], before.coverage_geometry["mask"]
        )
    for before, after in zip(original.units(), restored.units()):
        assert after.plan_id == before.plan_id
        assert after.variant_id == before.variant_id
        assert after.geometry_unit_id == before.geometry_unit_id
        assert after.geometry == before.geometry
        assert after.entry_pose == before.entry_pose
        assert after.exit_pose == before.exit_pose
        np.testing.assert_array_equal(after.coverage_geometry["mask"], before.coverage_geometry["mask"])
        assert after.coverage_geometry["origin_xy"] == before.coverage_geometry["origin_xy"]
    np.testing.assert_array_equal(
        restored.targets[0].region_geometry["mask"],
        original.targets[0].region_geometry["mask"],
    )
    restored_domain = restored.planning_domain
    assert restored_domain is not None
    assert restored_domain.targets["target-A"].origin_xy == (8, 9)
    np.testing.assert_array_equal(
        restored_domain.target_masks["target-A"],
        original.planning_domain.target_masks["target-A"],
    )
    assert restored_domain.targets["target-A"].primitives == (
        original.planning_domain.targets["target-A"].primitives
    )


def test_restored_contract_still_validates(tmp_path):
    json_path = tmp_path / "task.json"
    save_candidate_task_set(_task_set(), json_path)
    restored = load_candidate_task_set(json_path)
    restored.validate_ids()  # must not raise


def test_missing_geometry_archive_is_an_explicit_error(tmp_path):
    json_path = tmp_path / "task.json"
    save_candidate_task_set(_task_set(), json_path)
    (tmp_path / "task.npz").unlink()
    with pytest.raises(FileNotFoundError, match="geometry archive not found"):
        load_candidate_task_set(json_path)


def test_a_referenced_array_that_is_absent_raises(tmp_path):
    json_path = tmp_path / "task.json"
    save_candidate_task_set(_task_set(), json_path)
    npz_path = tmp_path / "task.npz"
    with np.load(npz_path, allow_pickle=False) as arrays:
        stored = {name: arrays[name] for name in arrays.files}
    first = sorted(stored)[0]
    stored.pop(first)
    np.savez_compressed(npz_path, **stored)
    with pytest.raises(ValueError, match="is missing"):
        load_candidate_task_set(json_path)


def test_json_is_finite_and_has_no_arrays_inlined(tmp_path):
    json_path = tmp_path / "task.json"
    save_candidate_task_set(_task_set(), json_path)
    text = json_path.read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    payload = json.loads(text)

    def walk(value):
        if isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
        else:
            assert not isinstance(value, np.ndarray)

    walk(payload)
