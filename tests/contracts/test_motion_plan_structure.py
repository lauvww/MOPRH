"""MotionPlan / MotionUnit structure: three constraint levels, one contract.

The synthetic target here has exactly the shape the papers must express:

* a branch plan with two mandatory units;
* a horizontal area plan with three sweep strips;
* a vertical area plan with three sweep strips;
* every geometry slot carrying a forward and a reverse variant.

It is built directly on the contracts (not through the kernel) so the test
pins the *data structure* the decision layer must consume, independently of
which geometry happens to be generatable on a given mask.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

from cleaning.contracts.candidate_task_set import CandidateTaskSet, CoverageConstraint
from cleaning.contracts.cleaning_task import CleaningTaskRegion
from cleaning.contracts.enums import ExecutionRole, MotionDirection
from cleaning.contracts.geometry import coverage_geometry
from cleaning.contracts.geometry_validity import GeometryValidity
from cleaning.contracts.motion_plan import MotionPlan
from cleaning.contracts.motion_unit import MotionUnit
from cleaning.contracts.pose import Pose

TARGET = "target-A"
GROUP = f"{TARGET}:plan"


def _unit(plan_id, slot, variant, points, *, direction=None):
    direction = direction or (
        MotionDirection.FORWARD.value if variant == "forward" else MotionDirection.REVERSE.value
    )
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return MotionUnit(
        unit_id=f"{plan_id}:pass:{slot:03d}:{variant}",
        target_id=TARGET,
        plan_id=plan_id,
        primitive_type="area",
        geometry={"path_polylines": [points], "variant": variant},
        entry_pose=Pose(xs[0], ys[0], 0.0),
        exit_pose=Pose(xs[-1], ys[-1], 0.0),
        motion_direction=direction,
        coverage_geometry=coverage_geometry(np.ones((4, 4), dtype=bool), (0, 0)),
        raw_descriptors={
            "sweep_length_px": 4.0,
            "transfer_length_px": 0.0,
            "turn_count": 0,
            "contact_switch_count": 1,
            "target_coverage_fraction": 1.0,
        },
        geometry_validity=GeometryValidity(True, []),
        variant_id=variant,
        geometry_unit_id=f"{plan_id}:pass:{slot:03d}",
        alternative_group_id=f"{plan_id}:direction",
    )


def _plan(plan_id, strips, primitive):
    units = []
    for slot, points in enumerate(strips):
        units.append(_unit(plan_id, slot, "forward", points))
        units.append(_unit(plan_id, slot, "reverse", list(reversed(points))))
    return MotionPlan(
        plan_id=plan_id,
        target_id=TARGET,
        primitive_type=primitive,
        motion_units=units,
        execution_role=ExecutionRole.ALTERNATIVE.value,
        alternative_group_id=GROUP,
        coverage_geometry=coverage_geometry(np.ones((4, 4), dtype=bool), (0, 0)),
    )


def _structural_task_set():
    branch = _plan(
        f"{TARGET}:plan:000-skeleton_traversal",
        [[[0, 0], [3, 0]], [[0, 1], [3, 1]]],
        "branch",
    )
    horizontal = _plan(
        f"{TARGET}:plan:001-lawnmower",
        [[[0, 0], [3, 0]], [[0, 1], [3, 1]], [[0, 2], [3, 2]]],
        "area",
    )
    vertical = _plan(
        f"{TARGET}:plan:002-lawnmower",
        [[[0, 0], [0, 3]], [[1, 0], [1, 3]], [[2, 0], [2, 3]]],
        "area",
    )
    target = CleaningTaskRegion(
        target_id=TARGET,
        region_geometry=coverage_geometry(np.ones((4, 4), dtype=bool), (0, 0)),
        coverage_requirement={"minimum_fraction": 1.0},
        motion_plans=[branch, horizontal, vertical],
    )
    return CandidateTaskSet(
        schema_version="candidate-task-set/2.0",
        task_id="task-structure",
        coordinate_frame="image_pixels",
        tool_profile={"deployment_mm_per_px": 0.2},
        targets=[target],
        coverage_constraints=[
            CoverageConstraint(
                constraint_id="coverage:target-A",
                target_id=TARGET,
                minimum_fraction=1.0,
                required_geometry=coverage_geometry(np.ones((4, 4), dtype=bool), (0, 0)),
            )
        ],
    )


def test_structure_expresses_all_three_levels():
    task_set = _structural_task_set()
    target = task_set.targets[0]
    assert [plan.primitive_type for plan in target.motion_plans] == ["branch", "area", "area"]
    assert len({plan.alternative_group_id for plan in target.motion_plans}) == 1
    branch, horizontal, vertical = target.motion_plans
    assert len(branch.motion_units) == 4          # 2 slots x 2 variants
    assert len(horizontal.motion_units) == 6      # 3 strips x 2 variants
    assert len(vertical.motion_units) == 6
    assert len(branch.geometry_unit_ids) == 2
    assert len(horizontal.geometry_unit_ids) == 3
    for plan in target.motion_plans:
        for slot in plan.geometry_unit_ids:
            members = [unit for unit in plan.motion_units if unit.geometry_unit_id == slot]
            assert {unit.variant_id for unit in members} == {"forward", "reverse"}
            # Variants are the same physical pass: identical point sets.
            forward = next(unit for unit in members if unit.variant_id == "forward")
            reverse = next(unit for unit in members if unit.variant_id == "reverse")
            assert forward.geometry["path_polylines"][0] == list(
                reversed(reverse.geometry["path_polylines"][0])
            )
            # They differ in direction, so their poses differ.
            assert forward.entry_pose != reverse.entry_pose


def test_a_plan_cannot_contain_a_non_required_unit():
    plan = _plan(f"{TARGET}:plan:000-x", [[[0, 0], [3, 0]]], "area")
    plan.motion_units[0].execution_role = ExecutionRole.ALTERNATIVE.value
    with pytest.raises(ValueError, match="must be required inside its plan"):
        MotionPlan(
            plan_id=plan.plan_id,
            target_id=plan.target_id,
            primitive_type=plan.primitive_type,
            motion_units=plan.motion_units,
            execution_role="alternative",
            alternative_group_id=GROUP,
        )


def test_a_group_with_a_single_plan_is_rejected():
    lone = _plan(f"{TARGET}:plan:000-solo", [[[0, 0], [3, 0]]], "area")
    with pytest.raises(ValueError, match="a group with nothing to choose between"):
        CandidateTaskSet(
            schema_version="candidate-task-set/2.0",
            task_id="t",
            coordinate_frame="image_pixels",
            tool_profile={},
            targets=[
                CleaningTaskRegion(
                    target_id=TARGET,
                    region_geometry=None,
                    motion_plans=[lone],
                )
            ],
        )


def test_duplicate_variant_inside_one_slot_is_rejected():
    plan = _plan(f"{TARGET}:plan:000-x", [[[0, 0], [3, 0]]], "area")
    slot_units = [unit for unit in plan.motion_units if unit.geometry_unit_id.endswith("000")]
    duplicate = copy.deepcopy(slot_units[0])
    duplicate.unit_id = "a-distinct-unit-id"
    with pytest.raises(ValueError, match="variant_id values must be unique"):
        MotionPlan(
            plan_id=plan.plan_id,
            target_id=plan.target_id,
            primitive_type=plan.primitive_type,
            motion_units=[slot_units[0], duplicate],
            execution_role="alternative",
            alternative_group_id=GROUP,
        )


def test_duplicate_plan_and_unit_ids_are_rejected():
    task_set = _structural_task_set()
    task_set.targets[0].motion_plans.append(task_set.targets[0].motion_plans[0])
    with pytest.raises(ValueError, match="plan_id values must be globally unique"):
        task_set.validate_ids()
