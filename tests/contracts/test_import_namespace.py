"""Single-namespace contract.

Three facts are pinned here, all of them observed rather than asserted by
convention:

* ``cleaning`` is the only importable name of the pipeline package. Importing
  it as ``PRISM.cleaning`` raises, because two module names would create two
  copies of every contract class and ``isinstance`` would silently fail across
  them.
* Class identity *is* shared across all internal modules: whoever builds a
  ``CandidateTaskSet`` and whoever consumes it compare the same class object.
* ``PRISM.utils`` still imports, because an external project reaches the
  frozen kernel through it. That path is a second module object over the same
  file (PEP 420 namespace package, no duplicate source), and the test measures
  the consequence honestly: the geometry functions are pure, so both names
  compute the same numbers. Contract classes must not cross that boundary --
  which is exactly why ``PRISM.cleaning`` is refused.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
REPO_PARENT = REPO_ROOT.parent


def test_cleaning_imports_under_its_own_name():
    cleaning = importlib.import_module("cleaning")
    assert cleaning.__name__ == "cleaning"
    assert hasattr(cleaning, "CandidateTaskSet")


def test_importing_the_package_as_prism_cleaning_is_refused():
    sys.path.insert(0, str(REPO_PARENT))
    try:
        with pytest.raises(ImportError, match="must be imported as 'cleaning'"):
            importlib.import_module("PRISM.cleaning")
    finally:
        sys.path.remove(str(REPO_PARENT))
        for name in [key for key in list(sys.modules) if key.startswith("PRISM.cleaning")]:
            del sys.modules[name]


def test_contract_class_identity_is_shared_across_modules():
    """A class built in one module and consumed in another is the same class."""

    import cleaning
    from cleaning.contracts.candidate_task_set import CandidateTaskSet as ContractsClass
    from cleaning.contracts.motion_plan import MotionPlan as ContractsPlan
    from cleaning.decision.cost_model import ExecutionCostModel
    from cleaning.decision.problem_builder import build_decision_problem
    from cleaning.representation.target_builder import CandidateTaskSet as BuilderClass

    assert cleaning.CandidateTaskSet is ContractsClass is BuilderClass

    task_set = _tiny_task_set()
    assert isinstance(task_set, cleaning.CandidateTaskSet)
    problem = build_decision_problem(task_set, ExecutionCostModel(50.0, 120.0, 0.4, 0.25, 0.2, 30.0))
    assert {node.plan_id for node in problem.nodes} == {"target-A:plan:000-group"}
    assert [group.group_id for group in problem.plan_groups] == [
        "target-A:plan:000-group:required"
    ]
    assert ContractsPlan is type(task_set.targets[0].motion_plans[0])
    assert all(isinstance(node.geometry, dict) for node in problem.nodes)


def test_prism_utils_still_imports_for_external_callers():
    """The external interface path must keep working over the same source file."""

    sys.path.insert(0, str(REPO_PARENT))
    try:
        import utils.workspace as local
        import PRISM.utils.workspace as external
    finally:
        sys.path.remove(str(REPO_PARENT))

    assert Path(external.__file__).resolve() == Path(local.__file__).resolve()
    # Same file; the namespace import creates a second module object. The
    # geometry is pure, so the numbers agree exactly -- measured, not assumed.
    points = [[0, 0], [10, 0], [10, 10]]
    assert external.polyline_length(points) == local.polyline_length(points)
    assert external.polyline_turn_count(points, min_run_px=1.0) == local.polyline_turn_count(
        points, min_run_px=1.0
    )


def test_repository_root_is_not_a_package():
    assert not (REPO_ROOT / "__init__.py").exists(), (
        "the repository root must stay a PEP 420 namespace package so PRISM.utils "
        "resolves to the same source file as utils"
    )


def _tiny_task_set():
    from cleaning.contracts.candidate_task_set import CandidateTaskSet
    from cleaning.contracts.cleaning_task import CleaningTaskRegion
    from cleaning.contracts.geometry import coverage_geometry
    from cleaning.contracts.motion_plan import MotionPlan
    from cleaning.contracts.motion_unit import MotionUnit
    from cleaning.contracts.pose import Pose

    mask = np.ones((4, 4), dtype=bool)
    unit = MotionUnit(
        unit_id="target-A:plan:000-group:pass:000:forward",
        target_id="target-A",
        plan_id="target-A:plan:000-group",
        primitive_type="area",
        geometry={"path_polylines": [[[0, 0], [3, 0]]], "coverage_origin_xy": [0, 0]},
        entry_pose=Pose(0, 0, 0),
        exit_pose=Pose(3, 0, 0),
        coverage_geometry=coverage_geometry(mask, (0, 0)),
        raw_descriptors={
            "sweep_length_px": 3.0,
            "transfer_length_px": 0.0,
            "turn_count": 0,
            "contact_switch_count": 1,
            "target_coverage_fraction": 1.0,
        },
        geometry_unit_id="target-A:plan:000-group:pass:000",
    )
    plan = MotionPlan(
        plan_id="target-A:plan:000-group",
        target_id="target-A",
        primitive_type="area",
        motion_units=[unit],
        execution_role="required",
        alternative_group_id=None,
        coverage_geometry=coverage_geometry(mask, (0, 0)),
    )
    return CandidateTaskSet(
        schema_version="candidate-task-set/2.0",
        task_id="task-A",
        coordinate_frame="image_pixels",
        tool_profile={"deployment_mm_per_px": 0.2},
        targets=[
            CleaningTaskRegion(
                target_id="target-A",
                region_geometry=coverage_geometry(mask, (0, 0)),
                motion_plans=[plan],
            )
        ],
    )
