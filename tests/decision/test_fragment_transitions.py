"""Adversarial fragment seams: continuity belongs to an edge, not a node."""

from types import SimpleNamespace

import numpy as np
import pytest

from cleaning.contracts.pose import Pose, continues_motion_pass
from cleaning.decision.cost_model import ExecutionCostModel
from cleaning.decision.problem_builder import build_decision_problem
from cleaning.decision.transition_model import build_transition_costs, transition_events
from cleaning.trajectory.action_sequence import expand_routes

MODEL = ExecutionCostModel(50, 120, 0.4, 0.25, 0.2, 30)


def node(index, entry, exit_, *, pass_id="pass", fragment=0, direction="forward"):
    return SimpleNamespace(
        unit_id=f"u{index}", target_id="t", plan_id="p", primitive_type="area",
        geometry={}, entry_pose=Pose(*entry), exit_pose=Pose(*exit_),
        execution_role="required", alternative_group_id=None, variant_id=direction,
        geometry_unit_id=f"g{index}", coverage_geometry=None, motion_direction=direction,
        raw_descriptors={"pass_id": pass_id, "fragment_index": fragment,
                         "sweep_length_px": 10.0, "turn_count": 0},
        geometry_validity=SimpleNamespace(valid=True, reasons=[]),
    )


def test_unrelated_predecessor_pays_real_travel_to_continuation():
    units = [node(0, (0, 0), (0, 0), pass_id="other"),
             node(1, (900, 0), (1000, 0)),
             node(2, (1000, 0), (1100, 0), fragment=1)]
    plan = SimpleNamespace(plan_id="p", motion_units=units, alternative_group_id=None,
                           geometry_validity=SimpleNamespace(valid=True))
    task = SimpleNamespace(task_id="t", targets=[SimpleNamespace(target_id="t", motion_plans=[plan])],
                           coverage_constraints=[], tool_profile={}, schema_version="test",
                           coordinate_frame="image_pixels", coordinate_unit="px")
    problem = build_decision_problem(task, MODEL)
    assert problem.transition_cost_s[0, 2] == pytest.approx(1000 * 0.2 / 120 + 0.25)
    assert problem.transition_cost_s[1, 2] == 0
    assert problem.transition_feasible[0, 2]


@pytest.mark.parametrize("target_key,target,expected", [
    (("p", "a", 1, "forward"), Pose(10, 0), True),
    (("p", "b", 1, "forward"), Pose(10, 0), False),
    (("q", "a", 1, "forward"), Pose(10, 0), False),
    (("p", "a", 2, "forward"), Pose(10, 0), False),
    (("p", "a", 1, "reverse"), Pose(10, 0), False),
    (("p", "a", 1, "forward"), Pose(11, 0), False),
])
def test_continuity_checks_pass_direction_adjacency_and_endpoint(target_key, target, expected):
    assert continues_motion_pass(("p", "a", 0, "forward"), target_key, Pose(10, 0), target) is expected


def test_reverse_continuation_runs_toward_lower_fragment_index():
    assert continues_motion_pass(("p", "a", 2, "reverse"), ("p", "a", 1, "reverse"),
                                 Pose(10, 0), Pose(10, 0))


def test_one_dimensional_continuity_and_disconnected_seams_are_rejected():
    with pytest.raises(ValueError, match="pair matrix"):
        build_transition_costs([Pose(0, 0)] * 2, [Pose(0, 0)] * 2, MODEL, continuous=[False, True])
    with pytest.raises(ValueError, match="share an endpoint"):
        transition_events(Pose(0, 0), Pose(10, 0), MODEL, continuous=True)


def test_action_expansion_charges_only_the_actual_fragment_seam():
    routes = [
        {"unit_id": "u0", "fragment_key": ["p", "a", 0, "forward"],
         "raw_descriptors": {"turn_count": 0},
         "planned_sweep_segments": [{"action_points_xy": [[0, 0], [1, 1]]}]},
        {"unit_id": "u1", "fragment_key": ["p", "a", 1, "forward"],
         "raw_descriptors": {"turn_count": 0},
         "planned_sweep_segments": [{"action_points_xy": [[1, 1], [2, 1]]}]},
    ]
    seq = expand_routes(routes, turn_run_px=75, turn_angle_deg=30)
    assert seq[1].components()["turn_count"] == 0
    routes[0]["fragment_key"][1] = "unrelated"
    seq = expand_routes(routes, turn_run_px=75, turn_angle_deg=30)
    assert seq[1].components()["turn_count"] == 1
    assert sum(s.components()["contact_switch_count"] for s in seq) == 1
