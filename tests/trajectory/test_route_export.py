"""Trajectory layer: read-only assembly, order following, geometry identity.

The test deliberately tampers with a decision result after the fact: the
exporter must follow whatever order it is given, because ordering is the
decision's output and the exporter has no authority to change it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cleaning.decision.contracts.decision_result import DecisionResult
from cleaning.decision.cost_model import ExecutionCostModel
from cleaning.decision.evaluator import evaluate_decision
from cleaning.decision.problem_builder import build_decision_problem
from tests.helpers_micro import solve_with_joint_policy
from cleaning.decision.validator import validate_decision
from cleaning.representation.pipeline import build_candidate_task_set
from cleaning.trajectory.action_sequence import expand_routes
from cleaning.trajectory.route_assembler import assemble_routes, assemble_transitions
from cleaning.configuration import load_trajectory_settings
from cleaning.trajectory.route_exporter import export_trajectory
from utils.settings import resolve_action_point_settings

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "golden_00c1387"
MODEL = ExecutionCostModel(50.0, 120.0, 0.4, 0.25, 0.2, 30.0)

_SETTINGS_CONFIG = {
    "action_points": {
        "mode": "hardware_aware",
        "hardware_profile": "X",
        "tool_effective_coverage_diameter_mm": 30.0,
        "deployment_mm_per_px": 0.2,
        "route_overlap_ratio": 0.2,
        "min_actionable_dirt_area_mm2": 8.0,
        "route_processing_max_size": 1024,
    }
}


@pytest.fixture(scope="module")
def solved():
    mask = np.array(Image.open(FIXTURES / "masks" / "test/204-20260829.png")) > 0
    task_set = build_candidate_task_set(
        mask, resolve_action_point_settings(_SETTINGS_CONFIG), task_id="test-204"
    )
    problem = build_decision_problem(task_set, MODEL)
    result, final_problem = solve_with_joint_policy(problem)
    validate_decision(final_problem, result)
    result.cost_breakdown = evaluate_decision(final_problem, result)
    return task_set, final_problem, result


def test_routes_follow_the_decision_order(solved):
    task_set, problem, result = solved
    routes = assemble_routes(task_set, result)
    assert [route["unit_id"] for route in routes] == list(result.execution_order)
    assert all(route["route_id"] == f"route:{index:04d}" for index, route in enumerate(routes))


def test_tampered_order_is_followed_not_corrected(solved):
    task_set, problem, result = solved
    reversed_result = DecisionResult(
        task_id=result.task_id,
        selected_plan_ids=list(result.selected_plan_ids),
        selected_unit_ids=list(result.selected_unit_ids),
        selected_variant_ids=dict(result.selected_variant_ids),
        execution_order=list(reversed(result.execution_order)),
        generated_plans=dict(result.generated_plans),
    )
    routes = assemble_routes(task_set, reversed_result)
    assert [route["unit_id"] for route in routes] == list(reversed(result.execution_order))
    payload = export_trajectory(task_set, reversed_result)
    assert payload["execution_order"] == list(reversed(result.execution_order))


def test_geometry_is_byte_identical_before_and_after_export(solved):
    task_set, problem, result = solved
    generated_units = {
        unit.unit_id: unit
        for program in result.generated_plans.values()
        for component in program.components
        for unit in component.plan.motion_units
    }
    before = {
        unit_id: json.dumps(unit.geometry, sort_keys=True, ensure_ascii=False)
        for unit_id, unit in generated_units.items()
    }
    payload = export_trajectory(task_set, result)
    after = {
        unit_id: json.dumps(unit.geometry, sort_keys=True, ensure_ascii=False)
        for unit_id, unit in generated_units.items()
        if unit_id in result.execution_order
    }
    assert all(before[unit_id] == after[unit_id] for unit_id in after)
    assert before, "the decision must carry generated units"

    for route in payload["routes"]:
        unit = generated_units[route["unit_id"]]
        assert route["geometry"] == unit.geometry
        assert route["planned_sweep_segments"] == [
            {"action_points_xy": line} for line in unit.geometry["path_polylines"]
        ]
        assert route["entry_pose"]["x"] == unit.entry_pose.x
        assert route["entry_pose"]["y"] == unit.entry_pose.y
        assert route["exit_pose"]["x"] == unit.exit_pose.x
        assert route["exit_pose"]["y"] == unit.exit_pose.y
        assert route["variant_id"] == unit.variant_id
        assert route["motion_direction"] == unit.motion_direction


def test_every_selected_unit_appears_exactly_once(solved):
    task_set, problem, result = solved
    payload = export_trajectory(task_set, result)
    exported = [route["unit_id"] for route in payload["routes"]]
    assert exported == list(result.execution_order)
    assert set(exported) == set(result.selected_unit_ids)
    assert len(exported) == len(set(exported))


def test_transitions_connect_consecutive_routes(solved):
    task_set, problem, result = solved
    payload = export_trajectory(task_set, result)
    transitions = payload["transitions"]
    assert len(transitions) == max(0, len(result.execution_order) - 1)
    for previous, following, transition in zip(
        payload["routes"], payload["routes"][1:], transitions
    ):
        assert transition["from_unit_id"] == previous["unit_id"]
        assert transition["to_unit_id"] == following["unit_id"]
        assert transition["start_pose"] == previous["exit_pose"]
        assert transition["end_pose"] == following["entry_pose"]


def test_exporter_never_reselects_and_keeps_alternative_plans_out(solved):
    """A result that selects one plan per group must export exactly its units."""

    task_set, problem, result = solved
    payload = export_trajectory(task_set, result)
    exported_plans = {route["plan_id"] for route in payload["routes"]}
    assert exported_plans <= set(result.selected_plan_ids)
    selected_plan_count = {}
    for group in problem.plan_groups:
        chosen = [plan_id for plan_id in group.plan_ids if plan_id in result.selected_plan_ids]
        assert len(chosen) == 1
        selected_plan_count[group.group_id] = chosen[0]
    assert len(selected_plan_count) == len(problem.plan_groups)


def test_action_sequences_are_derived_from_exported_geometry(solved):
    task_set, problem, result = solved
    payload = export_trajectory(task_set, result)
    routes = assemble_routes(task_set, result)
    sequences = expand_routes(
        routes,
        turn_run_px=float(task_set.tool_profile["effective_coverage_diameter_px"]) / 2.0,
        turn_angle_deg=MODEL.turn_threshold_deg,
    )
    assert len(sequences) == len(routes)
    for sequence, route_payload in zip(sequences, payload["action_sequences"]):
        assert sequence.instance_id == route_payload["instance_id"]
        components = sequence.components()
        # A route is one motion program: it starts with at most one engagement
        # and never re-engages inside itself. The engagement is absent when the
        # route begins exactly where the previous one ended -- the same event
        # rule the transition matrix prices.
        assert components["contact_switch_count"] in (0, 1), components
        assert components["sweep_length_px"] >= 0.0
        total_time = sequence.time_s(MODEL)
        assert total_time >= 0.0
    # The whole program starts with exactly one engagement, so the sum over all
    # routes can never be zero.
    assert sum(s.components()["contact_switch_count"] for s in sequences) >= 1


def test_action_sequence_price_equals_the_decision_it_exports(solved):
    """The exported sequence must cost exactly what the decision paid.

    Without an external start pose the two must agree to the last bit: the
    decision's total is the units' internal cost plus the hops plus the single
    entry engagement, and that is precisely what the action sequence contains.
    With a start pose the only extra term is the approach from that pose, and
    the test asserts it is the exact difference -- so a stray engagement or a
    turn measured on a different scale shows up as a mismatch instead of a
    plausible number.
    """

    task_set, problem, result = solved
    payload = export_trajectory(task_set, result, cost_model=MODEL)
    decision_total = result.cost_breakdown["total_s"]
    assert result.cost_breakdown["initial_transition_s"] == pytest.approx(
        MODEL.contact_switch_time_s, rel=0, abs=1e-12
    ), "without a start pose the route's only initial cost is its entry engagement"
    assert payload["action_sequence_time_s"] == pytest.approx(
        decision_total, rel=0, abs=1e-9
    )

    from cleaning.contracts.pose import Pose

    posed_problem = build_decision_problem(
        task_set, MODEL, initial_pose=Pose(0.0, 0.0, 0.0)
    )
    posed_result, posed_final = solve_with_joint_policy(posed_problem)
    validate_decision(posed_final, posed_result)
    posed_result.cost_breakdown = evaluate_decision(posed_final, posed_result)
    posed_payload = export_trajectory(task_set, posed_result, cost_model=MODEL)
    approach = (
        posed_result.cost_breakdown["initial_transition_s"]
        - MODEL.contact_switch_time_s
    )
    assert approach >= 0.0
    assert posed_payload["action_sequence_time_s"] == pytest.approx(
        posed_result.cost_breakdown["total_s"] - approach, rel=0, abs=1e-9
    ), "the only difference may be the approach from the external start pose"


def test_exporter_rejects_an_incomplete_order(solved):
    task_set, problem, result = solved
    broken = DecisionResult(
        task_id=result.task_id,
        selected_plan_ids=list(result.selected_plan_ids),
        selected_unit_ids=list(result.selected_unit_ids),
        selected_variant_ids=dict(result.selected_variant_ids),
        execution_order=list(result.execution_order[:-1]),
    )
    with pytest.raises(ValueError, match="execution_order to cover selected units exactly"):
        assemble_routes(task_set, broken)


def test_exporter_rejects_unknown_units(solved):
    task_set, problem, result = solved
    broken = DecisionResult(
        task_id=result.task_id,
        selected_plan_ids=list(result.selected_plan_ids),
        selected_unit_ids=list(result.selected_unit_ids) + ["unit-that-does-not-exist"],
        selected_variant_ids=dict(result.selected_variant_ids),
        execution_order=list(result.execution_order) + ["unit-that-does-not-exist"],
    )
    with pytest.raises(ValueError, match="unknown unit_id"):
        assemble_routes(task_set, broken)


def test_payload_is_finite_json(solved, tmp_path):
    task_set, problem, result = solved
    payload = export_trajectory(task_set, result, cost_model=MODEL)
    # The schema version has exactly one source: configs/trajectory.yaml.
    assert payload["schema_version"] == (
        load_trajectory_settings()["trajectory"]["schema_version"]
    )
    path = tmp_path / "route.json"
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    reloaded = json.loads(path.read_text(encoding="utf-8"))
    assert reloaded["execution_order"] == list(result.execution_order)
    assert "NaN" not in path.read_text(encoding="utf-8")


def test_assembly_does_not_touch_the_contract(solved):
    task_set, problem, result = solved
    snapshot = json.dumps(
        [[unit.geometry for unit in plan.motion_units] for plan in task_set.plans()],
        sort_keys=True,
        ensure_ascii=False,
    )
    assemble_routes(task_set, result)
    assemble_transitions(task_set, result)
    export_trajectory(task_set, result)
    after = json.dumps(
        [[unit.geometry for unit in plan.motion_units] for plan in task_set.plans()],
        sort_keys=True,
        ensure_ascii=False,
    )
    assert snapshot == after


def test_export_persists_joint_decision_record_and_rebuilds_program(solved):
    """F20: program specs, geometry parameters and action audit round-trip as JSON."""
    from cleaning.primitives.parametric import ToolProfile
    from cleaning.primitives.parametric.program import rebuild_program

    task_set, problem, result = solved
    payload = export_trajectory(task_set, result, cost_model=MODEL)
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    reloaded = json.loads(text)
    record = reloaded["decision_record"]
    assert record["schema_version"] == "cleaning-decision-record/1.0"
    assert len(record["motion_programs"]) == len(result.motion_programs)
    assert record["motion_programs"][0]["program_id"] == result.motion_programs[0].program_id
    assert record["geometry_parameters"]
    assert record["generated_geometry_reference"]
    assert record["action_sequence_audit"]
    assert record["executed_slots"] == list(result.executed_slots)
    # Rebuild one program from the persisted reference and compare geometry.
    domain = problem.planning_domain
    tool = ToolProfile.from_dict(
        {
            "radius_px": float(task_set.tool_profile["effective_coverage_diameter_px"]) / 2.0,
            "spacing_px": float(task_set.tool_profile["route_spacing_px"]),
            "turn_threshold_deg": float(task_set.tool_profile.get("turn_threshold_deg", 30.0)),
        }
    )
    program_id = next(iter(record["generated_geometry_reference"]))
    rebuilt = rebuild_program(record["generated_geometry_reference"][program_id], domain, tool)
    original = result.generated_plans[program_id]
    assert rebuilt.plan_ids == original.plan_ids
    for first, second in zip(original.components, rebuilt.components):
        assert first.plan.motion_units[0].geometry == second.plan.motion_units[0].geometry
    # The action audit records the deterministic finish action (C05) and never NaN.
    kinds = [item.get("payload", {}).get("kind") for item in record["action_sequence_audit"]]
    assert "finish" in kinds
    assert "NaN" not in text
