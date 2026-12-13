"""Exact cost identity: a plan is the sum of its passes plus their transfers.

With the plan's components derived from its own polyline program, the identity
is exact by construction, not approximately true. The test measures it on real
kernel output and reports the two numbers.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from cleaning.decision.cost_model import ExecutionCostModel
from cleaning.contracts.pose import continues_motion_pass
from cleaning.representation.pipeline import build_candidate_task_set
from utils.settings import resolve_action_point_settings
from pathlib import Path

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
def settings():
    return resolve_action_point_settings(_SETTINGS_CONFIG)


def _plan_priced_through_units(plan):
    """Price a plan the way the decision layer does: units + transitions."""

    from cleaning.decision.transition_model import transition_events

    forward = [unit for unit in plan.motion_units if unit.variant_id == "forward"]
    forward.sort(key=lambda unit: int(unit.raw_descriptors.get("pass_index", 0)))
    sweep = sum(float(unit.raw_descriptors["sweep_length_px"]) for unit in forward)
    turns = sum(int(unit.raw_descriptors["turn_count"]) for unit in forward)
    transfer = 0.0
    hop_turns = 0
    switches = 0
    for source, following in zip(forward, forward[1:]):
        events = transition_events(
            source.exit_pose,
            following.entry_pose,
            MODEL,
            continuous=continues_motion_pass(source.fragment_key, following.fragment_key,
                                             source.exit_pose, following.entry_pose),
        )
        transfer += events["transfer_length_px"]
        hop_turns += events["turn_count"]
        switches += events["contact_switch_count"]
    return MODEL.time_s(
        sweep_length_px=sweep,
        transfer_length_px=transfer,
        turn_count=turns + hop_turns,
        contact_switch_count=switches,
    )


def test_units_plus_transitions_reproduce_the_plan_cost(settings):
    """The split must neither create nor destroy cost.

    Units own sweep and turns; transitions own the travel and the engagement.
    Summing the two reproduces the plan's own accounting exactly, so a plan is
    never cheaper or dearer merely because its geometry was cut into more
    pieces.
    """

    mask = np.array(Image.open(FIXTURES / "masks" / "val/001-20260526.png")) > 0
    task_set = build_candidate_task_set(mask, settings, task_id="val-001")
    checked = 0
    for target in task_set.targets:
        for plan in target.motion_plans:
            through_units = _plan_priced_through_units(plan)
            forward = [unit for unit in plan.motion_units if unit.variant_id == "forward"]
            # The plan's ledger also includes the entry engagement that puts
            # the tool on the surface. It belongs to the route's start, not to
            # any unit-to-unit hop, so it is added explicitly here.
            entry_engagement = MODEL.contact_switch_time_s if forward else 0.0
            plan_total = MODEL.time_s(
                sweep_length_px=float(plan.raw_descriptors["sweep_length_px"]),
                transfer_length_px=float(plan.raw_descriptors["transfer_length_px"]),
                turn_count=int(plan.raw_descriptors["turn_count"]),
                contact_switch_count=int(plan.raw_descriptors["contact_switch_count"]),
            )
            assert through_units + entry_engagement == pytest.approx(
                plan_total, rel=1e-12, abs=1e-9
            ), (
                f"{plan.plan_id}: units+transitions {through_units!r} + entry "
                f"{entry_engagement!r} vs plan {plan_total!r}"
            )
            checked += 1
    assert checked > 0
    print(f"\nexact plan/unit+transition cost identity over {checked} plans")


def test_plan_descriptors_are_recomputed_from_its_own_passes(settings):
    """Plan components must be the pass descriptors plus inter-pass transfers."""

    mask = np.array(Image.open(FIXTURES / "masks" / "val/001-20260526.png")) > 0
    task_set = build_candidate_task_set(mask, settings, task_id="val-001")
    plan = max(
        (plan for plan in task_set.plans()),
        key=lambda plan: int(plan.raw_descriptors.get("pass_count", 0)),
    )
    forward = [unit for unit in plan.motion_units if unit.variant_id == "forward"]
    assert len(forward) == int(plan.raw_descriptors["pass_count"])
    # The plan's turn count is the units' in-pass turns **plus** the heading
    # changes needed to enter each new pass. Both are real motion; neither is
    # billed twice, because the transitions carry the entry turns and the units
    # carry only what happens inside a pass.
    from cleaning.decision.transition_model import transition_events

    entry_turns = 0
    for source, following in zip(forward, forward[1:]):
        entry_turns += transition_events(
            source.exit_pose, following.entry_pose, MODEL
        )["turn_count"]
    assert sum(int(u.raw_descriptors["turn_count"]) for u in forward) + entry_turns == int(
        plan.raw_descriptors["turn_count"]
    ), "plan turn count is not in-pass turns plus entry turns"
    assert sum(float(u.raw_descriptors["sweep_length_px"]) for u in forward) == pytest.approx(
        float(plan.raw_descriptors["sweep_length_px"]), rel=1e-12
    )
    # Engagements belong to transitions, not to units: a unit declares none,
    # and the plan's count is the number of real hand-offs.
    for unit in forward:
        assert "contact_switch_count" not in unit.raw_descriptors
        assert "transfer_length_px" not in unit.raw_descriptors


def test_kernel_candidate_accounting_is_kept_as_audit_reference(settings):
    """The kernel's own decomposition stays available, clearly marked as such."""

    mask = np.array(Image.open(FIXTURES / "masks" / "val/001-20260526.png")) > 0
    task_set = build_candidate_task_set(mask, settings, task_id="val-001")
    plan = task_set.plans()[0]
    audit = plan.raw_descriptors["kernel_candidate_descriptors"]
    assert "sweep_length_px" in audit
    assert audit["sweep_length_px"] >= 0.0
    # The plan's own numbers come from its passes, not from this reference.
    assert plan.raw_descriptors["sweep_length_px"] == pytest.approx(
        sum(float(u.raw_descriptors["sweep_length_px"]) for u in plan.motion_units
            if u.variant_id == "forward"),
        rel=1e-12,
    )


def test_action_sequence_price_equals_its_components(settings):
    from cleaning.contracts.pose import Pose
    from cleaning.decision.baselines.declared_geometry import DeclaredGeometryBaseline
    from cleaning.decision.problem_builder import build_decision_problem
    from cleaning.decision.validator import validate_decision
    from cleaning.trajectory.action_sequence import expand_routes
    from cleaning.trajectory.route_assembler import assemble_routes

    mask = np.array(Image.open(FIXTURES / "masks" / "val/001-20260526.png")) > 0
    task_set = build_candidate_task_set(mask, settings, task_id="val-001")
    problem = build_decision_problem(task_set, MODEL, initial_pose=Pose(0.0, 0.0, 0.0))
    result = DeclaredGeometryBaseline().solve(problem)
    validate_decision(problem, result)
    sequences = expand_routes(
        assemble_routes(task_set, result),
        turn_run_px=float(task_set.tool_profile["effective_coverage_diameter_px"]) / 2.0,
        turn_angle_deg=MODEL.turn_threshold_deg,
    )
    for sequence in sequences:
        component_time = MODEL.time_s(**{
            "sweep_length_px": sequence.components()["sweep_length_px"],
            "transfer_length_px": sequence.components()["transfer_length_px"],
            "turn_count": sequence.components()["turn_count"],
            "contact_switch_count": sequence.components()["contact_switch_count"],
        })
        assert sequence.time_s(MODEL) == pytest.approx(component_time, rel=1e-12)
