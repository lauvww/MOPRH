"""Real-mask representation tests: structure, split equality, direction variants.

These run the frozen kernel on the 12 golden fixture masks, so the numbers are
real geometry rather than synthetic data. Every assertion prints its measured
value in the failure message.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cleaning.contracts.enums import ExecutionRole
from cleaning.decision.cost_model import ExecutionCostModel
from cleaning.contracts.pose import continues_motion_pass
from cleaning.representation.pipeline import build_candidate_task_set
from utils.settings import resolve_action_point_settings

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "golden_00c1387"

_SETTINGS_CONFIG = {
    "action_points": {
        "mode": "hardware_aware",
        "hardware_profile": "PROVISIONAL_SIMULATION_30MM_0P20MM_PER_PX",
        "tool_effective_coverage_diameter_mm": 30.0,
        "deployment_mm_per_px": 0.2,
        "route_overlap_ratio": 0.2,
        "min_actionable_dirt_area_mm2": 8.0,
        "route_processing_max_size": 1024,
    }
}


def _settings():
    return resolve_action_point_settings(_SETTINGS_CONFIG)


def _fixture_picks():
    index = json.loads((FIXTURES / "INDEX.json").read_text(encoding="utf-8"))
    return index["picks"]


def _mask(mask_rel: str) -> np.ndarray:
    return np.array(Image.open(FIXTURES / "masks" / mask_rel)) > 0


_REPRESENTATIVE = {"test__204-20260829.json", "test__353-Generate-20260902.json", "val__001-20260526.json"}


@pytest.mark.parametrize(
    "pick",
    [pick for pick in _fixture_picks() if pick["fixture"] in _REPRESENTATIVE],
    ids=lambda p: p["fixture"],
)
def test_every_target_yields_plans_of_required_units(pick):
    mask = _mask(pick["mask_rel"])
    task_set = build_candidate_task_set(mask, _settings(), task_id=pick["mask_rel"])
    fixture = json.loads((FIXTURES / pick["fixture"]).read_text(encoding="utf-8"))
    assert len(task_set.targets) == int(fixture["instance_count"])

    for target in task_set.targets:
        assert target.motion_plans, f"{target.target_id} has no plan"
        groups = {plan.alternative_group_id for plan in target.motion_plans}
        if len(target.motion_plans) == 1:
            assert target.motion_plans[0].execution_role == ExecutionRole.REQUIRED.value
            assert groups == {None}
        else:
            assert len(groups) == 1 and None not in groups
            for plan in target.motion_plans:
                assert plan.execution_role == ExecutionRole.ALTERNATIVE.value
        for plan in target.motion_plans:
            for unit in plan.motion_units:
                assert unit.execution_role == ExecutionRole.REQUIRED.value
                assert unit.plan_id == plan.plan_id
                assert unit.geometry_validity.valid, unit.geometry_validity.reasons


def test_split_union_matches_the_candidate_coverage_for_area_sweeps():
    """Per-strip footprints must union back to the candidate's own coverage."""

    mask = _mask("test/204-20260829.png")
    settings = _settings()
    task_set = build_candidate_task_set(mask, settings, task_id="test-204")
    checked = 0
    worst = 0.0
    for target in task_set.targets:
        target_mask = target.region_geometry["mask"]
        origin = target.region_geometry["origin_xy"]
        for plan in target.motion_plans:
            # Union of the forward units of one plan, measured against the plan
            # coverage in the target crop frame.
            union = np.zeros(target_mask.shape, dtype=bool)
            for unit in plan.motion_units:
                if unit.variant_id != "forward":
                    continue
                unit_mask = unit.coverage_geometry["mask"]
                dx = unit.coverage_geometry["origin_xy"][0] - origin[0]
                dy = unit.coverage_geometry["origin_xy"][1] - origin[1]
                y1, y2 = max(0, dy), min(target_mask.shape[0], dy + unit_mask.shape[0])
                x1, x2 = max(0, dx), min(target_mask.shape[1], dx + unit_mask.shape[1])
                if y2 <= y1 or x2 <= x1:
                    continue
                union[y1:y2, x1:x2] |= unit_mask[
                    y1 - dy : y1 - dy + (y2 - y1), x1 - dx : x1 - dx + (x2 - x1)
                ]
            plan_mask = plan.coverage_geometry["mask"]
            plan_dx = plan.coverage_geometry["origin_xy"][0] - origin[0]
            plan_dy = plan.coverage_geometry["origin_xy"][1] - origin[1]
            expected = np.zeros(target_mask.shape, dtype=bool)
            y1, y2 = max(0, plan_dy), min(target_mask.shape[0], plan_dy + plan_mask.shape[0])
            x1, x2 = max(0, plan_dx), min(target_mask.shape[1], plan_dx + plan_mask.shape[1])
            expected[y1:y2, x1:x2] |= plan_mask[
                y1 - plan_dy : y1 - plan_dy + (y2 - y1), x1 - plan_dx : x1 - plan_dx + (x2 - x1)
            ]
            union_in_plan = np.logical_and(union, expected)
            denominator = max(1, int(expected.sum()))
            shortfall = int(expected.sum()) - int(union_in_plan.sum())
            ratio = 1.0 - shortfall / denominator
            worst = min(worst, ratio) if checked else ratio
            assert ratio >= 0.999, (
                f"{plan.plan_id}: union {int(union.sum())} px vs candidate "
                f"{int(expected.sum())} px, only {ratio:.6f} of the candidate "
                "coverage is reproduced by its units"
            )
            checked += 1
    assert checked > 0
    print(f"\narea-split union ratio, worst plan = {worst:.6f} over {checked} plans")


def test_unit_costs_plus_transitions_reproduce_the_plan_cost():
    """A plan costs the same whether it is priced whole or through its units.

    The split must not create or destroy cost. Units own sweep and turns;
    transitions own the travel between passes and the engagement that starts
    them. Summing the two must reproduce the plan's own accounting exactly,
    while the plan remains independently comparable to the frozen kernel's
    candidate-level ledger (kept as an audit reference).
    """

    mask = _mask("test/204-20260829.png")
    task_set = build_candidate_task_set(mask, _settings(), task_id="test-204")
    model = ExecutionCostModel(50.0, 120.0, 0.4, 0.25, 0.2, 30.0)
    from cleaning.decision.transition_model import transition_events

    checked = 0
    worst_audit = 0.0
    exact_mismatch = 0
    for target in task_set.targets:
        for plan in target.motion_plans:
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
                    model,
                    continuous=continues_motion_pass(source.fragment_key, following.fragment_key,
                                                     source.exit_pose, following.entry_pose),
                )
                transfer += events["transfer_length_px"]
                hop_turns += events["turn_count"]
                switches += events["contact_switch_count"]
            # Add the entry engagement: it belongs to the route start, not to
            # any unit-to-unit hop, so it is not in ``switches``.
            unit_total = model.time_s(
                sweep_length_px=sweep,
                transfer_length_px=transfer,
                turn_count=turns + hop_turns,
                contact_switch_count=switches + (1 if forward else 0),
            )
            plan_total = model.time_s(
                sweep_length_px=float(plan.raw_descriptors.get("sweep_length_px", 0.0)),
                transfer_length_px=float(plan.raw_descriptors.get("transfer_length_px", 0.0)),
                turn_count=int(plan.raw_descriptors.get("turn_count", 0)),
                contact_switch_count=int(plan.raw_descriptors.get("contact_switch_count", 0)),
            )
            if plan_total <= 0.0:
                continue
            if abs(unit_total - plan_total) > 1e-9:
                exact_mismatch += 1
            audit = plan.raw_descriptors.get("kernel_candidate_descriptors", {})
            audit_total = model.time_s(
                sweep_length_px=float(audit.get("sweep_length_px", 0.0)),
                transfer_length_px=float(audit.get("transfer_length_px", 0.0)),
                turn_count=int(audit.get("turn_count", 0)),
                contact_switch_count=int(audit.get("contact_switch_count", 0)),
            )
            if audit_total > 0.0:
                worst_audit = max(worst_audit, abs(1.0 - plan_total / audit_total))
            checked += 1
    assert checked > 0
    assert exact_mismatch == 0, (
        f"{exact_mismatch} of {checked} plans do not reconcile with their units"
    )
    # The plan's own accounting differs from the kernel's ledger for one
    # declared reason: the kernel bills a U-turn between adjacent strips as a
    # contact switch, this pipeline bills it as a turn (the tool stays on the
    # surface). On the 45 val/001 plans that swaps 0.25 s for 0.40 s per strip
    # boundary, so a plan with many strips deviates by up to ~8%. The bound is
    # what the event swap can produce, not a fudge factor covering unknown
    # drift: if it is exceeded, the two accountings have diverged for a reason
    # nobody has explained.
    assert worst_audit <= 0.10, (
        f"plan cost deviates from the kernel's candidate accounting by {worst_audit:.6f}"
    )
    print(
        f"\ncost identity exact for {checked} plans; largest deviation from the "
        f"kernel's candidate accounting = {worst_audit:.6f} (relative)"
    )


def test_reverse_variants_keep_the_same_footprint():
    mask = _mask("test/204-20260829.png")
    task_set = build_candidate_task_set(mask, _settings(), task_id="test-204")
    checked = 0
    for target in task_set.targets:
        for plan in target.motion_plans:
            slots = {}
            for unit in plan.motion_units:
                slots.setdefault(unit.geometry_unit_id, []).append(unit)
            for slot, members in slots.items():
                if len(members) == 1:
                    assert members[0].variant_id == "forward"
                    continue
                forward = next(unit for unit in members if unit.variant_id == "forward")
                reverse = next(unit for unit in members if unit.variant_id == "reverse")
                np.testing.assert_array_equal(
                    forward.coverage_geometry["mask"],
                    reverse.coverage_geometry["mask"],
                    err_msg=f"{slot}: reversing a pass changed its footprint",
                )
                # The reverse variant starts where the forward one stops, and
                # its heading at that point is the opposite direction of
                # travel -- same geometry, same footprint, reversed motion.
                assert (reverse.entry_pose.x, reverse.entry_pose.y) == (
                    forward.exit_pose.x, forward.exit_pose.y
                )
                assert (reverse.exit_pose.x, reverse.exit_pose.y) == (
                    forward.entry_pose.x, forward.entry_pose.y
                )
                if forward.exit_pose.heading_rad is not None:
                    delta = (
                        reverse.entry_pose.heading_rad - forward.exit_pose.heading_rad
                    )
                    wrapped = (delta + np.pi) % (2 * np.pi) - np.pi
                    assert abs(abs(wrapped) - np.pi) < 1e-6, (
                        f"{slot}: reverse heading {reverse.entry_pose.heading_rad} is not "
                        f"opposite of forward {forward.exit_pose.heading_rad}"
                    )
                checked += 1
    assert checked > 0, "no slot produced a reverse variant at all"


def test_single_point_passes_get_no_reverse_variant():
    """A directionless drop must not be given a fabricated reverse."""

    from cleaning.primitives.variant_builder import reversal_is_meaningful

    mask = _mask("test/259-20260830.png")
    task_set = build_candidate_task_set(mask, _settings(), task_id="test-259")
    single_point = 0
    for target in task_set.targets:
        for plan in target.motion_plans:
            for unit in plan.motion_units:
                lines = unit.geometry.get("path_polylines") or []
                if len(lines) == 1 and len({tuple(map(int, p)) for p in lines[0]}) == 1:
                    single_point += 1
                    allowed, reason = reversal_is_meaningful(unit)
                    assert not allowed and reason == "pass_is_a_single_point"
    assert single_point > 0, "fixture no longer contains a single-point pass"


def test_area_plan_has_more_than_one_mandatory_unit():
    """The area family must really split into multiple sweeps."""

    mask = _mask("test/353-Generate-20260902.png")
    task_set = build_candidate_task_set(mask, _settings(), task_id="test-353")
    multi_pass = [
        plan
        for target in task_set.targets
        for plan in target.motion_plans
        if len(plan.geometry_unit_ids) > 1
    ]
    assert multi_pass, "no plan with more than one mandatory pass was produced"
    widest = max(multi_pass, key=lambda plan: len(plan.geometry_unit_ids))
    print(
        f"\nwidest multi-pass plan: {widest.plan_id} with "
        f"{len(widest.geometry_unit_ids)} mandatory passes, "
        f"{len(widest.motion_units)} units with variants"
    )
    for plan in multi_pass:
        assert all(unit.execution_role == ExecutionRole.REQUIRED.value for unit in plan.motion_units)


def test_fallback_plan_is_executable_and_accounted_like_any_other_plan():
    """The degenerate path must not crash and must be priced like a real plan.

    ``fallback_path_polylines`` arrives in image coordinates while its mask is
    a local crop; treating it as local silently produced a footprint in the
    wrong frame (and used to fail outright on a shape mismatch). The fallback is
    still a real executable program, so it has to carry the same descriptors a
    candidate plan carries -- including its own coverage geometry -- and the
    decision must price it exactly like the exported action sequence does.
    """

    from cleaning.decision.cost_model import ExecutionCostModel
    from cleaning.decision.evaluator import evaluate_decision
    from cleaning.decision.problem_builder import build_decision_problem
    from cleaning.decision.validator import validate_decision
    from cleaning.trajectory.route_exporter import export_trajectory

    config = {
        "action_points": {
            "mode": "hardware_aware",
            "hardware_profile": "PROVISIONAL_SIMULATION_30MM_0P20MM_PER_PX",
            "tool_effective_coverage_diameter_mm": 30.0,
            "deployment_mm_per_px": 0.2,
            "route_overlap_ratio": 0.2,
            "min_actionable_dirt_area_mm2": 8.0,
            "route_processing_max_size": 1024,
            "candidates_enabled": False,
        }
    }
    task_set = build_candidate_task_set(
        _mask("test/204-20260829.png"),
        resolve_action_point_settings(config),
        task_id="test-204-fallback",
    )
    fallback_plans = [
        plan
        for target in task_set.targets
        for plan in target.motion_plans
        if "fallback" in plan.plan_id
    ]
    assert fallback_plans, "disabling candidates must exercise the fallback path"

    for plan in fallback_plans:
        assert plan.motion_units, plan.plan_id
        for unit in plan.motion_units:
            assert unit.geometry_validity.valid, (unit.unit_id, unit.geometry_validity.reasons)
            assert int(unit.coverage_geometry["mask"].sum()) > 0, unit.unit_id
            # Units own no engagement and no hop; the plan and its hops do.
            assert "contact_switch_count" not in unit.raw_descriptors
            assert "transfer_length_px" not in unit.raw_descriptors

    from tests.helpers_micro import solve_with_joint_policy

    model = ExecutionCostModel(50.0, 120.0, 0.4, 0.25, 0.2, 30.0)
    problem = build_decision_problem(task_set, model)
    result, final_problem = solve_with_joint_policy(problem)
    validate_decision(final_problem, result)
    assert result.legal, result.failure_reasons
    result.cost_breakdown = evaluate_decision(final_problem, result)
    payload = export_trajectory(task_set, result, cost_model=model)
    assert payload["action_sequence_time_s"] == pytest.approx(
        result.cost_breakdown["total_s"], rel=0, abs=1e-9
    )
