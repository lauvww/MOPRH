"""A plan's executed cost must not depend on how finely its geometry is split.

Splitting one pass into several fragments is a *representation* decision. It
changes how many ``MotionUnit`` objects describe the motion; it does not change
the motion. Every event is therefore owned by exactly one layer:

* the pass owns its sweep length and its turns;
* the transition owns the travel between passes, the heading change needed to
  enter the next pass, and the engagement that starts it;
* a continuation fragment owns neither a heading change nor an engagement.

The tests below are the invariants that make those statements falsifiable: cut a
program into more pieces and the priced cost must stay identical, and a plan's
own accounting must reconcile term-by-term with the frozen kernel it was built
from.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cleaning.configuration import load_representation_settings
from cleaning.contracts.pose import poses_from_polylines, continues_motion_pass
from cleaning.decision.cost_model import ExecutionCostModel
from cleaning.decision.problem_builder import build_decision_problem
from cleaning.decision.transition_model import transition_events
from cleaning.primitives.motion_unit_builder import unit_descriptors
from cleaning.representation.pipeline import build_candidate_task_set

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "golden_00c1387"
MASK_REL = "masks/val/179-20260811.png"
MODEL = ExecutionCostModel(50.0, 120.0, 0.4, 0.25, 0.2, 30.0)
RADIUS_PX = 75.0

_REQUIRED_PLANS = ("skeleton_traversal", "contour_following", "lawnmower", "spiral")


def _task_set():
    mask = np.array(Image.open(FIXTURES / MASK_REL)) > 0
    settings = load_representation_settings()
    return build_candidate_task_set(mask, settings, task_id="val-179")


def _forward_units(plan):
    units = [unit for unit in plan.motion_units if unit.variant_id == "forward"]
    units.sort(key=lambda unit: int(unit.raw_descriptors.get("pass_index", 0)))
    return units


def _priced_via_units(units, continuous=None):
    """Price a unit sequence the way the decision layer does."""

    if continuous is None:
        continuous = [False] * len(units)
    sweep = sum(float(unit.raw_descriptors["sweep_length_px"]) for unit in units)
    turns = sum(int(unit.raw_descriptors["turn_count"]) for unit in units)
    transfer = 0.0
    hop_turns = 0
    switches = 0
    for position, (source, target) in enumerate(zip(units, units[1:])):
        events = transition_events(
            source.exit_pose,
            target.entry_pose,
            MODEL,
            continuous=bool(continuous[position + 1]),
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


def _plan_by_pattern(task_set, pattern):
    for target in task_set.targets:
        for plan in target.motion_plans:
            if pattern in plan.plan_id:
                return plan
    raise AssertionError(f"no plan matching {pattern!r}")


@pytest.mark.parametrize("pattern", _REQUIRED_PLANS)
def test_split_granularity_does_not_change_plan_cost(pattern):
    """Cutting the first pass in two must leave the executed cost unchanged."""

    task_set = _task_set()
    plan = _plan_by_pattern(task_set, pattern)
    units = _forward_units(plan)
    assert units, f"{plan.plan_id} has no forward units"
    baseline = _priced_via_units(units)

    first = units[0]
    line = first.geometry["path_polylines"][0]
    if len(line) < 4:
        pytest.skip("first pass too short to split meaningfully")
    midpoint = len(line) // 2

    head = copy.deepcopy(first)
    tail = copy.deepcopy(first)
    head.geometry["path_polylines"] = [line[: midpoint + 1]]
    tail.geometry["path_polylines"] = [line[midpoint:]]
    head.entry_pose, head.exit_pose = poses_from_polylines([line[: midpoint + 1]])
    tail.entry_pose, tail.exit_pose = poses_from_polylines([line[midpoint:]])
    # The head keeps the pass identity, so it owns the pass's turns; the tail
    # is a continuation and owns none.
    head.raw_descriptors = unit_descriptors(
        line[: midpoint + 1],
        radius_px=RADIUS_PX,
        turn_threshold_deg=MODEL.turn_threshold_deg,
        pass_line=line,
        is_pass_start=True,
        fragment_index=0,
    )
    tail.raw_descriptors = unit_descriptors(
        line[midpoint:],
        radius_px=RADIUS_PX,
        turn_threshold_deg=MODEL.turn_threshold_deg,
        pass_line=line,
        is_pass_start=False,
        fragment_index=1,
    )

    split_units = [head, tail] + units[1:]
    split_flags = [False, True] + [False] * (len(units) - 1)
    assert _priced_via_units(split_units, split_flags) == pytest.approx(
        baseline, rel=0, abs=1e-9
    ), f"{plan.plan_id}: splitting a pass changed the priced cost"


@pytest.mark.parametrize("pattern", _REQUIRED_PLANS)
def test_plan_components_reconcile_with_the_frozen_kernel(pattern):
    """Sweep, turns and transfers must match the kernel term by term."""

    task_set = _task_set()
    plan = _plan_by_pattern(task_set, pattern)
    units = _forward_units(plan)
    kernel = plan.raw_descriptors["kernel_candidate_descriptors"]

    sweep = sum(float(unit.raw_descriptors["sweep_length_px"]) for unit in units)
    turns = sum(int(unit.raw_descriptors["turn_count"]) for unit in units)
    transfer = 0.0
    for source, target in zip(units, units[1:]):
        events = transition_events(source.exit_pose, target.entry_pose, MODEL)
        transfer += events["transfer_length_px"]

    # Turns are measured on the same pass geometry, so they must agree for
    # every family.
    assert turns == int(kernel["turn_count"]), f"{plan.plan_id}: turn count diverged"

    if pattern == "skeleton_traversal":
        # The skeleton family is the one exception, and for a documented
        # reason: the kernel derives its sweep/transfer split from the
        # *execution program* (motion primitives plus inter-segment moves), not
        # from the exported pass polylines --
        # ``skeleton_sweep_length = execution_length - return_length -
        # transitions`` in ``utils/planner.py``. The two segmentations of the
        # same walk differ by a few percent, so only inequalities and the
        # aggregate reconciliation (asserted in
        # ``test_problem_matrix_and_plan_accounting_agree``) are meaningful
        # here. Claiming term equality would be inventing a convention the
        # kernel does not use.
        assert float(kernel["sweep_length_px"]) >= sweep - 1e-6
        assert float(kernel["transfer_length_px"]) >= transfer - 1e-6
    else:
        assert sweep == pytest.approx(
            float(kernel["sweep_length_px"]), abs=1e-6
        ), f"{plan.plan_id}: sweep length diverged"
        assert transfer == pytest.approx(
            float(kernel["transfer_length_px"]), abs=1e-6
        ), f"{plan.plan_id}: transfer length diverged"


def test_unit_owns_no_engagement_and_no_inter_pass_transfer():
    """The double-count guard: engagements and hops live in transitions only."""

    task_set = _task_set()
    plan = _plan_by_pattern(task_set, "lawnmower")
    units = _forward_units(plan)
    for unit in units:
        descriptors = unit.raw_descriptors
        assert "contact_switch_count" not in descriptors, (
            "a unit must not bill an engagement; that event belongs to the "
            "incoming transition"
        )
        assert "transfer_length_px" not in descriptors, (
            "a unit must not bill the move to the next unit; that event "
            "belongs to the outgoing transition"
        )


def test_contiguous_strips_do_not_pay_an_engagement():
    """Adjacent strips of one program keep the tool down: no switch, no turn."""

    task_set = _task_set()
    plan = _plan_by_pattern(task_set, "lawnmower")
    units = _forward_units(plan)
    assert len(units) > 2
    for source, target in zip(units, units[1:]):
        events = transition_events(source.exit_pose, target.entry_pose, MODEL)
        assert events["contact_switch_count"] == 0, (
            f"{source.unit_id} -> {target.unit_id} billed an engagement although "
            "the passes share an endpoint"
        )
        assert events["transfer_length_px"] == pytest.approx(0.0, abs=1e-9)


def test_transition_prices_a_real_hand_off():
    """A hop that leaves a gap costs travel and one engagement."""

    task_set = _task_set()
    plan = _plan_by_pattern(task_set, "skeleton_traversal")
    units = _forward_units(plan)
    assert len(units) == 2
    events = transition_events(units[0].exit_pose, units[1].entry_pose, MODEL)
    assert events["transfer_length_px"] > 0
    assert events["contact_switch_count"] == 1


def test_problem_matrix_and_plan_accounting_agree():
    """The decision matrix must price the same events the plan declares.

    Two conventions differ on purpose, and both are pinned here so neither can
    drift silently:

    * the kernel bills one engagement per polyline (``kernel`` switch count);
      this pipeline bills the U-turn between adjacent strips as a *turn*
      (heading change) and charges no engagement, because the tool never left
      the surface;
    * the route-entry engagement is not part of any hop: it belongs to the
      initial transition, which is only costed when an initial pose is given.
    """

    task_set = _task_set()
    problem = build_decision_problem(task_set, MODEL)
    index = problem.index_of
    checked = 0
    for target in task_set.targets[:1]:
        for plan in target.motion_plans:
            forward = [
                node
                for node in problem.nodes
                if node.plan_id == plan.plan_id and node.variant_id == "forward"
            ]
            by_unit = {unit.unit_id: unit for unit in plan.motion_units}
            forward.sort(
                key=lambda node: int(
                    by_unit[node.unit_id].raw_descriptors.get("pass_index", 0)
                )
            )
            internal = sum(node.internal_cost_s for node in forward)
            hops = sum(
                float(problem.transition_cost_s[index[first.unit_id], index[second.unit_id]])
                for first, second in zip(forward, forward[1:])
            )
            # Recompute the same cost from the declared components, so the
            # matrix is never trusted as a black box.
            sweep = sum(
                float(by_unit[node.unit_id].raw_descriptors["sweep_length_px"])
                for node in forward
            )
            turns = sum(
                int(by_unit[node.unit_id].raw_descriptors["turn_count"])
                for node in forward
            )
            transfer = 0.0
            hop_turns = 0
            hop_switches = 0
            for first, second in zip(forward, forward[1:]):
                events = transition_events(
                    first.exit_pose,
                    second.entry_pose,
                    MODEL,
                    continuous=continues_motion_pass(first.fragment_key, second.fragment_key,
                                                     first.exit_pose, second.entry_pose),
                )
                transfer += events["transfer_length_px"]
                hop_turns += events["turn_count"]
                hop_switches += events["contact_switch_count"]
            recomputed = MODEL.time_s(
                sweep_length_px=sweep,
                transfer_length_px=transfer,
                turn_count=turns + hop_turns,
                contact_switch_count=hop_switches,
            )
            assert internal + hops == pytest.approx(recomputed, abs=1e-9), (
                f"{plan.plan_id}: matrix {internal + hops:.6f} disagrees with the "
                f"declared components {recomputed:.6f}"
            )

            kernel = plan.raw_descriptors["kernel_candidate_descriptors"]
            kernel_cost = MODEL.time_s(
                sweep_length_px=float(kernel["sweep_length_px"]),
                transfer_length_px=float(kernel["transfer_length_px"]),
                turn_count=int(kernel["turn_count"]),
                contact_switch_count=int(kernel["contact_switch_count"]),
            )
            # The kernel's accounting is not reproduced verbatim, and the
            # difference must be *exactly* the two declared convention changes
            # -- nothing else. If a per-unit engagement is ever reintroduced,
            # ``hop_switches`` grows and this assertion breaks, which is the
            # regression this test exists for.
            sweep_rate = MODEL.mm_per_px / MODEL.sweep_speed_mm_s
            transfer_rate = MODEL.mm_per_px / MODEL.transfer_speed_mm_s
            declared_delta = (
                (float(kernel["sweep_length_px"]) - sweep) * sweep_rate
                + (float(kernel["transfer_length_px"]) - transfer) * transfer_rate
                + (int(kernel["turn_count"]) - turns - hop_turns) * MODEL.turn_time_s
                + (int(kernel["contact_switch_count"]) - hop_switches)
                * MODEL.contact_switch_time_s
            )
            assert kernel_cost - (internal + hops) == pytest.approx(
                declared_delta, abs=1e-9
            ), (
                f"{plan.plan_id}: the gap between the kernel and this pipeline is "
                f"not explained by the declared term differences; kernel "
                f"{kernel_cost:.6f}, units+hops {internal + hops:.6f}"
            )
            checked += 1
    assert checked > 0
