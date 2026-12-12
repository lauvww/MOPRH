"""Discrete structural constraints: plans, mandatory units, direction variants.

Three independent rules, each reported with its own message:

1. every plan group selects exactly ``select_count`` plans, and no plan from
   outside any group may be selected;
2. every geometry slot of a selected plan selects **exactly one** variant --
   so a selected plan executes all of its passes, and no pass twice;
3. no unit of an unselected plan may appear in the selection.

Nothing here evaluates cost or coverage; that is ``coverage_constraints`` and
``evaluator``'s job.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence

from .candidate_evaluator import nodes_by_id


def check_plan_groups(problem, result) -> List[str]:
    """Exactly ``select_count`` plans per group, and no plan from nowhere."""

    errors: List[str] = []
    chosen = set(result.selected_plan_ids)
    known = {node.plan_id for node in problem.nodes}
    unknown = sorted(chosen - known)
    if unknown:
        errors.append(f"unknown selected plan_id values: {unknown}")
    for group in problem.plan_groups:
        picked = [plan_id for plan_id in group.plan_ids if plan_id in chosen]
        if len(picked) != group.select_count_value:
            errors.append(
                f"plan group {group.group_id} (target {group.target_id}) must select exactly "
                f"{group.select_count_value} plan(s); selected {sorted(picked)} of "
                f"{sorted(group.plan_ids)}"
            )
    grouped = {plan_id for group in problem.plan_groups for plan_id in group.plan_ids}
    stray = sorted(chosen - grouped)
    if stray:
        errors.append(f"selected plans are not in any plan group: {stray}")
    return errors


def _slots(plan_nodes: Sequence) -> Dict[str, List]:
    slots: Dict[str, List] = defaultdict(list)
    for node in plan_nodes:
        slots[node.geometry_unit_id].append(node)
    return dict(slots)


def check_mandatory_units(problem, result) -> List[str]:
    """Every pass of a selected plan is executed exactly once (one variant)."""

    errors: List[str] = []
    by_id = nodes_by_id(problem)
    selected = set(result.selected_unit_ids)
    unknown = sorted(selected - set(by_id))
    if unknown:
        errors.append(f"unknown selected unit_id values: {unknown}")

    chosen_plans = set(result.selected_plan_ids)
    for plan_id in sorted(chosen_plans):
        for geometry_unit_id, members in sorted(_slots(problem.nodes_of_plan(plan_id)).items()):
            picked = [node for node in members if node.unit_id in selected]
            if not picked:
                errors.append(
                    f"plan {plan_id} is selected but its mandatory motion unit for "
                    f"geometry {geometry_unit_id} is missing; expected one of "
                    f"{sorted(node.unit_id for node in members)}"
                )
            elif len(picked) > 1:
                errors.append(
                    f"plan {plan_id} geometry {geometry_unit_id} must select exactly one "
                    f"variant; got {sorted(node.variant_id for node in picked)}"
                )

    intruders = sorted(
        unit_id
        for unit_id in selected
        if unit_id in by_id and by_id[unit_id].plan_id not in chosen_plans
    )
    if intruders:
        errors.append(f"units selected from unselected plans: {intruders}")
    return errors


def check_direction_variants(problem, result) -> List[str]:
    """The variant record must describe exactly the selected units."""

    errors: List[str] = []
    by_id = nodes_by_id(problem)
    for unit_id in result.selected_unit_ids:
        node = by_id.get(unit_id)
        if node is None:
            continue
        declared = result.selected_variant_ids.get(unit_id)
        if declared != node.variant_id:
            errors.append(
                f"selected_variant_ids mismatch for unit {unit_id}: declared {declared!r}, "
                f"node variant {node.variant_id!r}"
            )
    expected = set(result.selected_unit_ids) & set(by_id)
    extra = sorted(set(result.selected_variant_ids) - expected)
    if extra:
        errors.append(f"selected_variant_ids has entries for unselected units: {extra}")
    return errors


def check_geometry_validity(problem, result) -> List[str]:
    """Selected units must be executable and must belong to a selectable plan."""

    errors: List[str] = []
    by_id = nodes_by_id(problem)
    for unit_id in result.selected_unit_ids:
        node = by_id.get(unit_id)
        if node is None:
            continue
        if not node.geometry_valid:
            errors.append(
                f"selected unit {unit_id} is geometrically invalid: {node.invalid_reasons}"
            )
        if not node.plan_selectable:
            errors.append(f"selected unit {unit_id} belongs to a plan that cannot be selected")
    return errors


def check_execution_order(problem, result) -> List[str]:
    """The order is a permutation of the selection and every hop is feasible."""

    errors: List[str] = []
    selected = list(result.selected_unit_ids)
    order = list(result.execution_order)
    if len(order) != len(set(order)):
        errors.append("execution_order repeats a unit")
    if set(order) != set(selected):
        errors.append(
            "execution_order must contain each selected unit exactly once; "
            f"missing={sorted(set(selected) - set(order))}, extra={sorted(set(order) - set(selected))}"
        )
    index = problem.index_of
    for first, second in zip(order, order[1:]):
        if first not in index or second not in index:
            continue
        if not problem.transition_feasible[index[first], index[second]]:
            errors.append(f"route transition is infeasible: {first} -> {second}")
    return errors


def constraint_failures(problem, result) -> List[str]:
    """All discrete-structure failures, in a stable order."""

    return (
        check_plan_groups(problem, result)
        + check_mandatory_units(problem, result)
        + check_direction_variants(problem, result)
        + check_geometry_validity(problem, result)
        + check_execution_order(problem, result)
    )
