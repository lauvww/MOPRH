"""One implementation of the decision's five checks, shared by every consumer.

The validator, the action mask and the decoder must not each re-derive what "a
legal decision" means: two implementations drift, and the drift shows up as a
model that believes it is legal while the validator disagrees. This module
therefore owns

1. **route integrity** -- the order is a permutation of the selection and every
   hop is feasible;
2. **plan exclusivity** -- exactly ``select_count`` plans per group;
3. **mandatory units** -- a selected plan executes every geometry slot exactly
   once, so no pass is skipped and none is run twice;
4. **variant uniqueness** -- exactly one direction variant per slot;
5. **coverage** -- the geometric union of the selected footprints must meet the
   declared requirement; a shortfall is reported in pixels, never rounded up.

``PlanCatalog``/``PlanStructure`` are the static part (which plan is offered,
which node belongs to which plan/group/slot); ``JointState`` is the dynamic part
(chosen plans, visited slots, current position). ``allowed_mask`` is a pure
function of the two, so a search state and a decoder state are judged by the
same predicate. Illegal actions are masked out of reach, never merely penalised.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..contracts.geometry import coverage_mask, coverage_origin
from .candidate_evaluator import coverage_union, nodes_by_id
from .coverage_constraints import coverage_failures, node_covers_target


class NoFeasibleDecisionError(ValueError):
    """No legal solution exists for the declared constraints.

    Raised instead of relaxing coverage, dropping a mandatory unit or silently
    switching plans: an infeasible instance is reported as infeasible.
    """


# ---------------------------------------------------------------------------
# Static structure
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlanOption:
    """One plan that survived the structural and coverage gates."""

    plan_id: str
    group_index: int
    #: ``geometry_unit_id -> tuple of executable variant node indices``
    slots: Dict[str, Tuple[int, ...]]


@dataclass(frozen=True)
class GroupOptions:
    group_id: str
    target_id: str
    select_count: int
    options: Tuple[PlanOption, ...]


@dataclass(frozen=True)
class PlanCatalog:
    """Per-group feasible plans plus the reasons the others were withheld."""

    groups: Tuple[GroupOptions, ...]
    rejected: Dict[str, str] = field(default_factory=dict)


def _representatives(problem, slots: Dict[str, List[int]]) -> List:
    representatives = []
    for variants in slots.values():
        first = problem.nodes[variants[0]]
        # Direction variants promise identical footprint geometry. Enforce that
        # promise before one representative gates the whole plan: a scalar
        # self-reported coverage is not evidence of equal geometry.
        for index in variants[1:]:
            other = problem.nodes[index]
            if (
                coverage_origin(first.coverage_geometry)
                != coverage_origin(other.coverage_geometry)
                or not np.array_equal(
                    coverage_mask(first.coverage_geometry),
                    coverage_mask(other.coverage_geometry),
                )
            ):
                raise ValueError(
                    "direction variants disagree on coverage: "
                    f"{first.unit_id}, {other.unit_id}"
                )
        representatives.append(first)
    return representatives


def build_plan_catalog(problem) -> PlanCatalog:
    """Gate every plan once: executable slots, then coverage of its footprints."""

    plan_nodes: Dict[str, List[int]] = {}
    for index, node in enumerate(problem.nodes):
        plan_nodes.setdefault(node.plan_id, []).append(index)

    groups: List[GroupOptions] = []
    rejected: Dict[str, str] = {}
    for group_index, group in enumerate(problem.plan_groups):
        survivors: List[PlanOption] = []
        for plan_id in group.plan_ids:
            slots: Dict[str, List[int]] = {}
            for index in plan_nodes.get(plan_id, ()):
                node = problem.nodes[index]
                slots.setdefault(node.geometry_unit_id, [])
                if (
                    node.geometry_valid
                    and node.plan_selectable
                    and node.entry_pose is not None
                    and node.exit_pose is not None
                ):
                    slots[node.geometry_unit_id].append(index)
            if not slots:
                rejected[plan_id] = "plan has no motion units"
                continue
            empty = sorted(slot for slot, variants in slots.items() if not variants)
            if empty:
                rejected[plan_id] = f"geometry slots without an executable variant: {empty}"
                continue
            representatives = _representatives(problem, slots)
            # A merged plan owns every source target its nodes declare; its
            # representative footprints must satisfy all of their constraints.
            group_targets = {str(group.target_id)}
            for node in (problem.nodes[index] for index in range(len(problem.nodes)) if problem.nodes[index].plan_id == plan_id):
                group_targets.update(str(t) for t in (getattr(node, "coverage_target_ids", ()) or ()))
                if getattr(node, "source_target_ids", ()):
                    group_targets.update(str(t) for t in node.source_target_ids)
            constraints = [
                item
                for item in problem.coverage_constraints
                if str(item["target_id"]) in group_targets
            ]
            _, errors = coverage_failures(constraints, representatives)
            if errors:
                rejected[plan_id] = "; ".join(errors)
                continue
            survivors.append(
                PlanOption(
                    plan_id=plan_id,
                    group_index=group_index,
                    slots={slot: tuple(variants) for slot, variants in slots.items()},
                )
            )
        if not survivors:
            raise NoFeasibleDecisionError(
                f"plan group {group.group_id} (target {group.target_id}) has no "
                f"coverage-feasible plan; rejected: {rejected}"
            )
        groups.append(
            GroupOptions(
                group_id=str(group.group_id),
                target_id=str(group.target_id),
                select_count=int(group.select_count_value),
                options=tuple(survivors),
            )
        )
    return PlanCatalog(groups=tuple(groups), rejected=rejected)


@dataclass(frozen=True)
class PlanStructure:
    """Static joint structure: plan/group/slot membership and eligibility."""

    node_plan: Tuple[int, ...]
    node_group: Tuple[int, ...]
    node_slot: Tuple[int, ...]
    plan_ids: Tuple[str, ...]
    plan_group: Tuple[int, ...]
    plan_slots: Tuple[Tuple[int, ...], ...]
    slot_plan: Tuple[int, ...]
    slot_nodes: Tuple[Tuple[int, ...], ...]
    slot_min_internal: Tuple[float, ...]
    group_plan_count: Tuple[int, ...]
    group_plan_index: Tuple[int, ...]
    node_eligible: np.ndarray
    catalog: PlanCatalog

    @property
    def node_count(self) -> int:
        return len(self.node_plan)

    @property
    def group_count(self) -> int:
        return len(self.catalog.groups)

    @property
    def slot_count(self) -> int:
        return len(self.slot_nodes)

    def plan_min_internal(self, plan_index: int) -> float:
        """Cheapest executable internal cost of one complete plan."""

        return float(sum(self.slot_min_internal[slot] for slot in self.plan_slots[plan_index]))

    def required_slots(self, chosen: Sequence[int]) -> Tuple[int, ...]:
        slots: List[int] = []
        for plan_index in chosen:
            if plan_index >= 0:
                slots.extend(self.plan_slots[plan_index])
        return tuple(slots)


def build_plan_structure(problem, catalog: Optional[PlanCatalog] = None) -> PlanStructure:
    """Index the problem once, in the shape the mask and the decoder both need."""

    catalog = build_plan_catalog(problem) if catalog is None else catalog
    plan_ids = tuple(
        option.plan_id for group in catalog.groups for option in group.options
    )
    plan_index = {plan_id: index for index, plan_id in enumerate(plan_ids)}
    plan_group: List[int] = []
    group_plan_index: List[int] = []
    for group_index, group in enumerate(catalog.groups):
        for option_index, _ in enumerate(group.options):
            plan_group.append(group_index)
            group_plan_index.append(option_index)
    group_plan_count = tuple(len(group.options) for group in catalog.groups)

    slot_id: Dict[Tuple[str, str], int] = {}
    slot_nodes: List[Tuple[int, ...]] = []
    slot_plan: List[int] = []
    plan_slots: List[List[int]] = [[] for _ in plan_ids]
    for group in catalog.groups:
        for option in group.options:
            p = plan_index[option.plan_id]
            for geometry_unit_id in sorted(option.slots):
                slot = slot_id.get((option.plan_id, geometry_unit_id))
                if slot is None:
                    slot = len(slot_nodes)
                    slot_id[(option.plan_id, geometry_unit_id)] = slot
                    slot_nodes.append(tuple(option.slots[geometry_unit_id]))
                    slot_plan.append(p)
                    plan_slots[p].append(slot)

    node_count = len(problem.nodes)
    node_plan = [-1] * node_count
    node_group = [-1] * node_count
    node_slot = [-1] * node_count
    for slot, variants in enumerate(slot_nodes):
        for index in variants:
            node_slot[index] = slot
            node_plan[index] = slot_plan[slot]
            node_group[index] = plan_group[slot_plan[slot]]
    node_eligible = np.asarray([index >= 0 for index in node_plan], dtype=bool)
    slot_min_internal = tuple(
        min(float(problem.nodes[index].internal_cost_s) for index in variants)
        for variants in slot_nodes
    )
    return PlanStructure(
        node_plan=tuple(node_plan),
        node_group=tuple(node_group),
        node_slot=tuple(node_slot),
        plan_ids=plan_ids,
        plan_group=tuple(plan_group),
        plan_slots=tuple(tuple(slots) for slots in plan_slots),
        slot_plan=tuple(slot_plan),
        slot_nodes=tuple(slot_nodes),
        slot_min_internal=slot_min_internal,
        group_plan_count=group_plan_count,
        group_plan_index=tuple(group_plan_index),
        node_eligible=node_eligible,
        catalog=catalog,
    )


# ---------------------------------------------------------------------------
# Dynamic state and its mask
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class JointState:
    """A partial decision: chosen plans, executed slots and the current node."""

    order: Tuple[int, ...] = ()
    chosen: Tuple[int, ...] = ()
    visited_slots: frozenset = frozenset()
    current: Optional[int] = None
    cost: float = 0.0
    log_probability: float = 0.0


def initial_state(structure: PlanStructure) -> JointState:
    return JointState(chosen=(-1,) * structure.group_count)


def is_complete(structure: PlanStructure, state: JointState) -> bool:
    """Every group chose a plan and every slot of every chosen plan ran."""

    if len(state.chosen) != structure.group_count:
        return False
    if any(plan_index < 0 for plan_index in state.chosen):
        return False
    required = set(structure.required_slots(state.chosen))
    return required.issubset(state.visited_slots)


def allowed_mask(structure: PlanStructure, problem, state: JointState) -> np.ndarray:
    """Boolean mask over nodes: which action is legal right now."""

    mask = structure.node_eligible.copy()
    if not mask.any():
        return mask
    visited = state.visited_slots
    for index in np.flatnonzero(mask):
        plan_index = structure.node_plan[index]
        if state.chosen[structure.node_group[index]] not in (-1, plan_index):
            mask[index] = False
            continue
        if structure.node_slot[index] in visited:
            mask[index] = False
    if state.current is not None and mask.any():
        mask &= problem.transition_feasible[state.current]
    return mask


def action_cost(problem, state: JointState, action: int) -> float:
    """The exact time this action adds: internal + initial or directed hop."""

    cost = float(problem.nodes[action].internal_cost_s)
    if state.current is None:
        if problem.initial_cost_s is not None:
            cost += float(problem.initial_cost_s[action])
    else:
        cost += float(problem.transition_cost_s[state.current, action])
    return cost


def advance(
    structure: PlanStructure,
    problem,
    state: JointState,
    action: int,
    *,
    log_probability: float = 0.0,
) -> JointState:
    """Apply one legal action, committing its plan and its slot."""

    plan_index = structure.node_plan[action]
    group_index = structure.node_group[action]
    chosen = state.chosen
    if chosen[group_index] == -1:
        chosen = chosen[:group_index] + (plan_index,) + chosen[group_index + 1 :]
    return JointState(
        order=state.order + (int(action),),
        chosen=chosen,
        visited_slots=state.visited_slots | {structure.node_slot[action]},
        current=int(action),
        cost=state.cost + action_cost(problem, state, action),
        log_probability=state.log_probability + float(log_probability),
    )


# ---------------------------------------------------------------------------
# The five checks, as pure judges over a finished DecisionResult
# ---------------------------------------------------------------------------


def _slots(plan_nodes: Sequence) -> Dict[str, List]:
    slots: Dict[str, List] = {}
    for node in plan_nodes:
        slots.setdefault(node.geometry_unit_id, []).append(node)
    return slots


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


def check_merge_exclusivity(problem, result) -> List[str]:
    """A merged plan and the targets it merges are mutually exclusive.

    Sweeping two adjacent targets as one plan and *also* sweeping one of them
    separately executes the shared ground twice. That is not a cost preference,
    it is a contradiction: the merged plan already claims those pixels. The two
    are therefore alternatives, and selecting both is an error.

    Target membership is read from the node's claimed targets (``target_id``
    plus ``coverage_target_ids`` / ``source_target_ids``); no second notion of
    "which target a plan covers" is introduced here.
    """

    errors: List[str] = []
    by_id = nodes_by_id(problem)
    selected_plans = set(result.selected_plan_ids)
    groups = [
        [str(target_id) for target_id in group]
        for group in list(getattr(result, "merged_target_groups", []) or [])
    ]
    for group in groups:
        if len(group) < 2:
            errors.append(f"merged_target_groups entry {group} lists fewer than two targets")
            continue
        if len(group) != len(set(group)):
            errors.append(f"merged_target_groups entry {group} lists a target twice")
    if not groups:
        return errors

    def claimed(node) -> set:
        values = {str(node.target_id)}
        values.update(str(t) for t in (getattr(node, "coverage_target_ids", ()) or ()))
        values.update(str(t) for t in (getattr(node, "source_target_ids", ()) or ()))
        return values

    for group in groups:
        group_set = set(group)
        claimants: Dict[str, set] = {}
        for unit_id in result.selected_unit_ids:
            node = by_id.get(unit_id)
            if node is None:
                continue
            touched = claimed(node) & group_set
            if not touched:
                continue
            identity = str(getattr(node, "program_id", "") or node.plan_id)
            claimants.setdefault(identity, set()).update(touched)
        if len(claimants) > 1:
            errors.append(
                "merged target group "
                f"{group} is selected together with a separate plan; claimants: "
                f"{ {key: sorted(value) for key, value in sorted(claimants.items())} }"
            )
    return errors


def check_decomposition_coverage(problem, result) -> List[str]:
    """A decomposed target's selected units must cover the target's requirement.

    Decomposition is an *organisation* of the same target, so it does not relax
    the coverage requirement: the union of a decomposed plan's footprints has to
    meet the same constraint the whole-region plan meets. The check reuses the
    same ``coverage_failures`` the validator runs, restricted to targets the
    decision declared decomposed -- it is a projection, not a second rule.
    """

    errors: List[str] = []
    decomposed = dict(getattr(result, "selected_decompositions", {}) or {})
    active = sorted(
        target_id
        for target_id, mode in decomposed.items()
        if str(mode) != "whole"
    )
    if not active:
        return errors
    by_id = nodes_by_id(problem)
    selected = [
        by_id[unit_id] for unit_id in result.selected_unit_ids if unit_id in by_id
    ]
    for target_id in active:
        constraints = [
            item
            for item in problem.coverage_constraints
            if str(item.get("target_id", "")) == target_id
        ]
        if not constraints:
            continue
        applicable = [node for node in selected if node_covers_target(node, target_id)]
        _statuses, failures = coverage_failures(constraints, applicable)
        for failure in failures:
            errors.append(f"decomposed target {target_id}: {failure}")
    return errors


def constraint_failures(problem, result) -> List[str]:
    """All discrete-structure failures, in a stable order."""

    return (
        check_plan_groups(problem, result)
        + check_mandatory_units(problem, result)
        + check_direction_variants(problem, result)
        + check_geometry_validity(problem, result)
        + check_execution_order(problem, result)
        + check_program_provenance(problem, result)
        + check_merge_exclusivity(problem, result)
        + check_decomposition_coverage(problem, result)
    )


def check_program_provenance(problem, result) -> List[str]:
    """Every original target is owned by exactly one program, consistently.

    A result built from the joint policy carries its ``motion_programs`` (the
    pure-data specs), ``generated_plans`` (the instantiated programs) and
    ``generated_geometry_reference``.  The check enforces:

    * every declared source target set is claimed by at most one program -- a
      target registered twice is a contradiction, even when the two programs
      happen to be geometry-identical;
    * every original target that requires coverage is owned by a program;
    * if the result carries generated plans, every selected plan belongs to a
      declared program, every program with generated plans owns at least one
      selected plan, and the program's declared source targets agree with its
      generated component targets.
    """

    errors: List[str] = []
    programs = list(getattr(result, "motion_programs", ()) or ())
    generated = dict(getattr(result, "generated_plans", {}) or {})
    references = dict(getattr(result, "generated_geometry_reference", {}) or {})
    if not programs and not generated and not references:
        # Even without explicit program specs, a decision whose selected nodes
        # belong to two different programs for one target is contradictory.
        node_owners: dict = {}
        for unit_id in result.selected_unit_ids:
            node = next((item for item in problem.nodes if item.unit_id == unit_id), None)
            if node is None or not str(getattr(node, "program_id", "")):
                continue
            claimed = {str(node.target_id)}
            claimed.update(str(t) for t in (getattr(node, "source_target_ids", ()) or ()))
            for target in claimed:
                node_owners.setdefault(target, set()).add(str(node.program_id))
        for target, owner_ids in sorted(node_owners.items()):
            if len(owner_ids) > 1:
                errors.append(
                    f"target {target!r} is claimed by more than one program: {sorted(owner_ids)}"
                )
        return errors

    known_targets = {
        str(item.get("target_id", ""))
        for item in getattr(problem, "coverage_constraints", ())
    }
    known_targets.update(str(node.target_id) for node in problem.nodes)
    known_targets.update(
        str(t)
        for node in problem.nodes
        for t in (getattr(node, "source_target_ids", ()) or ())
    )
    known_targets.discard("")

    declared: Dict[str, List[str]] = {}
    for program in programs:
        program_id = str(getattr(program, "program_id", ""))
        if not program_id:
            errors.append("motion_programs contains a program without program_id")
            continue
        if program_id in declared:
            errors.append(f"motion_programs lists program {program_id!r} twice")
            continue
        sources = [str(t) for t in (getattr(program, "source_target_ids", ()) or ())]
        if not sources:
            errors.append(f"motion program {program_id!r} declares no source targets")

        declared[program_id] = sources
    for program_id, program in generated.items():
        program_id = str(program_id)
        sources = [str(t) for t in (getattr(program, "source_target_ids", ()) or ())]
        if program_id not in declared:
            declared[program_id] = sources
        elif sorted(declared[program_id]) != sorted(sources):
            errors.append(
                f"program {program_id!r} source targets disagree between motion_programs "
                f"{sorted(declared[program_id])} and generated_plans {sorted(sources)}"
            )
    for program_id, reference in references.items():
        program_id = str(program_id)
        sources = [str(t) for t in (reference.get("source_target_ids", ()) or ())]
        if program_id not in declared:
            declared[program_id] = sources
        elif sorted(declared[program_id]) != sorted(sources):
            errors.append(
                f"program {program_id!r} source targets disagree between motion_programs "
                f"{sorted(declared[program_id])} and generated_geometry_reference {sorted(sources)}"
            )
    if not declared:
        return errors

    owners: Dict[str, List[str]] = {}
    for program_id, sources in declared.items():
        if len(sources) != len(set(sources)):
            errors.append(f"program {program_id!r} lists a source target twice: {sources}")
        unknown = sorted(set(sources) - known_targets)
        if unknown:
            errors.append(f"program {program_id!r} claims unknown targets: {unknown}")
        for target in sources:
            owners.setdefault(target, []).append(program_id)
    for target, program_ids in sorted(owners.items()):
        if len(program_ids) > 1:
            errors.append(
                f"target {target!r} is claimed by more than one program: {sorted(program_ids)}"
            )
    unowned = sorted(target for target in known_targets if target not in owners)
    if unowned:
        errors.append(f"targets with no owning program: {unowned}")

    generated_plan_owner: Dict[str, str] = {}
    for program_id, program in generated.items():
        program_id = str(program_id)
        for component in getattr(program, "components", ()):
            plan = getattr(component, "plan", None)
            if plan is not None:
                generated_plan_owner[str(plan.plan_id)] = program_id
        declared_sources = sorted(declared.get(program_id, []))
        actual_sources = sorted(
            {
                str(t)
                for component in getattr(program, "components", ())
                for t in (getattr(component, "target_ids", ()) or ())
            }
        )
        if actual_sources and actual_sources != declared_sources:
            errors.append(
                f"generated program {program_id!r} component targets {actual_sources} "
                f"disagree with declared source targets {declared_sources}"
            )
    if generated:
        selected_plans = set(str(plan_id) for plan_id in result.selected_plan_ids)
        stray = sorted(selected_plans - set(generated_plan_owner))
        if stray:
            errors.append(f"selected plans belong to no generated program: {stray}")
        for program_id in sorted(generated):
            plans = [
                plan_id
                for plan_id, owner in generated_plan_owner.items()
                if owner == program_id
            ]
            if plans and not any(plan_id in selected_plans for plan_id in plans):
                errors.append(f"program {program_id!r} generated plans but selected none")

    by_id = nodes_by_id(problem)
    for unit_id in result.selected_unit_ids:
        node = by_id.get(unit_id)
        if node is None:
            continue
        unit_program = str(getattr(node, "program_id", ""))
        if unit_program and unit_program not in declared:
            errors.append(
                f"selected unit {unit_id} belongs to undeclared program {unit_program!r}"
            )
    return errors


def coverage_shortfall(problem, result) -> Dict[str, int]:
    """Uncovered pixels of each constraint's required mask, per constraint.

    This is a raw geometric fact -- "the union of the selected footprints leaves
    N required pixels untouched" -- not a verdict. Satisfaction is still judged
    against the constraint's own declared ``minimum_fraction``, so a non-zero
    shortfall is normal and must never be compared to zero by a caller.
    """

    by_id = nodes_by_id(problem)
    selected = [by_id[unit_id] for unit_id in result.selected_unit_ids if unit_id in by_id]
    shortfall: Dict[str, int] = {}
    for constraint in problem.coverage_constraints:
        constraint_id = str(constraint.get("constraint_id", "coverage"))
        target_id = str(constraint.get("target_id", ""))
        geometry = constraint.get("required_geometry")
        if not isinstance(geometry, dict) or "mask" not in geometry:
            shortfall[constraint_id] = 0
            continue
        applicable = [node for node in selected if node.target_id == target_id]
        union = coverage_union(applicable, geometry)
        missing = np.logical_and(coverage_mask(geometry), np.logical_not(union))
        shortfall[constraint_id] = int(missing.sum())
    return shortfall


# ---------------------------------------------------------------------------
# Rollout legality for the single joint motion policy
# ---------------------------------------------------------------------------
#
# The business rules of the joint rollout live here once: which organization
# may claim which targets, which primitives/parameter records are admissible for
# the current draft, which generated slots may run next, and when FINISH is
# legal.  ``action_generator`` only enumerates what these predicates allow and
# ``action_executor`` only applies what they allow: no second copy exists in
# the network, mask or validator.


def _draft_payloads(context, draft) -> List[Dict[str, Any]]:
    payload = []
    for component in draft.components:
        coverage = component.coverage
        if coverage is None and component.waiting:
            # Residual demand after a contour is derived from the chosen
            # contour footprint; its optimistic upper bound is the target mask.
            requirement = context.requirements.get(str(component.target_id))
            if requirement is not None:
                from cleaning.contracts.geometry import coverage_geometry

                coverage = coverage_geometry(
                    requirement["mask"], requirement["origin_xy"]
                )
        elif coverage is None and component.region_override is not None:
            requirement = context.requirements.get(str(component.target_id))
            coverage = context.probe.scope_coverage_upper_bound(
                component.scope_key,
                component.target_id,
                target_ids=component.target_ids,
                decomposition=component.decomposition,
                part_id=component.part_id,
                region_override=component.region_override,
                requirement_mask=None if requirement is None else requirement["mask"],
            )
        if coverage is None:
            # Optimistic upper bound for a still-pending component: the union
            # of every feasible parameter's coverage record for its scope.
            coverage = context.probe.scope_coverage_upper_bound(
                component.scope_key,
                component.target_id,
                target_ids=component.target_ids,
                decomposition=component.decomposition,
                part_id=component.part_id,
            )
        payload.append(
            {
                "target_id": component.target_id,
                "targets_by_id": list(component.target_ids),
                "coverage": coverage,
            }
        )
    return payload


def draft_coverage_completable(context, draft, *, optimistic: bool = True) -> bool:
    """Whether the draft's chosen/available coverage can meet requirements."""

    payloads = _draft_payloads(context, draft)
    if not payloads:
        return False
    verdicts = program_covers_targets(context, payloads)
    return all(verdicts.values())


def draft_has_feasible_primitives(context, draft) -> bool:
    """Every draft component must have at least one feasible primitive record."""

    for component in draft.components:
        if component.complete or component.waiting:
            continue
        if not component_parameter_records(context, component):
            return False
    return True


def organization_is_legal(context, organization: str, **payload) -> bool:
    """Whether an organisation action may be taken in ``context``."""

    if context.draft is not None:
        return False
    if str(organization) == "whole":
        target_id = str(payload.get("target_id", ""))
        return target_id in context.domain.targets and target_id not in context.owned_targets
    if str(organization) == "decomposition":
        target_id = str(payload.get("target_id", ""))
        decomposition_id = str(payload.get("decomposition_id", ""))
        if target_id in context.owned_targets or target_id not in context.domain.targets:
            return False
        target = context.domain.targets[target_id]
        record = next(
            (
                item
                for item in target.decompositions
                if str(item.get("decomposition_id")) == decomposition_id
                and len(item.get("parts", ())) >= 2
            ),
            None,
        )
        if record is None:
            return False
        from .planning_context import draft_from_organization

        draft = draft_from_organization(
            context,
            "decomposition",
            {"target_id": target_id, "decomposition_id": decomposition_id},
        )
        return draft_has_feasible_primitives(context, draft) and draft_coverage_completable(
            context, draft
        )
    if str(organization) == "merge":
        merge_id = str(payload.get("merge_id", ""))
        merge = next(
            (item for item in context.domain.merges if item.merge_id == merge_id), None
        )
        if merge is None:
            return False
        if not all(target_id not in context.owned_targets for target_id in merge.target_ids):
            return False
        from .planning_context import draft_from_organization

        draft = draft_from_organization(context, "merge", {"merge_id": merge_id})
        return draft_has_feasible_primitives(context, draft) and draft_coverage_completable(
            context, draft
        )
    return False


def primitive_is_legal(context, component, primitive: str) -> bool:
    """Whether the component has feasible records for ``primitive`` that can
    still complete the draft's coverage requirement."""

    if component.primitive or component.waiting:
        return False
    if component.fixed_primitive and str(primitive) != component.fixed_primitive:
        return False
    declared = component_parameter_records(context, component).get(str(primitive), ())
    if not declared:
        return False
    draft = context.draft
    if draft is None:
        return True
    for family, parameters, probe in context.probe.iter_feasible_records(
        component.scope_key,
        component.target_id,
        target_ids=component.target_ids,
        decomposition=component.decomposition,
        part_id=component.part_id,
        region_override=component.region_override,
        primitive=str(primitive),
    ):
        if _geometry_completion_ok(context, draft, component, family, parameters):
            return True
    return False


def _geometry_completion_ok(context, draft, component, primitive: str, parameters: Dict[str, Any]) -> bool:
    """Coverage completability if ``component`` takes ``(primitive, parameters)``.

    Later pending components contribute their optimistic upper bound; the last
    pending component is therefore judged exactly on the real chosen coverage.
    """

    probe = context.probe.probe(
        component.scope_key,
        component.target_id,
        primitive,
        parameters,
        target_ids=component.target_ids,
        decomposition=component.decomposition,
        part_id=component.part_id,
        region_override=component.region_override,
    )
    if not probe["feasible"]:
        return False
    from .planning_context import DraftComponent

    candidate = DraftComponent(
        component_id=component.component_id,
        organization=component.organization,
        target_id=component.target_id,
        target_ids=component.target_ids,
        decomposition=component.decomposition,
        part_id=component.part_id,
        primitive=primitive,
        parameters=parameters,
        coverage=probe["coverage"],
        fixed_primitive=component.fixed_primitive,
        region_override=component.region_override,
        waits_for=component.waits_for,
    )
    payloads = []
    for item in draft.components:
        if item.component_id == component.component_id:
            payloads.append(
                {
                    "target_id": candidate.target_id,
                    "targets_by_id": list(candidate.target_ids),
                    "coverage": candidate.coverage,
                }
            )
            continue
        if item.part_id == "residual" and draft.decomposition == "contour_residual" and not _contour_component_complete(draft):
            # The residual only cleans what the chosen contour footprint left;
            # its achievable coverage is an exact subset of the target mask,
            # so the optimistic bound is the target requirement itself.
            if item.coverage is None:
                requirement = context.requirements.get(str(item.target_id))
                if requirement is None:
                    payloads.append({"target_id": item.target_id, "targets_by_id": list(item.target_ids), "coverage": None})
                else:
                    from cleaning.contracts.geometry import coverage_geometry

                    payloads.append(
                        {
                            "target_id": item.target_id,
                            "targets_by_id": list(item.target_ids),
                            "coverage": coverage_geometry(requirement["mask"], requirement["origin_xy"]),
                        }
                    )
                continue
        coverage = item.coverage
        if coverage is None:
            requirement = context.requirements.get(str(item.target_id))
            coverage = context.probe.scope_coverage_upper_bound(
                item.scope_key,
                item.target_id,
                target_ids=item.target_ids,
                decomposition=item.decomposition,
                part_id=item.part_id,
                region_override=item.region_override,
                requirement_mask=None if requirement is None else requirement["mask"],
            )
        payloads.append(
            {
                "target_id": item.target_id,
                "targets_by_id": list(item.target_ids),
                "coverage": coverage,
            }
        )
    verdicts = program_covers_targets(context, payloads)
    return all(verdicts.values())


def component_parameter_records(context, component) -> Dict[str, List[Dict[str, Any]]]:
    """Feasible parameter records of one draft component (probed for real)."""

    primitive_hint = component.fixed_primitive
    return context.probe.parameter_records(
        component.scope_key,
        component.target_id,
        target_ids=component.target_ids,
        decomposition=component.decomposition,
        part_id=component.part_id,
        region_override=component.region_override,
        primitives=(primitive_hint,) if primitive_hint else None,
    )


def geometry_is_legal(context, component, parameters: Dict[str, Any]) -> bool:
    """Whether ``parameters`` is a feasible record that keeps coverage completable."""

    if not component.primitive or component.waiting:
        return False
    declared = component_parameter_records(context, component).get(component.primitive, ())
    if not any(dict(record) == dict(parameters) for record in declared):
        return False
    probe = context.probe.probe(
        component.scope_key,
        component.target_id,
        component.primitive,
        dict(parameters),
        target_ids=component.target_ids,
        decomposition=component.decomposition,
        part_id=component.part_id,
        region_override=component.region_override,
    )
    if not probe["feasible"]:
        return False
    draft = context.draft
    if draft is None:
        return True
    return _geometry_completion_ok(
        context, draft, component, component.primitive, dict(parameters)
    )


def slot_variant_is_legal(context, slot, variant_id: str) -> bool:
    """Whether one generated slot variant may run next."""

    if slot.executed:
        return False
    if str(variant_id) not in slot.variants:
        return False
    node = slot.variants[str(variant_id)]
    if not bool(getattr(node, "geometry_valid", True)):
        return False
    if node.entry_pose is None or node.exit_pose is None:
        return False
    if context.current_node is None:
        return True
    return hop_is_feasible(context.current_node, node)


def hop_is_feasible(current_node, next_node) -> bool:
    """Whether a generated unit can follow another one under ordinary transfer.

    Newly generated units never existed in the static candidate problem, so the
    hop is judged on real geometry: the successor must be valid with explicit
    entry/exit poses, and the predecessor must expose its exit pose.  Declared
    cross-gap contact connections remain upstream facts in the planning domain;
    ordinary inter-unit motion is priced as a transfer by the transition model.
    """

    if not bool(getattr(next_node, "geometry_valid", False)):
        return False
    if next_node.entry_pose is None or next_node.exit_pose is None:
        return False
    if current_node is None:
        return True
    return current_node.exit_pose is not None


def legal_slot_variants(context, slot) -> List[str]:
    return [
        variant_id
        for variant_id in sorted(slot.variants)
        if slot_variant_is_legal(context, slot, variant_id)
    ]


def finish_is_legal(context) -> bool:
    return context.is_complete()


def legal_organization_actions(context) -> List[Tuple[str, Dict[str, Any]]]:
    """Every legal ``SELECT_ORGANIZATION`` choice, in stable order."""

    if context.draft is not None:
        return []
    choices: List[Tuple[str, Dict[str, Any]]] = []
    for target_id in sorted(context.domain.targets):
        if target_id not in context.owned_targets:
            choices.append(("whole", {"target_id": target_id, "decomposition_id": ""}))
        for item in context.domain.targets[target_id].decompositions:
            if target_id in context.owned_targets:
                continue
            if len(item.get("parts", ())) >= 2:
                choices.append(
                    (
                        "decomposition",
                        {
                            "target_id": target_id,
                            "decomposition_id": str(item.get("decomposition_id", "")),
                        },
                    )
                )
    for merge in context.domain.merges:
        if all(target_id not in context.owned_targets for target_id in merge.target_ids):
            choices.append(("merge", {"merge_id": merge.merge_id}))
    return choices


def legal_primitive_actions(context) -> List[Tuple[str, str]]:
    """``(component_id, primitive)`` legal for the current draft."""

    if context.draft is None:
        return []
    component = context.draft.pending()
    if component is None:
        return []
    if component.primitive:
        return []
    records = component_parameter_records(context, component)
    return [(component.component_id, primitive) for primitive in sorted(records)]


def legal_geometry_actions(context) -> List[Tuple[str, str, Dict[str, Any]]]:
    """``(component_id, primitive, parameters)`` legal for the current draft."""

    if context.draft is None:
        return []
    component = context.draft.pending()
    if component is None or not component.primitive or component.parameters is not None:
        return []
    records = component_parameter_records(context, component).get(component.primitive, ())
    return [
        (component.component_id, component.primitive, dict(record))
        for record in records
    ]


def legal_next_unit_actions(context) -> List[Tuple[str, str]]:
    """``(slot_id, variant_id)`` legal to execute next."""

    choices: List[Tuple[str, str]] = []
    for slot in context.pending_slots():
        for variant_id in legal_slot_variants(context, slot):
            choices.append((slot.slot_id, variant_id))
    return choices


def program_covers_targets(
    context, components: Sequence[Dict[str, Any]]
) -> Dict[str, bool]:
    """Whether chosen component coverage meets every affected requirement.

    ``components`` carry a tight ``coverage`` record plus ``targets_by_id``.
    The arithmetic is the same ``evaluate_coverage`` the validator runs, in each
    target's own requirement frame, over the context's executed footprints plus
    the candidate components' footprints.
    """

    from .coverage_constraints import evaluate_coverage

    source_targets = sorted(
        {
            str(target)
            for item in components
            for target in (item.get("targets_by_id") or [item.get("target_id")])
            if target
        }
    )
    verdicts: Dict[str, bool] = {}

    class _UnionNode:
        def __init__(self, unit_id: str, target_id: str, coverage_geometry):
            self.unit_id = unit_id
            self.target_id = target_id
            self.coverage_geometry = coverage_geometry

    for target_id in source_targets:
        requirement = context.requirements.get(target_id)
        if requirement is None:
            verdicts[target_id] = True
            continue
        extra = [
            item["coverage"]
            for item in components
            if item.get("coverage") is not None
            and target_id in (item.get("targets_by_id") or [item.get("target_id")])
        ]
        union = context.covered_union_for(target_id, extra)
        node = _UnionNode(
            f"union:{target_id}",
            target_id,
            {
                "kind": "tool_footprint_mask",
                "mask": union,
                "origin_xy": [
                    int(requirement["origin_xy"][0]),
                    int(requirement["origin_xy"][1]),
                ],
            },
        )
        status = evaluate_coverage(
            {
                "constraint_id": requirement["constraint_id"],
                "target_id": target_id,
                "minimum_fraction": requirement["minimum_fraction"],
                "required_geometry": {
                    "mask": requirement["mask"],
                    "origin_xy": list(requirement["origin_xy"]),
                },
            },
            [node],
        )
        verdicts[target_id] = bool(status["satisfied"])
    return verdicts


def draft_components_payload(context, draft) -> List[Dict[str, Any]]:
    """Pure-data description of a draft's components for coverage checks."""

    payload = []
    for component in draft.components:
        targets = list(component.target_ids)
        payload.append(
            {
                "target_id": component.target_id,
                "targets_by_id": targets,
                "coverage": component.coverage,
            }
        )
    return payload


def organization_completable(context, draft) -> bool:
    """Whether the draft's selected component coverage can still meet coverage.

    Uses the real chosen coverage records plus executed footprints; a candidate
    state whose achievable coverage is below a requirement is masked out before
    it becomes an action.
    """

    payloads = draft_components_payload(context, draft)
    if not payloads:
        return False
    verdicts = program_covers_targets(context, payloads)
    return all(verdicts.values())


def _contour_component_complete(draft) -> bool:
    for item in draft.components:
        if item.part_id == "contour":
            return item.complete
    return False
