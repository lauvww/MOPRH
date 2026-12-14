"""Bounded joint search over plans, mandatory slots, directions and open order.

One objective is used throughout: executed internal + directed transfer + start
time. The search is a beam over :class:`JointState`; its masks, plan gating,
mandatory-slot completion and termination are read from
:mod:`cleaning.decision.constraint_manager`, i.e. the same predicate the neural
decoder and the validator use. The admissible *internal-only* completion bound
accounts for every pass still required, not just the next hop, so a state is
never pruned for work it has not done yet.

Beam truncation makes this a heuristic, not an optimality certificate. The
result is judged by ``validate_decision`` and re-priced by
``evaluate_decision`` before it is returned.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import List, Optional, Tuple

import numpy as np

from ..configuration import config_root, load_yaml
from .constraint_manager import (
    JointState,
    NoFeasibleDecisionError,
    PlanStructure,
    action_cost,
    advance,
    allowed_mask,
    build_plan_structure,
    coverage_shortfall,
    initial_state,
    is_complete,
)
from .contracts.decision_result import DecisionResult
from .evaluator import evaluate_decision
from .route_refinement import improve_order
from .validator import validate_decision


@dataclass(frozen=True)
class JointSearchSettings:
    """Search budget. Loaded from ``configs/decision.yaml``, never tuned on tests."""

    beam_width: int
    proposals_per_source: int
    seed: int

    def __post_init__(self) -> None:
        if self.beam_width < 1 or self.proposals_per_source < 1:
            raise ValueError("beam width and proposal count must be positive")

    @classmethod
    def load(cls) -> "JointSearchSettings":
        from ..configuration import load_yaml as _load_yaml

        section = _load_yaml(config_root() / "baseline_fixed_geometry.yaml")["joint_search"]
        return cls(
            beam_width=int(section["beam_width"]),
            proposals_per_source=int(section["proposals_per_source"]),
            seed=int(section["seed"]),
        )


@dataclass(frozen=True)
class _Beam:
    """A partial route plus the admissibility bound that ranks it."""

    state: JointState
    remaining_internal: float

    @property
    def bound(self) -> float:
        return float(self.state.cost + self.remaining_internal)


def _group_plan_lists(structure: PlanStructure) -> List[List[int]]:
    """Plan indices per group, in the catalog's declared order."""

    groups: List[List[int]] = [[] for _ in range(structure.group_count)]
    for plan_index, group_index in enumerate(structure.plan_group):
        groups[group_index].append(plan_index)
    return groups


def _group_minima(structure: PlanStructure) -> Tuple[float, ...]:
    """Cheapest complete plan per group: the root's completion bound."""

    return tuple(
        min(structure.plan_min_internal(plan) for plan in plans)
        for plans in _group_plan_lists(structure)
    )


def solve_joint(
    problem,
    settings: JointSearchSettings,
    *,
    model_id: str,
    expand_cap: Optional[int] = None,
    refine_order: bool = False,
):
    """Beam search selecting complete plans, one variant per slot, one order."""

    started = perf_counter()
    structure = build_plan_structure(problem)
    group_min = _group_minima(structure)
    plans_per_group = _group_plan_lists(structure)
    cap = 2 * settings.proposals_per_source if expand_cap is None else int(expand_cap)

    root = initial_state(structure)
    frontier = [_Beam(root, float(sum(group_min)))]
    best: Optional[JointState] = None
    expanded = 0
    truncations = 0
    depth = 0
    # An upper bound on route length: each group runs exactly one plan, so the
    # longest possible completion is the sum of the largest plan in each group.
    maximum_depth = sum(
        max(len(structure.plan_slots[plan_index]) for plan_index in plans)
        for plans in plans_per_group
    )

    while frontier and depth < maximum_depth:
        depth += 1
        children = {}
        for beam in frontier:
            mask = allowed_mask(structure, problem, beam.state)
            candidates = np.flatnonzero(mask)
            if not len(candidates):
                continue
            ranked = sorted(
                (int(index) for index in candidates),
                key=lambda index: (
                    beam.state.cost
                    + action_cost(problem, beam.state, index)
                    - structure.slot_min_internal[structure.node_slot[index]],
                    index,
                ),
            )
            # Two proposal orders, because they fail differently: the admissible
            # bound looks ahead at unstarted plans, while the immediate action
            # cost behaves like nearest-neighbour and is much sharper once the
            # plans are settled. Expanding only one of them would either drop a
            # whole plan early or wander on long routes.
            by_step = sorted(
                (int(index) for index in candidates),
                key=lambda index: (
                    action_cost(problem, beam.state, index),
                    index,
                ),
            )
            selected = set(ranked[:cap]) | set(by_step[:cap])
            # Plan choice happens on a group's first action. Expanding only the
            # best few actions could discard a whole plan without ever
            # evaluating it, which would make "cheapest" mean "cheapest among
            # the plans that happened to sort well". Each still-uncommitted
            # group therefore contributes its own best action.
            for group_index, chosen in enumerate(beam.state.chosen):
                if chosen != -1:
                    continue
                for index in by_step:
                    if structure.node_group[index] == group_index:
                        selected.add(index)
                        break
            for action in sorted(selected):
                remaining = beam.remaining_internal
                remaining -= structure.slot_min_internal[structure.node_slot[action]]
                group_index = structure.node_group[action]
                if beam.state.chosen[group_index] == -1:
                    plan_index = structure.node_plan[action]
                    remaining += (
                        structure.plan_min_internal(plan_index) - group_min[group_index]
                    )
                child = advance(structure, problem, beam.state, action)
                candidate = _Beam(child, max(0.0, float(remaining)))
                expanded += 1
                if is_complete(structure, child):
                    if best is None or (child.cost, child.order) < (best.cost, best.order):
                        best = child
                    continue
                if best is not None and candidate.bound > best.cost + 1e-9:
                    continue
                key = (child.chosen, frozenset(child.visited_slots), child.current)
                previous = children.get(key)
                if previous is None or candidate.bound < previous.bound - 1e-12:
                    children[key] = candidate
        ranked_children = sorted(
            children.values(), key=lambda beam: (beam.bound, beam.state.order)
        )
        truncations += max(0, len(ranked_children) - settings.beam_width)
        frontier = ranked_children[: settings.beam_width]

    if best is None:
        raise NoFeasibleDecisionError(
            "joint beam search exhausted without a legal completion; the search is "
            "bounded, so this is not an infeasibility proof"
        )

    refinements = 0
    if refine_order:
        best, refinements = improve_order(problem, best)

    order = [problem.nodes[index].unit_id for index in best.order]
    result = DecisionResult(
        task_id=problem.task_id,
        selected_plan_ids=[structure.plan_ids[index] for index in best.chosen],
        selected_unit_ids=list(order),
        selected_variant_ids={
            problem.nodes[index].unit_id: problem.nodes[index].variant_id
            for index in best.order
        },
        execution_order=list(order),
        model_id=model_id,
    )
    validate_decision(problem, result)
    if not result.legal:
        raise NoFeasibleDecisionError(
            "search produced a decision the contract rejects: "
            + "; ".join(result.failure_reasons)
        )
    result.cost_breakdown = evaluate_decision(problem, result)
    if abs(result.cost_breakdown["total_s"] - best.cost) > 1e-6:
        raise ValueError(
            "search objective disagrees with independent evaluation: "
            f"{best.cost} vs {result.cost_breakdown['total_s']}"
        )
    result.metadata.update(
        {
            "objective": "internal+directed_transition+initial_seconds",
            "search": "bounded_joint_beam",
            "beam_width": settings.beam_width,
            "expand_cap": cap,
            "seed": settings.seed,
            "expanded_states": expanded,
            "beam_truncations": truncations,
            "order_refinements": refinements,
            "rejected_plans": dict(structure.catalog.rejected),
            "coverage_shortfall_px": coverage_shortfall(problem, result),
            "optimality_proven": False,
            "solve_time_s": perf_counter() - started,
        }
    )
    result.metadata["decision_audit"] = {
        "model_id": model_id,
        "selected_plans": {
            group.group_id: result.selected_plan_ids[position]
            for position, group in enumerate(structure.catalog.groups)
        },
        "selected_variants": dict(result.selected_variant_ids),
        "execution_order": list(result.execution_order),
        "search": {
            "kind": "bounded_joint_beam",
            "expanded_states": expanded,
            "beam_width": settings.beam_width,
            "beam_truncations": truncations,
            "order_refinements": refinements,
        },
        "rejected_plans": dict(structure.catalog.rejected),
        "coverage_shortfall_px": result.metadata["coverage_shortfall_px"],
        "optimality_proven": False,
    }
    return result
