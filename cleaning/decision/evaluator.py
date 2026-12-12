"""Independent cost recalculation of a decision result.

The evaluator re-reads the problem and the result and recomputes the three
cost components from scratch. It never trusts ``result.cost_breakdown`` and
never re-uses an intermediate from the builder, so an arithmetic error in
the decision layer shows up as a disagreement instead of a plausible number.
"""

from __future__ import annotations


def evaluate_decision(problem, result) -> dict:
    """Recalculate internal, directed transition and initial costs."""

    index = problem.index_of
    unknown = [unit_id for unit_id in result.execution_order if unit_id not in index]
    if unknown:
        raise ValueError(f"cannot evaluate unknown unit IDs: {unknown}")
    order = list(result.execution_order)
    internal = float(sum(problem.nodes[index[unit_id]].internal_cost_s for unit_id in order))
    transitions = 0.0
    initial = 0.0
    if order and problem.initial_cost_s is not None:
        initial = float(problem.initial_cost_s[index[order[0]]])
    for source, target in zip(order, order[1:]):
        i, j = index[source], index[target]
        if not problem.transition_feasible[i, j]:
            raise ValueError(f"infeasible route transition in result: {source} -> {target}")
        transitions += float(problem.transition_cost_s[i, j])
    breakdown = {
        "internal_execution_s": float(internal),
        "transition_s": float(transitions),
        "initial_transition_s": float(initial),
    }
    breakdown["total_s"] = float(sum(breakdown.values()))
    breakdown["unit_count"] = int(len(order))
    return breakdown
