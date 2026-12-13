"""Improve the *order* of an already-chosen selection; never reselect.

Both the learned decoder and the cost-only baseline can finish a rollout whose
plan and variant choices are fixed and whose visit order is still improvable.
This module owns that one operation so the two arms cannot drift into two
different notions of "better order":

* the selection (chosen plans and their variants) is an input and never changes;
* every candidate order is checked against the problem's own
  ``transition_feasible`` array, so refinement cannot introduce an illegal hop;
* every candidate order is priced by ``constraint_manager.action_cost``, the same
  function the decoder accumulates and ``evaluate_decision`` recomputes.

Insertion is the neighbourhood: on this problem's structure the plan groups are
far apart and the residual error is almost always one unit inserted at the wrong
place inside a nearby cluster. A pass is one improving move; the loop stops when
no move improves or the pass budget is spent.
"""

from __future__ import annotations

from typing import Iterable, Tuple

from .constraint_manager import JointState, action_cost


def route_cost(problem, order: Iterable[int]) -> float:
    """Exact open-route cost of one fixed visit order of node indices."""

    state = JointState()
    total = 0.0
    for index in order:
        total += action_cost(problem, state, int(index))
        state = JointState(current=int(index))
    return float(total)


def feasible_order(problem, order) -> bool:
    return all(
        problem.transition_feasible[first, second]
        for first, second in zip(order, order[1:])
    )


def improve_order(
    problem, state: JointState, *, max_passes: int = 40
) -> Tuple[JointState, int]:
    """Return an order-refined state and the number of accepted moves."""

    order = list(state.order)
    if len(order) < 3:
        return state, 0
    best_cost = route_cost(problem, order)
    refinements = 0
    for _ in range(max_passes):
        improved = False
        for source in range(len(order)):
            moved = order[source]
            rest = order[:source] + order[source + 1 :]
            for target in range(len(rest) + 1):
                if target == source:
                    continue
                candidate = rest[:target] + [moved] + rest[target:]
                if not feasible_order(problem, candidate):
                    continue
                cost = route_cost(problem, candidate)
                if cost < best_cost - 1e-12:
                    order, best_cost = candidate, cost
                    refinements += 1
                    improved = True
                    break
            if improved:
                break
        if not improved:
            break
    if not refinements:
        return state, 0
    return (
        JointState(
            order=tuple(order),
            chosen=state.chosen,
            visited_slots=state.visited_slots,
            current=order[-1] if order else None,
            cost=best_cost,
            log_probability=state.log_probability,
        ),
        refinements,
    )
