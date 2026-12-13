"""Declared-geometry baseline: a structural control, **not** a decision model.

This is the "what does the contract already say" arm. It is kept so the learned
decoder and the cost-only search can be compared against a decision that uses
no cost and no learned bias at all. It must not be presented as a planner: it
does not optimise anything, and on a problem where the declared order is the
expensive one it will (correctly) report the expensive answer.

Its rules are deliberately not a decision heuristic:

1. **coverage gate first.** A plan is only eligible when its own declared
   coverage reaches the target's requirement. Coverage is a hard constraint,
   so a plan that cannot clean the target is never a candidate, whatever its
   order or cost.
2. **declared first survivor.** Among the survivors of a plan group, the
   first plan in the contract's declared order wins. No cost is compared, no
   weight is applied; the baseline is a declaration reader, not a solver.
3. **declared forward variant.** Inside the chosen plan each geometry slot
   takes its declared first variant (``forward`` when present), again without
   any cost comparison.

The route order is a deterministic feasible walk over the selected units, not
an optimisation. In short: this baseline answers "what does the contract say",
``JointCostBaseline`` answers "what is cheapest", and ``RrncoDecisionModel``
answers "what does the joint policy choose". Only the last two are planners.
"""

from __future__ import annotations

from typing import Dict, List

from ..contracts.decision_result import DecisionResult
from ..model_interface import DecisionModel


class DeclaredGeometryBaseline(DecisionModel):
    """Structural control: coverage gate, declared plan, declared variant."""

    model_id = "declared-geometry-baseline/1"
    is_formal_decision_model = False

    @staticmethod
    def _requirements(problem) -> Dict[str, float]:
        return {
            str(item.get("target_id", "")): float(item.get("minimum_fraction", 0.0))
            for item in problem.coverage_constraints
        }

    @staticmethod
    def _declared_first(nodes):
        return sorted(
            nodes,
            key=lambda node: (
                node.variant_id != "forward",
                node.variant_id,
                node.unit_id,
            ),
        )[0]

    def _select_plan(self, problem, group, plan_coverage: Dict[str, float]):
        """First declared plan of the group that passes the coverage gate."""

        required = self._requirements(problem)
        need = required.get(group.target_id, 0.0)
        survivors = [
            plan_id
            for plan_id in group.plan_ids
            if plan_coverage.get(plan_id, 0.0) + 1e-12 >= need
            and all(node.geometry_valid for node in problem.nodes_of_plan(plan_id))
            and all(node.plan_selectable for node in problem.nodes_of_plan(plan_id))
        ]
        if survivors:
            return survivors[0]
        # No plan reaches the requirement: keep the best-covering one so the
        # validator reports the shortfall instead of the baseline pretending a
        # worse option had been chosen.
        return max(
            group.plan_ids,
            key=lambda plan_id: (plan_coverage.get(plan_id, 0.0), plan_id),
        )

    def solve(self, problem) -> DecisionResult:
        plan_coverage = {
            plan_id: max(
                (
                    node.target_coverage_fraction
                    for node in problem.nodes_of_plan(plan_id)
                ),
                default=0.0,
            )
            for group in problem.plan_groups
            for plan_id in group.plan_ids
        }
        chosen_plans: List[str] = []
        chosen_units: List[str] = []
        variants: Dict[str, str] = {}
        for group in problem.plan_groups:
            plan_id = self._select_plan(problem, group, plan_coverage)
            chosen_plans.append(plan_id)
            slots: Dict[str, list] = {}
            for node in problem.nodes_of_plan(plan_id):
                slots.setdefault(node.geometry_unit_id, []).append(node)
            for geometry_unit_id in sorted(slots):
                node = self._declared_first(slots[geometry_unit_id])
                chosen_units.append(node.unit_id)
                variants[node.unit_id] = node.variant_id

        order = self._walk(problem, chosen_units)
        return DecisionResult(
            task_id=problem.task_id,
            selected_plan_ids=chosen_plans,
            selected_unit_ids=chosen_units,
            selected_variant_ids=variants,
            execution_order=order,
            model_id=self.model_id,
            metadata={"selection_rule": "coverage_gate_then_declared_first"},
        )

    @staticmethod
    def _walk(problem, unit_ids: List[str]) -> List[str]:
        """Deterministic nearest-feasible walk over the already-selected set."""

        index = problem.index_of
        remaining = set(unit_ids)
        order: List[str] = []
        current = None
        while remaining:
            if current is None:
                pick = min(remaining)
            else:
                feasible = [
                    unit_id
                    for unit_id in remaining
                    if problem.transition_feasible[index[current], index[unit_id]]
                ]
                if not feasible:
                    order.extend(sorted(remaining))
                    break
                pick = min(
                    feasible,
                    key=lambda unit_id: (
                        problem.transition_cost_s[index[current], index[unit_id]],
                        unit_id,
                    ),
                )
            order.append(pick)
            remaining.remove(pick)
            current = pick
        return order
