"""Cost-only control for the same joint search used by the learned decoder.

No neural proposal, no learned bias: the beam expands by admissible bound and
the final choice is the full execution time. Every mask, plan gate and
completion rule comes from :mod:`cleaning.decision.constraint_manager`, exactly
as the neural model's, so a difference between the two is a difference in
*proposals*, never in what counts as legal.

The baseline additionally refines the *order* of the selection it already made
(insertion, feasible hops only, same cost function). That is deliberate: as the
cost reference arm it should report the best route cost it can reach inside its
declared budget, so the learned decoder is measured against a real competitor
rather than a weak one. `order_refinements` in the metadata records how much
this moved. It can never change the plan or variant choice.
"""

from __future__ import annotations

from ..joint_solver import JointSearchSettings, solve_joint
from ..model_interface import DecisionModel


class JointCostBaseline(DecisionModel):
    """Bounded cost search: the control arm for the learned joint decoder."""

    model_id = "joint-cost-beam/1"

    def __init__(self, *, settings=None, refine_order: bool = True) -> None:
        self.settings = JointSearchSettings.load() if settings is None else settings
        self.refine_order = bool(refine_order)

    def solve(self, problem):
        return solve_joint(
            problem,
            self.settings,
            model_id=self.model_id,
            refine_order=self.refine_order,
        )
