"""Joint decision layer over CandidateTaskSet data only.

The decision chooses complete plans, one variant per geometry slot, and an
execution order. It never regenerates, edits or re-derives candidate geometry.
"""

from .contracts.decision_problem import DecisionNode, DecisionProblem, PlanGroup
from .contracts.decision_result import DecisionResult

__all__ = ["DecisionNode", "DecisionProblem", "DecisionResult", "PlanGroup"]
