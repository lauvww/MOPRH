"""Joint motion decision layer over CandidateTaskSet data only.

The decision layer consumes the contract (including its pure-data
``PlanningDomain``), runs the single RRNCO joint policy, instantiates the chosen
geometry through the deterministic geometry service and produces a
``DecisionResult``.
"""

from .contracts.decision_problem import DecisionNode, DecisionProblem, PlanGroup
from .contracts.decision_result import DecisionResult
from .contracts.motion_program import (
    ComponentGeometry,
    ComponentSpec,
    MotionProgram,
    ProgramGeometry,
    ProgramSpec,
)

__all__ = [
    "ComponentGeometry",
    "ComponentSpec",
    "DecisionNode",
    "DecisionProblem",
    "DecisionResult",
    "MotionProgram",
    "PlanGroup",
    "ProgramGeometry",
    "ProgramSpec",
]
