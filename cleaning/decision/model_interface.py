"""The only model invocation boundary.

A decision model consumes a fully built ``DecisionProblem`` and returns a
``DecisionResult``. It must not regenerate geometry, re-derive coverage or
read the mask; anything it needs has to be in the problem.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from .contracts.decision_result import DecisionResult


class DecisionModel(ABC):
    """Contract every decision model (baseline or learned) implements."""

    model_id: str = "abstract"

    @abstractmethod
    def solve(self, problem) -> DecisionResult:
        raise NotImplementedError
