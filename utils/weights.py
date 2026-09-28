"""Weights of the unified multi-candidate trajectory cost.

This value type lives in its own leaf module so the low-level ``settings``
module (which exposes the same weights as a property for config round-trips)
can import it without reaching up into ``selection`` and creating a layering
back-edge.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CandidateCostWeights:
    coverage_loss: float = 1.0
    path_length: float = 0.3
    action_complexity: float = 0.2
    overlap_penalty: float = 0.3
