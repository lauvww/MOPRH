"""Geometry-only conversion from a final mask to a candidate task set.

This layer answers "what could be cleaned here, and with which geometry".
It never costs, ranks, selects or orders anything.
"""

from .pipeline import build_candidate_task_set

__all__ = ["build_candidate_task_set"]
