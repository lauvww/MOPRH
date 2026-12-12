"""One-shot representation pipeline: final mask -> CandidateTaskSet."""

from __future__ import annotations

from typing import Optional

from ..contracts.candidate_task_set import CandidateTaskSet
from .mask_processor import binary_mask
from .target_builder import build_candidate_task_set as _build


def build_candidate_task_set(
    mask,
    settings,
    *,
    task_id: Optional[str] = None,
    turn_threshold_deg: Optional[float] = None,
) -> CandidateTaskSet:
    """Normalize the mask, then build the contract. No decision code runs here.

    ``turn_threshold_deg`` is forwarded so a caller (and a test) can pin the
    turn scale explicitly; leaving it out reads the one configured value.
    """

    return _build(
        binary_mask(mask),
        settings,
        task_id=task_id,
        turn_threshold_deg=turn_threshold_deg,
    )


__all__ = ["build_candidate_task_set"]
