"""Candidate generation: the frozen kernel adapter.

The geometric candidate families live in ``utils`` (frozen, unchanged). This
module only asks it for a mask's candidate pools and hands the objects on.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from utils.planner import candidate_pools_for_mask


def generate(mask: np.ndarray, settings, *, task_id: Optional[str] = None):
    """Return the frozen geometry kernel's candidate pools, without decisions."""

    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2:
        raise ValueError(f"mask must be two-dimensional, got {binary.shape}")
    return candidate_pools_for_mask(binary, settings)
