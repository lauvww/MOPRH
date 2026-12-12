from __future__ import annotations

import numpy as np


def binary_mask(mask) -> np.ndarray:
    """Validate and normalize a final 2-D mask without upstream assumptions."""

    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError(f"mask must be two-dimensional, got {array.shape}")
    return array > 0
