from __future__ import annotations

from typing import Any, Dict

import numpy as np

from ..contracts.geometry import coverage_geometry


def region_geometry(mask: np.ndarray, origin_xy=(0, 0)) -> Dict[str, Any]:
    """Describe a target region in its source frame; no clipping, no intersection."""

    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2:
        raise ValueError(f"region mask must be 2-D, got shape {binary.shape}")
    ys, xs = np.nonzero(binary)
    record = coverage_geometry(binary, origin_xy)
    record["bbox_xyxy_local"] = (
        [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        if len(xs)
        else [0, 0, -1, -1]
    )
    return record
