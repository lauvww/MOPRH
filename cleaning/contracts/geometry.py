"""Tools shared by the contracts: mask-carried coverage geometry.

A coverage geometry is a boolean mask plus the image-pixel origin of that
mask's own crop. Two crops may have different shapes and origins, so any
comparison must go through the origin, never through array coordinates.
This module is the only place that defines the record's keys.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping

import numpy as np

KIND = "tool_footprint_mask"
_MASK_KEY = "mask"
_ORIGIN_KEY = "origin_xy"


def coverage_geometry(mask, origin_xy) -> Dict[str, Any]:
    """Build a coverage record from a boolean mask and its crop origin."""

    array = np.asarray(mask, dtype=bool)
    if array.ndim != 2:
        raise ValueError(f"coverage mask must be 2-D, got shape {array.shape}")
    return {
        "kind": KIND,
        "mask": array,
        "origin_xy": [int(origin_xy[0]), int(origin_xy[1])],
    }


def has_mask(geometry: Any) -> bool:
    return isinstance(geometry, Mapping) and _MASK_KEY in geometry


def coverage_mask(geometry: Any) -> np.ndarray:
    """Boolean mask of a coverage record; raises when the geometry is absent."""

    if not has_mask(geometry):
        raise ValueError("coverage geometry carries no 'mask' array")
    return np.asarray(geometry[_MASK_KEY], dtype=bool)


def coverage_origin(geometry: Any) -> tuple[int, int]:
    if not has_mask(geometry):
        raise ValueError("coverage geometry carries no 'mask' array")
    origin = geometry.get(_ORIGIN_KEY, [0, 0])
    return int(origin[0]), int(origin[1])


def coverage_area(geometry: Any) -> int:
    if not has_mask(geometry):
        return 0
    return int(coverage_mask(geometry).sum())
