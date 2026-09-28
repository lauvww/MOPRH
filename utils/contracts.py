"""Consumer-facing action-point contract validation.

The downstream VLA JSON contract is deliberately narrower than the internal
point sampler: ``action_points_xy`` must be finite integer ``[x, y]`` pairs and,
when a mask is supplied, every point must lie inside that exported mask. This
module holds the single normalization/validation entry point so the export
layer never ships coordinates the consumer cannot parse.
"""

from __future__ import annotations

from typing import List

import numpy as np


def normalize_action_points_xy(
    points: object,
    *,
    field_name: str = "action_points_xy",
    mask: np.ndarray | None = None,
) -> List[List[int]]:
    """Normalize and validate the consumer-facing image-pixel point list.

    The downstream contract is deliberately narrower than the internal point
    sampler: JSON contains only finite integer ``[x, y]`` pairs. When a mask is
    supplied, every point must also be inside that exported mask.
    """

    if points is None:
        raise ValueError(f"{field_name} must be a list of [x, y] points")
    if isinstance(points, np.ndarray):
        points = points.tolist()
    if not isinstance(points, (list, tuple)):
        raise ValueError(f"{field_name} must be a list of [x, y] points")

    binary_mask = None if mask is None else np.asarray(mask, dtype=bool)
    normalized: List[List[int]] = []
    for index, point in enumerate(points):
        if isinstance(point, np.ndarray):
            point = point.tolist()
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError(f"{field_name}[{index}] must contain exactly two coordinates")
        coordinates: List[int] = []
        for axis, value in enumerate(point):
            if isinstance(value, (bool, np.bool_)):
                raise ValueError(f"{field_name}[{index}][{axis}] must be an integer")
            try:
                numeric = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{field_name}[{index}][{axis}] must be an integer"
                ) from exc
            if not np.isfinite(numeric) or numeric != float(int(numeric)):
                raise ValueError(f"{field_name}[{index}][{axis}] must be a finite integer")
            coordinates.append(int(numeric))
        x, y = coordinates
        if binary_mask is not None:
            height, width = binary_mask.shape[:2]
            if not (0 <= x < width and 0 <= y < height):
                raise ValueError(
                    f"{field_name}[{index}]={coordinates} is outside the exported mask"
                )
            if not bool(binary_mask[y, x]):
                raise ValueError(
                    f"{field_name}[{index}]={coordinates} is outside the exported mask"
                )
        normalized.append(coordinates)
    return normalized
