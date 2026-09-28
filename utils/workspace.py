"""Shared tool-footprint primitives for cleaning trajectory planning.

The tool footprint is the physical fact every trajectory candidate is judged
against: a 30 mm brush at 0.2 mm/px is a 150 px disk, and a planned pass cleans
exactly the pixels under that disk. Keeping the footprint helpers in one module
lets the skeleton route planner and the multi-candidate trajectory optimizer
share a single definition instead of maintaining two copies of the same
geometry.
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import cv2
import numpy as np


def disk_structuring_element(radius_px: float) -> np.ndarray:
    """Circular structuring element approximating a disk of the given radius."""

    radius = max(1, int(math.ceil(float(radius_px))))
    return cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
    )


def local_tool_coverage(
    shape: Tuple[int, int],
    points: Sequence[Sequence[int]],
    radius_px: float,
) -> Tuple[Tuple[int, int, int, int], np.ndarray]:
    """Bounding box and footprint mask of a tool pass along ``points``."""

    if not points:
        return (0, 0, 0, 0), np.zeros((0, 0), dtype=bool)
    radius = int(math.ceil(float(radius_px)))
    height, width = shape
    x_values = [int(point[0]) for point in points]
    y_values = [int(point[1]) for point in points]
    x1 = max(0, min(x_values) - radius)
    x2 = min(width, max(x_values) + radius + 1)
    y1 = max(0, min(y_values) - radius)
    y2 = min(height, max(y_values) + radius + 1)
    seeds = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    local_points = np.asarray(
        [[x - x1, y - y1] for x, y in zip(x_values, y_values)],
        dtype=np.int32,
    )
    if len(local_points) == 1:
        seeds[int(local_points[0, 1]), int(local_points[0, 0])] = 1
    else:
        cv2.polylines(seeds, [local_points], False, 1, 1, cv2.LINE_8)
    distances = cv2.distanceTransform(
        (seeds == 0).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
    )
    return (x1, x2, y1, y2), distances <= float(radius_px)


def coverage_for_route_segments(
    shape: Tuple[int, int],
    segments: Sequence[dict],
    radius_px: float,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Union tool footprints for already mask-safe route segments.

    Returns the coverage mask together with its non-zero bounding box as
    ``(x1, x2, y1, y2)`` half-open slices. Gain accounting can then restrict
    per-candidate intersections to that box, which is provably identical to
    intersecting the full array because coverage is zero outside it.
    """

    coverage = np.zeros(shape, dtype=bool)
    bounds: Tuple[int, int, int, int] | None = None
    for segment in segments:
        points = segment.get("action_points_xy", [])
        local_bounds, local_coverage = local_tool_coverage(shape, points, radius_px)
        x1, x2, y1, y2 = local_bounds
        if x2 <= x1 or y2 <= y1:
            continue
        coverage[y1:y2, x1:x2] |= local_coverage
        if bounds is None:
            bounds = (x1, x2, y1, y2)
        else:
            bounds = (
                min(bounds[0], x1),
                max(bounds[1], x2),
                min(bounds[2], y1),
                max(bounds[3], y2),
            )
    if bounds is None:
        return coverage, (0, 0, 0, 0)
    return coverage, bounds


def polyline_length(points: Sequence[Sequence[int]]) -> float:
    if len(points) <= 1:
        return 0.0
    coordinates = np.asarray(
        [[float(point[0]), float(point[1])] for point in points], dtype=np.float64
    )
    return float(np.linalg.norm(np.diff(coordinates, axis=0), axis=1).sum())


def polyline_mask(shape: Tuple[int, int], points: Sequence[Sequence[int]]) -> np.ndarray:
    """Rasterize a point sequence without silently clipping its coordinates."""

    if not points:
        return np.zeros(shape, dtype=bool)
    height, width = int(shape[0]), int(shape[1])
    pixels = np.asarray(
        [[int(point[0]), int(point[1])] for point in points], dtype=np.int32
    )
    if np.any(pixels[:, 0] < 0) or np.any(pixels[:, 0] >= width):
        raise ValueError("route point x-coordinate is outside the route mask")
    if np.any(pixels[:, 1] < 0) or np.any(pixels[:, 1] >= height):
        raise ValueError("route point y-coordinate is outside the route mask")
    raster = np.zeros((height, width), dtype=np.uint8)
    if len(pixels) == 1:
        raster[int(pixels[0, 1]), int(pixels[0, 0])] = 1
    else:
        cv2.polylines(raster, [pixels], False, 1, 1, cv2.LINE_8)
    return raster.astype(bool)


def mask_to_bbox_xyxy(mask: np.ndarray) -> List[int]:
    """Compute a tight [x1, y1, x2, y2] bbox from a binary mask."""

    ys, xs = np.where(np.asarray(mask) > 0)
    if len(xs) == 0 or len(ys) == 0:
        return [0, 0, 0, 0]
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
