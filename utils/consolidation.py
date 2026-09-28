"""Route-topology cleanup and tool-footprint-aware trajectory consolidation.

Two responsibilities live here, both purely geometric:

* planning-mask cleanup (fill sub-footprint holes, close at the tool scale) so
  the skeleton has meaningful branches instead of hundreds of pixel-noise
  junctions;
* trajectory consolidation, which regroups already planned segments when one
  tool-relevant move suffices, never adding or removing an action point.

Every operation here is for planning only: exported mask pixels, the exported
bbox and every action-point coordinate stay on the real exported mask.
"""

from __future__ import annotations

import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from .workspace import disk_structuring_element, polyline_mask as _polyline_mask


def _fill_subfootprint_holes(mask: np.ndarray, *, max_area: float) -> np.ndarray:
    """Fill enclosed background pockets smaller than one tool footprint.

    Such pockets are swept anyway by a pass that goes around them, so they are
    not route topology. Leaving them in creates skeleton loops that split one
    dirt band into many false branches.
    """

    binary = np.asarray(mask, dtype=bool)
    inverted = np.logical_not(binary).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        inverted, connectivity=8
    )
    filled = binary.copy()
    height, width = binary.shape
    for label in range(1, count):
        left = int(stats[label, cv2.CC_STAT_LEFT])
        top = int(stats[label, cv2.CC_STAT_TOP])
        box_width = int(stats[label, cv2.CC_STAT_WIDTH])
        box_height = int(stats[label, cv2.CC_STAT_HEIGHT])
        if (
            left == 0
            or top == 0
            or left + box_width >= width
            or top + box_height >= height
            or int(stats[label, cv2.CC_STAT_AREA]) > float(max_area)
        ):
            continue
        filled[labels == label] = True
    return filled


def _tool_scale_planning_mask(mask: np.ndarray, *, radius_px: float) -> np.ndarray:
    """Remove sub-footprint structure before centerline extraction.

    Boundary roughness and tiny holes are not real direction changes: on a raw
    pixel skeleton one dirt band produced hundreds of junctions, so keeping
    those branches as routes recreates a point cloud, while keeping only the
    graph diameter discards genuine corners and forks. Cleaning at the
    calibrated tool scale first makes the remaining branches meaningful.

    This copy is used only to plan routes. Exported mask pixels, the exported
    bbox and every action-point coordinate stay on the real exported mask.
    """

    binary = np.asarray(mask, dtype=bool)
    if not binary.any():
        return binary
    radius = max(1.0, float(radius_px))
    filled = _fill_subfootprint_holes(binary, max_area=math.pi * radius * radius)
    kernel_size = max(3, int(round(2.0 * radius)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return cv2.morphologyEx(
        filled.astype(np.uint8), cv2.MORPH_CLOSE, kernel
    ).astype(bool)


def _edge_outside_mask_pixels(
    binary: np.ndarray, first: Sequence[int], second: Sequence[int]
) -> int:
    """Count pixels of the straight ``first``-to-``second`` edge outside mask.

    Equivalent to rasterizing the edge over the full mask and intersecting it
    with the mask complement, but confined to the edge bounding box. The
    intersection is empty outside that box, so the count is identical while the
    temporary stays proportional to the edge length instead of the image.
    """

    height, width = binary.shape
    x1, x2 = min(int(first[0]), int(second[0])), max(int(first[0]), int(second[0]))
    y1, y2 = min(int(first[1]), int(second[1])), max(int(first[1]), int(second[1]))
    if x1 < 0 or y1 < 0 or x2 >= width or y2 >= height:
        # Out-of-range coordinates keep the documented validation behaviour.
        edge = _polyline_mask(binary.shape, [list(first), list(second)])
        return int(np.logical_and(edge, np.logical_not(binary)).sum())
    local = np.zeros((y2 - y1 + 1, x2 - x1 + 1), dtype=np.uint8)
    cv2.polylines(
        local,
        [
            np.asarray(
                [[int(first[0]) - x1, int(first[1]) - y1],
                 [int(second[0]) - x1, int(second[1]) - y1]],
                dtype=np.int32,
            )
        ],
        False,
        1,
        1,
        cv2.LINE_8,
    )
    if local.max() == 0:
        return 0
    return int(
        np.logical_and(
            local.astype(bool), np.logical_not(binary[y1 : y2 + 1, x1 : x2 + 1])
        ).sum()
    )


def _split_route_points_by_mask(
    points: Sequence[Sequence[int]], mask: np.ndarray
) -> Tuple[List[Dict[str, object]], int]:
    """Split a route wherever a straight point-to-point move exits ``mask``.

    A point sequence is the consumer-facing route representation. If an edge
    between two consecutive points crosses clean pixels, retaining both points
    in one segment would still invite a downstream executor to perform that
    unsafe move. The edge is therefore a hard segment boundary. The points are
    preserved as one-point non-continuous segments when necessary; no action
    candidate disappears merely because a route cannot be continuous there.
    """

    normalized = [
        [int(point[0]), int(point[1])]
        for point in points
    ]
    if not normalized:
        return [], 0
    binary = np.asarray(mask, dtype=bool)
    segments: List[Dict[str, object]] = []
    current: List[List[int]] = [normalized[0]]
    unsafe_edge_count = 0
    for point in normalized[1:]:
        outside_pixels = _edge_outside_mask_pixels(binary, current[-1], point)
        if outside_pixels > 0:
            unsafe_edge_count += 1
            segments.append(
                {
                    "action_points_xy": current,
                    "continuous_motion": bool(len(current) > 1),
                    "segment_path_escapes_mask": False,
                }
            )
            current = [point]
        else:
            current.append(point)
    segments.append(
        {
            "action_points_xy": current,
            "continuous_motion": bool(len(current) > 1),
            "segment_path_escapes_mask": False,
        }
    )
    return segments, unsafe_edge_count


def _segment_exits_mask(
    points: Sequence[Sequence[int]], binary: np.ndarray
) -> bool:
    """Report whether any straight point-to-point move leaves ``binary``."""

    if len(points) < 2:
        return False
    mask = np.asarray(binary, dtype=bool)
    for first, second in zip(points, points[1:]):
        if _edge_outside_mask_pixels(mask, first, second) > 0:
            return True
    return False


def _tool_footprint_safe_motion_mask(
    binary: np.ndarray, radius_px: float
) -> np.ndarray:
    """Dilate a stain mask by the tool coverage radius for path legality.

    The dilated mask never becomes a new dirt region and never generates
    action points: it only decides where a straight trajectory move can still
    be covered by the physical tool footprint, so a route may cross clean
    pixels that the tool disk touches anyway without being chopped.
    """

    mask = np.asarray(binary, dtype=bool)
    if not mask.any():
        return mask.copy()
    kernel = disk_structuring_element(float(radius_px))
    return cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)


def _segment_bearing_rad(
    points: Sequence[Sequence[int]]
) -> Optional[float]:
    """Heading of a trajectory segment from its first to its last point."""

    if len(points) < 2:
        return None
    first = points[0]
    last = points[-1]
    dx = float(last[0]) - float(first[0])
    dy = float(last[1]) - float(first[1])
    if dx == 0.0 and dy == 0.0:
        return None
    return math.atan2(dy, dx)


def _trajectory_connection_cost(
    end_point: Sequence[int],
    start_point: Sequence[int],
    safe_mask: np.ndarray,
    *,
    merge_distance_px: float,
    violation_weight: float,
    samples: int = 16,
) -> float:
    """Conservative cost of joining two segments by a straight connection.

    ``distance_penalty`` grows with the normalized gap between the two
    segments. ``mask_violation_penalty`` grows with the fraction of sampled
    intermediate positions that leave the tool-footprint-safe mask, so a
    connection crossing a large clean area stays expensive while a slight
    excursion around a narrow neck remains cheap. Only low-cost connections
    are merged by the caller.
    """

    x1, y1 = int(end_point[0]), int(end_point[1])
    x2, y2 = int(start_point[0]), int(start_point[1])
    distance = math.hypot(float(x2 - x1), float(y2 - y1))
    if distance <= 0.0:
        return 0.0
    distance_penalty = min(1.0, distance / max(1e-9, float(merge_distance_px)))
    mask = np.asarray(safe_mask, dtype=bool)
    height, width = mask.shape[:2]
    outside = 0
    used = 0
    for index in range(samples + 1):
        ratio = index / float(samples)
        px = int(round(x1 + (x2 - x1) * ratio))
        py = int(round(y1 + (y2 - y1) * ratio))
        used += 1
        if not (0 <= px < width and 0 <= py < height):
            outside += 1
        elif not mask[py, px]:
            outside += 1
    violation_fraction = (outside / used) if used else 1.0
    return float(distance_penalty + float(violation_weight) * violation_fraction)


def _consolidate_trajectory_segments(
    segments: Sequence[Mapping[str, object]],
    *,
    safe_mask: np.ndarray,
    stain_mask: np.ndarray,
    merge_distance_px: float,
    max_angle_rad: float,
    connection_cost_threshold: float,
    violation_weight: float,
) -> List[Dict[str, object]]:
    """Merge adjacent trajectory segments when one tool-relevant move suffices.

    Two neighboring segments join only when the straight connection between
    them is shorter than ``merge_distance_px``, the two headings differ by
    less than ``max_angle_rad``, and the connection keeps a low conservative
    cost against the tool-footprint-safe mask. Points are never added or
    removed and their order is preserved, so the action-point set is exactly
    the same as before consolidation and only segment grouping changes.
    """

    consolidated: List[Dict[str, object]] = []
    for segment in segments:
        points = [
            [int(point[0]), int(point[1])]
            for point in list(segment.get("action_points_xy", []) or [])
        ]
        consolidated.append(
            {
                "action_points_xy": points,
                "continuous_motion": bool(len(points) > 1),
                "segment_path_escapes_mask": bool(
                    segment.get("segment_path_escapes_mask", False)
                )
                or _segment_exits_mask(points, stain_mask),
            }
        )
    if len(consolidated) <= 1 or merge_distance_px <= 0.0:
        return consolidated

    safe = np.asarray(safe_mask, dtype=bool)
    stain = np.asarray(stain_mask, dtype=bool)
    changed = True
    while changed and len(consolidated) > 1:
        changed = False
        index = 0
        while index < len(consolidated) - 1:
            first = consolidated[index]
            second = consolidated[index + 1]
            first_points = list(first["action_points_xy"])
            second_points = list(second["action_points_xy"])
            if not first_points or not second_points:
                index += 1
                continue
            end_first = first_points[-1]
            start_second = second_points[0]
            cost = _trajectory_connection_cost(
                end_first,
                start_second,
                safe,
                merge_distance_px=merge_distance_px,
                violation_weight=violation_weight,
            )
            if cost > connection_cost_threshold:
                index += 1
                continue
            bearing_first = _segment_bearing_rad(first_points)
            if bearing_first is None:
                if index > 0:
                    previous_end = consolidated[index - 1]["action_points_xy"][-1]
                    bearing_first = math.atan2(
                        float(end_first[1]) - float(previous_end[1]),
                        float(end_first[0]) - float(previous_end[0]),
                    )
                elif len(second_points) > 1:
                    bearing_first = math.atan2(
                        float(second_points[1][1]) - float(start_second[1]),
                        float(second_points[1][0]) - float(start_second[0]),
                    )
            bearing_second = _segment_bearing_rad(second_points)
            if bearing_second is None:
                if index + 2 < len(consolidated):
                    next_start = consolidated[index + 2]["action_points_xy"][0]
                    bearing_second = math.atan2(
                        float(next_start[1]) - float(start_second[1]),
                        float(next_start[0]) - float(start_second[0]),
                    )
                elif len(first_points) > 1:
                    bearing_second = math.atan2(
                        float(end_first[1]) - float(first_points[-2][1]),
                        float(end_first[0]) - float(first_points[-2][0]),
                    )
            if bearing_first is not None and bearing_second is not None:
                difference = abs(
                    math.atan2(
                        math.sin(bearing_first - bearing_second),
                        math.cos(bearing_first - bearing_second),
                    )
                )
                if difference > max_angle_rad:
                    index += 1
                    continue
            merged_points = first_points + second_points
            consolidated[index] = {
                "action_points_xy": merged_points,
                "continuous_motion": bool(len(merged_points) > 1),
                "segment_path_escapes_mask": bool(
                    first["segment_path_escapes_mask"]
                    or second["segment_path_escapes_mask"]
                    or _segment_exits_mask(merged_points, stain)
                ),
            }
            del consolidated[index + 1]
            changed = True
    return consolidated
