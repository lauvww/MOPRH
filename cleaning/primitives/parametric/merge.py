"""Adjacent-target merging: one sweep across targets within a tool width.

Two targets closer than the tool diameter cannot be cleaned without the tool
already touching both, so sweeping them as one region is a real alternative to
sweeping them separately -- and a *cheaper* one, because it removes a transfer.

What this module guarantees (and what the old implementation got wrong):

* **origin alignment** -- each target mask keeps its own crop origin, so before
  any gap is measured or any union is taken the crops are placed in one common
  image-frame box (``align_mask`` / ``aligned_group_masks``);
* **connected adjacency** -- a group is adjacent only when the adjacency graph
  ``gap < tool diameter`` over the whole group is connected; one small gap
  somewhere does not make the whole group mergeable;
* **no invented dirt** -- the merged requirement is the exact union of the
  source masks.  No morphological close is applied: the gap is not dirt.

The physical calibration (tool diameter) comes from ``ToolProfile``; no new
constant is introduced here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .parameters import MergeParameters, ParametricGeometryError, ToolProfile


def _crop(mask: np.ndarray, origin: Tuple[int, int]) -> Tuple[int, int, int, int]:
    """Half-open image box of one cropped mask ``(x1, y1, x2, y2)``."""

    height, width = np.asarray(mask).shape
    return int(origin[0]), int(origin[1]), int(origin[0]) + width, int(origin[1]) + height


def align_mask(
    mask: np.ndarray, origin: Tuple[int, int], box: Tuple[int, int, int, int]
) -> np.ndarray:
    """Place one crop into a common image-frame box, padding with False."""

    source = np.asarray(mask, dtype=bool)
    x1, y1, x2, y2 = box
    target = np.zeros((max(1, y2 - y1), max(1, x2 - x1)), dtype=bool)
    sx1, sy1, sx2, sy2 = _crop(source, origin)
    ix1, ix2 = max(x1, sx1), min(x2, sx2)
    iy1, iy2 = max(y1, sy1), min(y2, sy2)
    if ix2 <= ix1 or iy2 <= iy1:
        return target
    target[iy1 - y1 : iy2 - y1, ix1 - x1 : ix2 - x1] = source[
        iy1 - sy1 : iy2 - sy1, ix1 - sx1 : ix2 - sx1
    ]
    return target


def combined_box(
    masks_by_target: Dict[str, np.ndarray],
    origins: Optional[Dict[str, Tuple[int, int]]],
    group: Sequence[str],
) -> Tuple[int, int, int, int]:
    """Image-frame bounding box covering every crop of ``group``."""

    origins = dict(origins or {})
    boxes = [
        _crop(np.asarray(masks_by_target[name], dtype=bool), origins.get(name, (0, 0)))
        for name in group
    ]
    return (
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )


def aligned_group_masks(
    masks_by_target: Dict[str, np.ndarray],
    origins: Optional[Dict[str, Tuple[int, int]]],
    group: Sequence[str],
) -> Tuple[List[np.ndarray], Tuple[int, int]]:
    """Per-target masks placed in one shared crop, plus that crop's origin."""

    origins = dict(origins or {})
    box = combined_box(masks_by_target, origins, group)
    aligned = [
        align_mask(masks_by_target[name], origins.get(name, (0, 0)), box)
        for name in group
    ]
    return aligned, (int(box[0]), int(box[1]))


@dataclass(frozen=True)
class MergeFeasibility:
    """The measured facts behind one merge decision."""

    merge_group: Tuple[str, ...]
    gap_px: float
    tool_diameter_px: float
    within_diameter: bool
    connected: bool
    region_checked: bool
    points_outside_allowed_region: int
    feasible: bool
    reason: str = ""

    def as_dict(self) -> Dict[str, object]:
        return {
            "merge_group": list(self.merge_group),
            "gap_px": float(self.gap_px),
            "tool_diameter_px": float(self.tool_diameter_px),
            "within_diameter": bool(self.within_diameter),
            "connected": bool(self.connected),
            "allowed_region_checked": bool(self.region_checked),
            "points_outside_allowed_region": int(self.points_outside_allowed_region),
            "feasible": bool(self.feasible),
            "reason": self.reason,
        }


def target_gap_px(first: np.ndarray, second: np.ndarray) -> float:
    """Minimum pixel distance between two binary masks (same aligned frame)."""

    a = np.asarray(first, dtype=bool)
    b = np.asarray(second, dtype=bool)
    if a.shape != b.shape:
        raise ParametricGeometryError(
            f"cannot measure a gap between masks of shapes {a.shape} and {b.shape}"
        )
    if not a.any() or not b.any():
        raise ParametricGeometryError("cannot measure a gap to an empty mask")
    distance = cv2.distanceTransform((~a).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return float(distance[b].min())


def group_is_connected(aligned_masks: Sequence[np.ndarray], diameter: float) -> bool:
    """Whether the adjacency graph (gap < tool diameter) of the group is connected."""

    count = len(aligned_masks)
    if count <= 1:
        return count == 1
    seen = {0}
    frontier = [0]
    while frontier:
        current = frontier.pop()
        for other in range(count):
            if other in seen:
                continue
            if target_gap_px(aligned_masks[current], aligned_masks[other]) < float(diameter):
                seen.add(other)
                frontier.append(other)
    return len(seen) == count


def merged_region(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Requirement of a merged program: the exact union of the source masks.

    No morphological bridge is inserted: the gap is not dirt, and a cleaning
    requirement never grows pixels that were absent from the original mask.
    """

    return np.logical_or(np.asarray(first, dtype=bool), np.asarray(second, dtype=bool))


def check_merge_feasibility(
    masks_by_target: Dict[str, np.ndarray],
    params: MergeParameters,
    tool_profile: ToolProfile,
    *,
    origins: Optional[Dict[str, Tuple[int, int]]] = None,
    allowed_region: Optional[np.ndarray] = None,
) -> MergeFeasibility:
    """Measure adjacency (connected graph, gap < diameter) and optional containment."""

    group = tuple(params.merge_group)
    missing = [name for name in group if name not in masks_by_target]
    if missing:
        raise ParametricGeometryError(
            f"merge group names targets with no mask: {missing}; known: {sorted(masks_by_target)}"
        )
    aligned, _origin = aligned_group_masks(masks_by_target, origins, group)
    diameter = 2.0 * float(tool_profile.radius_px)
    connected = bool(group_is_connected(aligned, diameter))
    union = np.zeros_like(aligned[0], dtype=bool)
    for mask in aligned:
        union |= mask
    outside = 0
    checked = allowed_region is not None
    if checked:
        allowed = np.asarray(allowed_region, dtype=bool)
        if allowed.shape != union.shape:
            raise ParametricGeometryError(
                f"allowed region shape {allowed.shape} does not match aligned group crop {union.shape}"
            )
        outside = int(np.logical_and(union, np.logical_not(allowed)).sum())
    gaps = [
        target_gap_px(aligned[i], aligned[j])
        for i in range(len(aligned))
        for j in range(i + 1, len(aligned))
    ]
    gap = float(min(gaps)) if gaps else 0.0
    within = bool(connected and max(gaps) < diameter)
    feasible = bool(connected and within and outside == 0)
    if not within:
        reason = (
            f"gap {max(gaps):.1f} px is not smaller than the tool diameter {diameter:.1f} px"
            + (
                ""
                if connected
                else f"; merge group {list(group)} is not connected under the adjacency graph"
            )
        )
    elif outside:
        reason = f"{outside} merged pixels lie outside the allowed cleaning region"
    else:
        reason = ""
    return MergeFeasibility(
        merge_group=group,
        gap_px=float(gap),
        tool_diameter_px=float(diameter),
        within_diameter=within,
        connected=connected,
        region_checked=bool(checked),
        points_outside_allowed_region=int(outside),
        feasible=bool(feasible),
        reason=reason,
    )


def cross_target_adjacency(
    masks_by_target: Dict[str, np.ndarray],
    origins: Optional[Dict[str, Tuple[int, int]]],
    *,
    diameter_px: float,
    max_gap_px: Optional[float] = None,
) -> List[Tuple[Tuple[str, ...], float]]:
    """Every connected adjacent target group and its complete-graph max gap.

    Adjacency uses the observed crop origins: two targets are adjacent when the
    minimum pixel distance between their aligned masks is below the tool
    diameter.  Groups are the connected components of that graph, kept only
    when every pair inside the component is adjacent; the returned gap is the
    component's maximum pair gap (not a single lucky minimum).
    """

    names = sorted(masks_by_target)
    if len(names) < 2:
        return []
    origins = dict(origins or {})
    boxes = {
        name: _crop(np.asarray(masks_by_target[name], dtype=bool), origins.get(name, (0, 0)))
        for name in names
    }
    gaps: Dict[Tuple[str, str], float] = {}
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            box = (
                min(boxes[first][0], boxes[second][0]),
                min(boxes[first][1], boxes[second][1]),
                max(boxes[first][2], boxes[second][2]),
                max(boxes[first][3], boxes[second][3]),
            )
            a = align_mask(masks_by_target[first], origins.get(first, (0, 0)), box)
            b = align_mask(masks_by_target[second], origins.get(second, (0, 0)), box)
            gaps[(first, second)] = target_gap_px(a, b)
    neighbours: Dict[str, List[str]] = {name: [] for name in names}
    for (a, b), gap in gaps.items():
        if gap < float(diameter_px):
            neighbours[a].append(b)
            neighbours[b].append(a)
    seen = set()
    groups: List[Tuple[Tuple[str, ...], float]] = []
    for name in names:
        if name in seen:
            continue
        stack = [name]
        component: List[str] = []
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            component.append(current)
            stack.extend(neighbours[current])
        if len(component) < 2:
            continue
        component.sort()
        pairs = [
            gaps[(component[i], component[j])]
            for i in range(len(component))
            for j in range(i + 1, len(component))
        ]
        if max(pairs) >= float(diameter_px):
            continue
        gap = float(max(pairs))
        if max_gap_px is not None and gap >= float(max_gap_px):
            continue
        groups.append((tuple(component), gap))
    groups.sort(key=lambda item: (-len(item[0]), item[0]))
    return groups
