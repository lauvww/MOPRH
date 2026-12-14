"""Deterministic region decomposition: constriction necks and concavity cuts.

Two modes, both deterministic and both *total*: the parts a split produces
partition the original region, so their union is exactly the region. That is the
property that makes a decomposed plan an alternative to the whole-region plan
rather than a lossy approximation of it, and the test suite asserts it in
pixels.

``split_by_constriction``
    Erode the region at the tool radius. A neck narrower than the tool
    disappears; the surviving components are the seeds of the parts. Grow the
    seeds back over the original region with a watershed seeded at the
    component centroids, *inside the region only*, so every region pixel is
    assigned to exactly one part. This is the "tool-scale erosion breaks the
    neck" rule stated in the task, made total by the watershed assignment.

``split_by_concavity``
    Take ``convex_hull(region) - region``, keep only the free space more than
    half a tool radius from any dirt (so rasterisation notches cannot win), and
    cut the region with a straight line through the *deepest* pixel of the
    dominant concavity. The line's direction is chosen from 36 evenly spaced
    candidates by the most even split, with a stable tie-break, so a sliver is
    never reported as a part. The cut is applied by watershed seeded on the two
    sides, so it too is a total partition.

Neither mode is a search: the seeds come from connected components and
distance transforms, and the assignment is a deterministic watershed. Nothing
here ranks or selects; choosing a decomposition is a decision-layer action.
"""

from __future__ import annotations

import math
from typing import List, Tuple

import cv2
import numpy as np
from scipy import ndimage

from utils.candidates import center_workspace_mask

from .parameters import DecompositionParameters, ParametricGeometryError, ToolProfile


def _label(mask: np.ndarray) -> Tuple[int, np.ndarray]:
    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    return int(count), labels.astype(np.int32)


def _watershed_parts(
    region: np.ndarray, seeds: np.ndarray, count: int
) -> List[np.ndarray]:
    """Grow ``count`` seed labels over ``region``; every region pixel is assigned.

    ``cv2.watershed`` leaves the ridges (and pixels no basin reached) unlabelled.
    Those are resolved by copying the label of the *nearest labelled pixel*,
    which is deterministic and total: the partition is the region, not the
    region minus its ridges. Without this the parts would leave a one-to-few
    pixel seam uncovered, and a decomposed plan would silently under-cover.
    """

    if count <= 0:
        return []
    markers = np.where(seeds > 0, seeds, 0).astype(np.int32)
    image = np.zeros((*region.shape, 3), dtype=np.uint8)
    cv2.watershed(image, markers)
    labelled = np.logical_and(markers > 0, region)
    unassigned = np.logical_and(region, np.logical_not(labelled))
    if unassigned.any() and labelled.any():
        # ``distance_transform_edt`` with indices gives, for every pixel, the
        # index of the nearest pixel where the input is 0; feeding it the
        # *labelled* mask makes it the nearest labelled pixel.
        _distance, indices = ndimage.distance_transform_edt(
            np.logical_not(labelled), return_indices=True
        )
        markers = np.where(
            unassigned, markers[tuple(indices)], markers
        ).astype(np.int32)
    parts: List[np.ndarray] = []
    for label in range(1, count + 1):
        part = np.logical_and(markers == label, region)
        if part.any():
            parts.append(part)
    return parts


def _merge_to_budget(
    parts: List[np.ndarray], params: DecompositionParameters
) -> List[np.ndarray]:
    """Merge the smallest parts into their nearest neighbour until within budget.

    Merging rather than dropping is what keeps the partition total: a part that
    is too small to be a target is still dirt, and the plan that covered the
    whole region must still cover it.
    """

    parts = [np.asarray(part, dtype=bool) for part in parts if np.asarray(part, dtype=bool).any()]
    if not parts:
        return []
    budget = max(1, int(params.max_parts))
    minimum = int(params.min_part_area_px)
    while len(parts) > budget or any(int(part.sum()) < minimum for part in parts):
        if len(parts) == 1:
            break
        areas = [int(part.sum()) for part in parts]
        victim = int(np.argmin(areas))
        centroids = [
            tuple(np.asarray(np.nonzero(part)).mean(axis=1))
            if part.any()
            else (0.0, 0.0)
            for part in parts
        ]
        vy, vx = centroids[victim]
        distances = [
            (float("inf") if index == victim else (cy - vy) ** 2 + (cx - vx) ** 2)
            for index, (cy, cx) in enumerate(centroids)
        ]
        target = int(np.argmin(distances))
        merged = np.logical_or(parts[target], parts[victim])
        parts = [
            merged if index == target else part
            for index, part in enumerate(parts)
            if index != victim
        ]
    return parts


def split_by_constriction(
    region_mask: np.ndarray, tool_profile: ToolProfile
) -> List[np.ndarray]:
    """Parts separated by necks narrower than the tool."""

    region = np.asarray(region_mask, dtype=bool)
    if not region.any():
        return []
    workspace = center_workspace_mask(region, float(tool_profile.radius_px))
    count, labels = _label(workspace)
    if count <= 1:
        # The tool fits through every neck at once: there is nothing to split.
        return [region.copy()]
    seeds = np.zeros(region.shape, dtype=np.int32)
    for label in range(1, count + 1):
        component = labels == label
        if not component.any():
            continue
        ys, xs = np.nonzero(component)
        # A seed must be a *label*, so one representative pixel per component
        # is enough: the watershed grows it over the whole region.
        seeds[int(round(ys.mean())), int(round(xs.mean()))] = label
    parts = _watershed_parts(region, seeds, count)
    if len(parts) < 2:
        return [region.copy()]
    return parts


def split_by_concavity(
    region_mask: np.ndarray, tool_profile: ToolProfile
) -> List[np.ndarray]:
    """Cut the region through its deepest concavity, into two balanced parts.

    The concavity is ``convex_hull(region) - region`` restricted to its
    tool-scale interior: free space more than half a tool radius from any dirt.
    Rasterisation notches (a pixel or two deep) never survive that filter, while
    a genuine bite out of the shape -- a crescent's hollow, a spur's shoulder --
    does. If nothing survives, the shape has no concavity worth a cut and the
    caller's ``whole`` fallback says exactly that.

    The cut is a straight line through the *deepest* pixel of the dominant
    concavity, so the line necessarily passes through the place where the shape
    is missing dirt. Among the 36 evenly spaced directions the one that splits
    the region most evenly is taken, with a stable tie-break on the smallest
    angle: a cut that left a sliver would be a decomposition in name only. The
    two halves are then grown over the region by the same total watershed the
    constriction mode uses.
    """

    region = np.asarray(region_mask, dtype=bool)
    if not region.any():
        return []
    points = np.column_stack(np.nonzero(region)).astype(np.int32)
    if len(points) < 3:
        return [region.copy()]
    hull = cv2.convexHull(points.reshape(-1, 1, 2))
    hull_mask = np.zeros(region.shape, dtype=np.uint8)
    cv2.fillPoly(hull_mask, [hull], 1)
    concavity = np.logical_and(hull_mask.astype(bool), np.logical_not(region))
    if not concavity.any():
        return [region.copy()]
    depth = cv2.distanceTransform(
        concavity.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
    )
    significant = depth > float(tool_profile.radius_px) * 0.5
    count, labels = _label(significant)
    if count == 0:
        return [region.copy()]
    sizes = ndimage.sum(significant, labels, index=range(1, count + 1))
    dominant = labels == (int(np.argmax(sizes)) + 1)
    ys, xs = np.nonzero(dominant)
    deepest = int(np.argmax(depth[ys, xs]))
    cut_y, cut_x = float(ys[deepest]), float(xs[deepest])

    region_y, region_x = np.nonzero(region)
    minimum = max(1, int(tool_profile.radius_px))
    best: Optional[Tuple[float, int, float, float]] = None
    for step in range(36):
        angle = math.pi * step / 36.0
        dy, dx = math.sin(angle), math.cos(angle)
        side = (region_y - cut_y) * dx - (region_x - cut_x) * dy
        positive = int((side > 0).sum())
        negative = int((side < 0).sum())
        if positive < minimum or negative < minimum:
            continue
        balance = float(min(positive, negative))
        if best is None or balance > best[0]:
            best = (balance, step, dy, dx)
    if best is None:
        return [region.copy()]
    _balance, _step, dy, dx = best
    seeds = np.zeros(region.shape, dtype=np.int32)
    side = (region_y - cut_y) * dx - (region_x - cut_x) * dy
    positive = np.flatnonzero(side > 0)
    negative = np.flatnonzero(side < 0)
    seeds[region_y[positive[0]], region_x[positive[0]]] = 1
    seeds[region_y[negative[0]], region_x[negative[0]]] = 2
    parts = _watershed_parts(region, seeds, 2)
    if len(parts) < 2:
        return [region.copy()]
    return parts


def decompose_region(
    region_mask: np.ndarray,
    params: DecompositionParameters,
    tool_profile: ToolProfile,
) -> Tuple[List[np.ndarray], str]:
    """Apply a decomposition record; returns ``(parts, effective_mode)``."""

    region = np.asarray(region_mask, dtype=bool)
    if not region.any():
        raise ParametricGeometryError("decomposition needs a non-empty region mask")
    if params.mode == "whole":
        return [region.copy()], "whole"
    if params.mode == "split_by_constriction":
        parts = split_by_constriction(region, tool_profile)
    elif params.mode == "split_by_concavity":
        parts = split_by_concavity(region, tool_profile)
    else:  # pragma: no cover - guarded by the parameter record
        raise ParametricGeometryError(f"unknown decomposition mode {params.mode!r}")
    parts = _merge_to_budget(parts, params)
    if len(parts) < 2:
        # The geometry offered no cut. Returning the whole region keeps the
        # partition total, and the effective mode says so explicitly so the
        # decision record never claims a split that did not happen.
        return [region.copy()], "whole"
    return parts, params.mode


def parts_cover_region(
    parts: List[np.ndarray], region_mask: np.ndarray
) -> Tuple[bool, int]:
    """Whether the parts' union is exactly the region (and how many px differ).

    Returning the pixel difference rather than just a flag keeps the test an
    evidence check: a one-pixel leak is reported as a one-pixel leak.
    """

    region = np.asarray(region_mask, dtype=bool)
    union = np.zeros(region.shape, dtype=bool)
    for part in parts:
        union |= np.asarray(part, dtype=bool)
    difference = int(np.logical_xor(union, region).sum())
    return difference == 0, difference


def decomposition_records(
    region_mask: np.ndarray,
    tool_profile: ToolProfile,
    *,
    modes: Sequence[str] = ("split_by_constriction", "split_by_concavity"),
    max_parts: int = 4,
    min_part_area_px: int = 200,
) -> List[Dict[str, object]]:
    """Declared decompositions of one target mask, with real part masks.

    ``whole`` is never returned: it is the explicit no-decomposition
    organisation, not a decomposition record.  A mode whose real partition has
    fewer than two parts is not offered (the old "split failed -> whole" rule
    is gone).  Every returned entry carries the actual parts so the decision
    layer can present that decomposition as an organisation action.
    """

    region = np.asarray(region_mask, dtype=bool)
    if not region.any():
        return []
    records: List[Dict[str, object]] = []
    for mode in modes:
        params = DecompositionParameters(
            mode=str(mode), max_parts=int(max_parts), min_part_area_px=int(min_part_area_px)
        )
        parts, effective = decompose_region(region, params, tool_profile)
        if str(effective) != str(mode) or len(parts) < 2:
            continue
        complete, difference = parts_cover_region(parts, region)
        if not complete:
            raise ParametricGeometryError(
                f"decomposition {mode!r} left {difference} region pixels unassigned"
            )
        entry_parts = []
        for index, part in enumerate(parts):
            part_mask = np.asarray(part, dtype=bool)
            ys, xs = np.nonzero(part_mask)
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            entry_parts.append(
                {
                    "part_id": f"part:{index}",
                    "mask": np.ascontiguousarray(part_mask[y0:y1, x0:x1]),
                    "local_offset_xy": [int(x0), int(y0)],
                    "area_px": int(part_mask.sum()),
                }
            )
        records.append(
            {
                "decomposition_id": str(mode),
                "mode": str(effective),
                "parameters": params.as_dict(),
                "parts": entry_parts,
            }
        )
    return records
