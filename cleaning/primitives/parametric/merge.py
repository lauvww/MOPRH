"""Adjacent-target merging: one sweep across targets that are within a tool width.

Two targets closer than the tool diameter cannot be cleaned without the tool
already touching both, so sweeping them as one region is a real alternative to
sweeping them separately -- and a *cheaper* one, because it removes a transfer.
It is not, however, always legal: the straight segments that join the two lobes
may leave the allowed cleaning region.

The rule implemented here is therefore a two-part gate:

1. **geometric adjacency** -- the minimum pixel distance between the two targets
   must be strictly smaller than the tool diameter;
2. **region containment** -- when an allowed region is supplied, every point of
   the merged sweep must lie inside it. When no allowed region is supplied the
   result says ``allowed_region_checked=False`` in so many words: an unverified
   plan must not be reported as a verified one.

The merged plan and the per-target plans are returned by the assembler as one
mutually exclusive group, so a decision either merges or does not -- never both.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .parameters import MergeParameters, ParametricGeometryError, ToolProfile


@dataclass(frozen=True)
class MergeFeasibility:
    """The measured facts behind one merge decision."""

    merge_group: Tuple[str, ...]
    gap_px: float
    tool_diameter_px: float
    within_diameter: bool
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
            "allowed_region_checked": bool(self.region_checked),
            "points_outside_allowed_region": int(self.points_outside_allowed_region),
            "feasible": bool(self.feasible),
            "reason": self.reason,
        }


def target_gap_px(first: np.ndarray, second: np.ndarray) -> float:
    """Minimum pixel distance between two binary masks.

    Measured with a distance transform from the first mask, sampled at the
    second mask's pixels: a gap of 0 means the masks touch.
    """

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


def merged_region(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """The union of the targets, bridged by the pixels between them.

    The bridge is the straight morphological closing at the tool diameter: it
    only ever adds pixels of the gap the tool physically spans, never pixels
    further than one tool width away.
    """

    a = np.asarray(first, dtype=bool)
    b = np.asarray(second, dtype=bool)
    union = np.logical_or(a, b)
    radius = 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.morphologyEx(union.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)


def check_merge_feasibility(
    masks_by_target: Dict[str, np.ndarray],
    params: MergeParameters,
    tool_profile: ToolProfile,
    *,
    allowed_region: Optional[np.ndarray] = None,
) -> MergeFeasibility:
    """Measure adjacency (and, when supplied, allowed-region containment)."""

    group = tuple(params.merge_group)
    missing = [name for name in group if name not in masks_by_target]
    if missing:
        raise ParametricGeometryError(
            f"merge group names targets with no mask: {missing}; known: {sorted(masks_by_target)}"
        )
    shapes = {np.asarray(masks_by_target[name], dtype=bool).shape for name in group}
    if len(shapes) != 1:
        raise ParametricGeometryError(
            f"merge group targets have different mask shapes: {sorted(shapes)}"
        )
    union_a = np.asarray(masks_by_target[group[0]], dtype=bool)
    joined = union_a.copy()
    gap = float("inf")
    for name in group[1:]:
        other = np.asarray(masks_by_target[name], dtype=bool)
        gap = min(gap, target_gap_px(joined, other))
        joined = np.logical_or(joined, other)
    diameter = 2.0 * float(tool_profile.radius_px)
    within = bool(gap < diameter)
    outside = 0
    checked = allowed_region is not None
    if checked:
        allowed = np.asarray(allowed_region, dtype=bool)
        if allowed.shape != joined.shape:
            raise ParametricGeometryError(
                f"allowed region shape {allowed.shape} does not match target masks {joined.shape}"
            )
        outside = int(np.logical_and(joined, np.logical_not(allowed)).sum())
    feasible = within and outside == 0
    if not within:
        reason = (
            f"gap {gap:.1f} px is not smaller than the tool diameter {diameter:.1f} px"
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
        region_checked=bool(checked),
        points_outside_allowed_region=int(outside),
        feasible=bool(feasible),
        reason=reason,
    )
