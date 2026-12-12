"""Direction variants: forward geometry, reversed geometry, same pass.

A reverse variant is only a *legal* alternative when the forward geometry has
an interior to run through in the other direction: each pass must have at
least two distinct points, and the reversed program must differ from the
forward one. A single-pixel pass has no direction and therefore no variant --
manufacturing one would invent motion the tool cannot perform.

Reversing a pass does not change which pixels the tool touches: the footprint
is a function of the point *set*, not its order. The variant recomputes that
footprint through the same frozen implementation and its poses from the
reversed points, and the test suite asserts the two footprints are identical.
"""

from __future__ import annotations

from copy import deepcopy
from typing import List

import numpy as np

from utils.workspace import coverage_for_route_segments

from ..contracts.enums import MotionDirection
from ..contracts.geometry import coverage_geometry, coverage_origin
from ..contracts.motion_unit import MotionUnit
from ..contracts.pose import poses_from_polylines


def reversal_is_meaningful(unit: MotionUnit) -> tuple:
    """Whether a reverse variant exists, with the reason when it does not."""

    lines = unit.geometry.get("path_polylines") or []
    if not unit.geometry_validity.valid:
        return False, "forward_geometry_is_invalid"
    if not lines:
        return False, "no_path_polylines"
    for line in lines:
        if len({(int(p[0]), int(p[1])) for p in line}) < 2:
            return False, "pass_is_a_single_point"
    forward_points = [tuple(map(int, point)) for line in lines for point in line]
    reverse_points = [tuple(map(int, point)) for line in reversed(lines) for point in reversed(line)]
    if forward_points == reverse_points:
        return False, "reverse_equals_forward"
    return True, ""


def build_direction_variants(
    unit: MotionUnit, *, radius_px: float, region_mask
) -> List[MotionUnit]:
    """Forward unit plus its reverse sibling, sharing ``geometry_unit_id``.

    The variant keeps the same ``plan_id`` and ``geometry_unit_id``: it is the
    same physical pass run the other way, so selecting both is never allowed
    and selecting one always covers the same area.
    """

    allowed, _reason = reversal_is_meaningful(unit)
    if not allowed:
        return [unit]

    ox, oy = coverage_origin(unit.coverage_geometry)
    forward_lines = [
        [[int(point[0]), int(point[1])] for point in line]
        for line in unit.geometry["path_polylines"]
    ]
    reverse_lines = [list(reversed(line)) for line in reversed(forward_lines)]

    mask = np.asarray(region_mask, dtype=bool)
    local_lines = [
        [[point[0] - ox, point[1] - oy] for point in line] for line in reverse_lines
    ]
    footprint, _bounds = coverage_for_route_segments(
        mask.shape,
        [{"action_points_xy": line} for line in local_lines],
        radius_px,
    )
    # The forward unit's footprint is its tool pass intersected with the target
    # mask; the reverse variant must be the same intersection, or the two
    # variants would claim different coverage for the same physical pass.
    footprint = np.logical_and(footprint, mask)
    entry, exit_pose = poses_from_polylines(reverse_lines)

    clone = deepcopy(unit)
    clone.unit_id = f"{unit.geometry_unit_id}:reverse"
    clone.variant_id = "reverse"
    clone.motion_direction = MotionDirection.REVERSE.value
    clone.entry_pose = entry
    clone.exit_pose = exit_pose
    clone.geometry = {
        **unit.geometry,
        "path_polylines": reverse_lines,
        "motion_direction": MotionDirection.REVERSE.value,
    }
    clone.raw_descriptors = {
        **unit.raw_descriptors,
        "motion_direction": MotionDirection.REVERSE.value,
    }
    clone.coverage_geometry = coverage_geometry(footprint, (ox, oy))
    return [unit, clone]
