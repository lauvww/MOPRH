"""Feasibility checks that belong to the representation, not to the decision.

Everything here answers "is this geometry executable at all": does it have
points, does it cover anything, does the reverse direction exist, is the plan
non-empty. It never ranks, costs, or prefers: an infeasible item is returned
with its reasons so the exported contract can carry them verbatim.
"""

from __future__ import annotations

from typing import List, Sequence

from ..contracts.geometry import coverage_area
from ..contracts.geometry_validity import GeometryValidity


def validate_unit_geometry(unit) -> GeometryValidity:
    """Per-unit executability: points, coverage, poses."""

    reasons = list(unit.geometry_validity.reasons)
    lines = unit.geometry.get("path_polylines") or []
    if not lines:
        reasons.append("no_path_polylines")
    for line in lines:
        if not line:
            reasons.append("empty_path_polyline")
    if coverage_area(unit.coverage_geometry) == 0:
        reasons.append("coverage_is_empty")
    # A missing pose is not an infeasibility: a directionless single point has
    # no heading. Unknown poses are carried as ``None`` and never guessed.
    unique = list(dict.fromkeys(reasons))
    return GeometryValidity(valid=not unique, reasons=unique)


def validate_plan_geometry(*, plans_units: Sequence, coverage) -> GeometryValidity:
    """Plan-level executability: it must have units that cover something."""

    reasons: List[str] = []
    if not plans_units:
        reasons.append("plan_has_no_motion_units")
    if coverage is not None and coverage_area(coverage) == 0:
        reasons.append("plan_coverage_is_empty")
    return GeometryValidity(valid=not reasons, reasons=reasons)
