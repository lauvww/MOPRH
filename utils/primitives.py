"""Frame-independent cleaning-primitive constants and globalization.

A candidate trajectory is exported as a compact motion primitive (pattern,
boundary, spacing, tool radius) rather than a dense waypoint cloud. Exported VLA
data has exactly one coordinate frame (image pixels), so a primitive planned in
region-local coordinates must be converted to image coordinates before export.
This module holds the primitive-type constants, the scalar/geometry key
partition and the region-local to image-pixel conversion.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

BRANCH_SWEEP = "branch_sweep"
AREA_SWEEP = "area_sweep"
CONTOUR_FOLLOW = "contour_follow"

SKELETON_TRAVERSAL = "skeleton_traversal"
LAWNMOWER = "lawnmower"
SPIRAL = "spiral"
CONTOUR_FOLLOWING = "contour_following"

# Scalar (frame-independent) primitive keys; every other key is geometry and
# must be recognised by ``globalize_primitive_geometry``.
PRIMITIVE_SCALAR_KEYS = frozenset(
    {
        "primitive_type",
        "pattern",
        "execution_mode",
        "strip_spacing_px",
        "strip_spacing_actual_px",
        "tool_radius",
        "sweep_axis",
        "start_radius",
        "arm_spacing",
        "turns",
        "direction",
        "sample_step_px",
        "contour_count",
        "frame",
        "origin_xy",
    }
)
PRIMITIVE_GEOMETRY_KEYS = frozenset(
    {"boundary", "strips", "contours", "transition_segments", "start_point", "center"}
)


def globalize_primitive_geometry(
    primitive: Dict[str, object], origin_xy: Tuple[int, int]
) -> Dict[str, object]:
    """Convert a candidate primitive from region-local to image coordinates.

    Exported VLA data has exactly one coordinate frame (image pixels), so the
    primitive geometry must land in the same frame as ``action_points_xy`` and
    ``bbox_from_mask_xyxy``. Any primitive key that is neither scalar nor a
    known geometry field is an error: silently skipping it would ship geometry
    in the wrong frame, which is the exact failure mode this conversion exists
    to prevent.
    """

    ox, oy = int(origin_xy[0]), int(origin_xy[1])

    def _point(point: Sequence[float]) -> List[int]:
        return [int(round(float(point[0]))) + ox, int(round(float(point[1]))) + oy]

    out: Dict[str, object] = dict(primitive)
    if "boundary" in out:
        out["boundary"] = [_point(p) for p in out["boundary"]]  # type: ignore[union-attr]
    if "strips" in out:
        out["strips"] = [
            {"start": _point(strip["start"]), "end": _point(strip["end"])}
            for strip in out["strips"]  # type: ignore[index]
        ]
    if "contours" in out:
        out["contours"] = [
            [_point(p) for p in contour]
            for contour in out["contours"]  # type: ignore[index]
        ]
    if "transition_segments" in out:
        out["transition_segments"] = [
            {"start": _point(seg["start"]), "end": _point(seg["end"])}
            for seg in out["transition_segments"]  # type: ignore[index]
        ]
    if "start_point" in out:
        out["start_point"] = _point(out["start_point"])  # type: ignore[arg-type]
    if "center" in out:
        out["center"] = [
            float(out["center"][0]) + ox,  # type: ignore[index]
            float(out["center"][1]) + oy,  # type: ignore[index]
        ]
    unknown = set(out) - PRIMITIVE_SCALAR_KEYS - PRIMITIVE_GEOMETRY_KEYS
    if unknown:
        raise ValueError(
            f"cleaning primitive has unhandled geometry keys: {sorted(unknown)}"
        )
    out["frame"] = "image_pixels"
    out["origin_xy"] = [ox, oy]
    return out
