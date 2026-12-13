from __future__ import annotations

import math
from dataclasses import dataclass

#: Coordinate tolerance for the declared geometric contact model, not a
#: physical assertion that equal positions forbid a tool lift.
CONTIGUOUS_EPSILON_PX = 1e-6


@dataclass(frozen=True)
class Pose:
    """Entry or exit pose of one motion unit, in image pixels.

    ``heading_rad`` is ``None`` when the underlying geometry has no direction
    (a single point); callers must not invent an angle for it.
    """

    x: float
    y: float
    heading_rad: float | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.x)) or not math.isfinite(float(self.y)):
            raise ValueError("pose coordinates must be finite")
        if self.heading_rad is not None and not math.isfinite(float(self.heading_rad)):
            raise ValueError("pose heading must be finite or None")


def continues_motion_pass(source_key, target_key, source_exit, target_entry) -> bool:
    """Whether this *pair* joins adjacent fragments of one directed pass.

    Keys are (plan_id, pass_id, fragment_index, motion_direction). A fragment
    may be visited after an unrelated unit, but that hop is ordinary travel.
    Local raster headings need not agree: in-pass turns already own the seam.
    """

    if source_key is None or target_key is None or source_exit is None or target_entry is None:
        return False
    plan, pass_id, index, direction = source_key
    other_plan, other_pass, other_index, other_direction = target_key
    if not pass_id or (plan, pass_id, direction) != (other_plan, other_pass, other_direction):
        return False
    if direction not in ("forward", "reverse"):
        return False
    step = 1 if direction == "forward" else -1
    return (
        int(other_index) == int(index) + step
        and math.hypot(target_entry.x - source_exit.x, target_entry.y - source_exit.y)
        <= CONTIGUOUS_EPSILON_PX
    )


def poses_from_polylines(polylines, origin_xy=(0.0, 0.0)):
    """Derive first-entry/last-exit poses from existing ordered geometry.

    The geometry is only read, never altered: this is the single conversion
    from "ordered points" to "where the tool starts and stops".
    """

    lines = [line for line in polylines if line]
    if not lines:
        return None, None
    ox, oy = float(origin_xy[0]), float(origin_xy[1])

    def angle(first, second):
        dx = float(second[0]) - float(first[0])
        dy = float(second[1]) - float(first[1])
        return None if math.hypot(dx, dy) <= 1e-9 else math.atan2(dy, dx)

    first, last = lines[0], lines[-1]
    return (
        Pose(
            float(first[0][0]) + ox,
            float(first[0][1]) + oy,
            angle(first[0], first[1]) if len(first) > 1 else None,
        ),
        Pose(
            float(last[-1][0]) + ox,
            float(last[-1][1]) + oy,
            angle(last[-2], last[-1]) if len(last) > 1 else None,
        ),
    )
