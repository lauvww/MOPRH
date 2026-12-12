from __future__ import annotations

import math
from dataclasses import dataclass

#: Two poses closer than this are the same point on the surface: the tool
#: cannot be lifted and re-engaged without travelling, so no engagement event
#: exists between them. It is a floating-point tolerance on pixel coordinates,
#: not a physical clearance model. Both the plan's own engagement count and
#: the transition matrix use this one value so they can never disagree.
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
