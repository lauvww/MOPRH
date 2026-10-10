"""External baseline X4: full-basin boustrophedon coverage (plan 4.2).

X4 is the traditional whole-area cleaning reference. It plans over the
allowed cleanable region Ω -- the basin the tool may touch -- instead of the
dirt mask, and sweeps all of it with the same calibrated tool and controller
PRISM uses, ignoring where the dirt actually is. It is deliberately the naive
extremity of the comparison: no dirt geometry, no decomposition, no
selection, just a raster boustrophedon over the whole permitted surface.

Like every external baseline it is an adapter, not a planner: it takes the
region mask, emits routes in exactly the planner's route-dict shape, and
leaves costing and evaluation to the shared system layer. The only reuse of
the planning package is ``path_motion_breakdown`` -- the shared motion
vocabulary -- so the unified execution cost model prices this baseline with
the same sweep/transfer/turn/contact-switch arithmetic it prices a planned
route with.

Coverage semantics: the exported sweep passes cover Ω up to the boundary
slivers a single-direction raster leaves at the region edge (the same
slivers any plain lawnmower leaves). Those slivers are the honest cost of
the reference method, not a bug to hide; the evaluator measures them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from PRISM.utils.candidates import path_motion_breakdown
from PRISM.utils.settings import ActionPointSettings

FULL_BASIN_BOUSTROPHEDON = "full_basin_boustrophedon"
BOUSTROPHEDON_PATTERN = "boustrophedon"


def load_allowed_region_mask(
    allowed_region_path: Path | str,
) -> Optional[np.ndarray]:
    """Load one allowed-region mask as a 2D boolean array.

    Returns ``None`` when the file does not exist. The upstream pipeline
    exports no region mask for clean-gate images (nothing is cleanable
    there), so a missing region is an empty basin rather than a broken
    input. Anything that exists but cannot be read as a single-channel 2D
    image raises, following the runner's mask-loading contract.
    """

    path = Path(allowed_region_path)
    if not path.exists():
        return None
    array = np.array(Image.open(path))
    if array.ndim != 2:
        raise ValueError(
            f"allowed region mask must be single-channel 2D, "
            f"got {array.shape}: {path}"
        )
    return array > 0


def plan_full_basin(
    allowed_region_mask: Optional[np.ndarray],
    settings: ActionPointSettings,
) -> List[Dict[str, object]]:
    """Plan one full-basin boustrophedon sweep over the allowed region Ω.

    Returns a single-element route list in the planner's route-dict shape,
    or ``[]`` when there is no region to sweep (``None`` or an all-zero
    mask). Tool geometry is read from ``settings`` only -- the coverage
    radius and the pass spacing are the same calibrated values the planner
    and the lawnmower candidate use, never re-declared here.

    The sweep is a raster boustrophedon over Ω: parallel scanlines step
    across the region's row extent at the calibrated spacing, each scanline
    is clipped to the region itself (per-row runs, never a bounding box, so
    no sweep point ever leaves Ω), and consecutive scanlines run in
    opposite directions so the tool repositions across one row gap instead
    of retraversing the basin. The first and last region rows are always
    scanned so the top and bottom boundary bands stay inside the tool
    footprint. Passes are sampled at half the spacing, the same density the
    area-sweep candidates export.

    ``planned_path_length_px`` is the full traversal (sweep plus inter-pass
    transfers), and the exported ``path_motion_breakdown`` decomposes that
    same traversal, so ``sweep + transfer`` reproduces the planned length
    exactly -- the single geometry source the evaluator and the execution
    cost model both read.
    """

    if allowed_region_mask is None:
        return []
    region = np.asarray(allowed_region_mask)
    if region.ndim != 2:
        raise ValueError(
            f"allowed region mask must be 2D, got shape {region.shape}"
        )
    binary = region > 0
    if not binary.any():
        return []

    radius_px = float(settings.effective_coverage_diameter_px) / 2.0
    spacing_px = float(settings.route_spacing_px)

    planned_sweep_segments = _boustrophedon_segments(binary, spacing_px)
    if not planned_sweep_segments:
        return []

    polylines = [
        list(segment["action_points_xy"]) for segment in planned_sweep_segments
    ]
    (
        sweep_length_px,
        transfer_length_px,
        turn_count,
        contact_switch_count,
    ) = path_motion_breakdown(polylines, min_run_px=radius_px)
    action_points_xy = [list(point) for polyline in polylines for point in polyline]
    return [
        {
            "planned_sweep_segments": planned_sweep_segments,
            "action_points_xy": action_points_xy,
            "planned_path_length_px": float(sweep_length_px + transfer_length_px),
            "trajectory_primitive_type": FULL_BASIN_BOUSTROPHEDON,
            "trajectory_pattern": FULL_BASIN_BOUSTROPHEDON,
            "cleaning_primitive": {
                "primitive_type": FULL_BASIN_BOUSTROPHEDON,
                "pattern": BOUSTROPHEDON_PATTERN,
                "spacing_px": float(spacing_px),
                "tool_radius_px": float(radius_px),
            },
            "path_motion_breakdown": {
                "sweep_length_px": float(sweep_length_px),
                "transfer_length_px": float(transfer_length_px),
                "turn_count": int(turn_count),
                "contact_switch_count": int(contact_switch_count),
            },
            "empty_pool_fallback": False,
        }
    ]


def plan_full_basin_from_path(
    allowed_region_path: Path | str,
    settings: ActionPointSettings,
) -> List[Dict[str, object]]:
    """Plan X4 for one allowed-region mask file.

    A missing file (clean-gate image) sweeps nothing: the route list is
    empty rather than an error, so a dataset loop can plan every image
    uniformly.
    """

    mask = load_allowed_region_mask(allowed_region_path)
    if mask is None:
        return []
    return plan_full_basin(mask, settings)


def _boustrophedon_segments(
    region: np.ndarray, spacing_px: float
) -> List[Dict[str, object]]:
    """Serpentined scanline passes over Ω, one entry per run per scanline.

    Scanline rows tile the region's row extent at the calibrated spacing,
    with the first and last region rows always included; each row is clipped
    to its own runs inside Ω. The row iteration is a loop over scanlines
    (a few dozen per image), never over pixels, and the run extraction is
    vectorized per row, so a full-frame region plans in a fraction of a
    second.
    """

    step_px = max(1.0, float(spacing_px))
    sample_step_px = max(1.0, step_px / 2.0)
    rows_y, _ = np.nonzero(region)
    y_min, y_max = int(rows_y.min()), int(rows_y.max())
    scanline_rows = list(range(y_min, y_max + 1, int(round(step_px))))
    if scanline_rows[-1] != y_max:
        scanline_rows.append(y_max)

    segments: List[Dict[str, object]] = []
    left_to_right = True
    for row_y in scanline_rows:
        runs = _row_runs(region[row_y])
        if not runs:
            continue
        if not left_to_right:
            runs = [(x_last, x_first) for x_first, x_last in reversed(runs)]
        for x_start, x_end in runs:
            segments.append(
                {
                    "action_points_xy": _resample_run(
                        x_start, x_end, row_y, sample_step_px
                    )
                }
            )
        left_to_right = not left_to_right
    return segments


def _row_runs(row: np.ndarray) -> List[Tuple[int, int]]:
    """Maximal consecutive True intervals of one scanline, left to right."""

    columns = np.flatnonzero(row)
    if columns.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(columns) > 1)
    if breaks.size == 0:
        return [(int(columns[0]), int(columns[-1]))]
    return [
        (int(run[0]), int(run[-1])) for run in np.split(columns, breaks + 1)
    ]


def _resample_run(
    x_start: int, x_end: int, row_y: int, step_px: float
) -> List[List[int]]:
    """Dense polyline samples across one scanline run, endpoints included."""

    span = abs(int(x_end) - int(x_start))
    if span == 0:
        return [[int(x_start), int(row_y)]]
    interval_count = max(1, int(round(span / float(step_px))))
    points: List[List[int]] = []
    for index in range(interval_count + 1):
        x = int(
            round(
                int(x_start)
                + (int(x_end) - int(x_start)) * index / interval_count
            )
        )
        points.append([x, int(row_y)])
    return points
