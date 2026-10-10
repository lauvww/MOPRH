"""External baseline X1: BCD cellular decomposition + boustrophedon coverage.

Research plan section 4.2 (X1): the classic open-loop coverage baseline. The
dirt region is decomposed into cells by Boustrophedon Cellular Decomposition
(BCD; Choset & Pignon, "Exact cellular decompositions in terms of critical
points of level set functions", and Choset et al., IEEE T-Ro 2000), every
cell is swept with a tool-spaced boustrophedon pattern, and the cells are
visited in order, the straight moves between them priced as transfers.

This module is an ADAPTATION of the published method, not a reproduction of
it. Choset's decomposition is defined on polygonal maps with exact critical
points; here it is realised on the raster mask the planner itself receives.
One axis-aligned direction is chosen as the scan direction; a scan line's
coverage intervals are its maximal runs of dirt, and a cell boundary is cut
wherever the interval count changes between neighbouring scan lines -- the
raster equivalent of crossing an obstacle boundary. Inside a cell the
interval count is constant, so every dirt band is swept by parallel passes
spaced by the calibrated tool spacing. Passes are clipped to the mask run by
run (never to a bounding box, and never extended past the dirt), so no sweep
centreline enters a hole, and the first and last row of every band is always
scanned so the boundary bands stay inside the tool footprint. The boundary
slivers a fixed-direction raster leaves where a slope retreats faster than
the footprint reaches between two passes are the honest residue of the
method, the same slivers any plain lawnmower leaves; the shared evaluator
measures them rather than hiding them.

The scan direction is the one free parameter BCD leaves open. It is resolved
here per mask by planning both axis-aligned directions and keeping the one
whose tool footprint covers more of the INPUT mask -- a decision made purely
on the geometry the planner is allowed to see (its own footprint over its own
input), never on upstream information or reference masks, with the column
scan as the deterministic default whenever the two tie. The reason the
parameter matters is visible on sparse, diagonal stains: a streak crossed by
short passes can leave whole lobes of dirt between two passes, while the
transposed scan sweeps along them.

Like every external baseline this is an adapter, not a planner: it consumes
the same final mask and tool calibration PRISM plans from, emits routes in
exactly the planner's route-dict shape, and leaves costing and evaluation to
the shared system layer. Tool geometry is read from ``settings`` only --
``effective_coverage_diameter_px / 2`` for the footprint radius and
``route_spacing_px`` for the pass spacing, the same two values
``utils.candidates.lawnmower_candidate`` is generated with, never
re-declared here. The only reuse of the planning package is
``path_motion_breakdown`` -- the shared motion vocabulary -- so the frozen
execution cost model prices this baseline with the same
sweep/transfer/turn/contact-switch arithmetic it prices a planned route
with.

One route is emitted per 8-connected component of the mask -- the same
one-route-per-independent-target shape
``utils.planner.action_routes_for_mask`` exports -- carrying that
component's own cell decomposition. Unlike the planner, no target is dropped
for being small: a classic coverage planner plans every region it is given,
and target filtering is PRISM's consolidation layer, not the baseline's
business.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np

from PRISM.utils.candidates import path_motion_breakdown
from PRISM.utils.settings import ActionPointSettings
from PRISM.utils.workspace import coverage_for_route_segments

BOUSTROPHEDON_PRIMITIVE = "boustrophedon"
BOUSTROPHEDON_SWEEP_PATTERN = "boustrophedon"
BOUSTROPHEDON_PATTERN = "boustrophedon_cells"
SCAN_COLUMNS = "columns"
SCAN_ROWS = "rows"


def plan_boustrophedon(
    mask: np.ndarray,
    settings: ActionPointSettings,
) -> List[Dict[str, object]]:
    """Plan BCD + boustrophedon routes for one dirt mask.

    ``mask`` is the final binary dirt mask (bool or 0-255), the same input
    the planner receives; ``settings`` supplies the tool calibration. Returns
    one route dict per 8-connected component in the planner's route-dict
    shape, ordered top-to-bottom then left-to-right by component bounding
    box, or ``[]`` for an empty mask.

    Each route carries the contract the shared evaluator prices:
    ``planned_sweep_segments`` (the sweep polylines in image coordinates),
    ``action_points_xy`` (the same points flattened), the exported
    ``planned_path_length_px`` (sweep plus inter-pass transfers, including
    the moves between cells), the ``path_motion_breakdown`` decomposed from
    that same geometry so ``sweep + transfer`` reproduces the planned length
    exactly, and the compact ``cleaning_primitive`` recording the tool
    spacing, the tool radius, the scan direction and the cell decomposition.
    """

    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError(f"mask must be a 2D array, got shape {array.shape}")
    binary = array > 0
    if not binary.any():
        return []

    radius_px = float(settings.effective_coverage_diameter_px) / 2.0
    spacing_px = float(settings.route_spacing_px)

    plans = {
        direction: _plan_scan(binary, spacing_px, radius_px, direction)
        for direction in (SCAN_COLUMNS, SCAN_ROWS)
    }
    # The scan direction is resolved on the input mask's own geometry: the
    # plan whose footprint covers more dirt wins, the column scan keeps the
    # mask on an exact tie. No reference or upstream geometry is consulted.
    covered = {
        direction: _covered_dirt_pixels(binary, routes, radius_px)
        for direction, routes in plans.items()
    }
    if covered[SCAN_ROWS] > covered[SCAN_COLUMNS]:
        return plans[SCAN_ROWS]
    return plans[SCAN_COLUMNS]


def _plan_scan(
    binary: np.ndarray,
    spacing_px: float,
    radius_px: float,
    direction: str,
) -> List[Dict[str, object]]:
    """Plan every component of the mask under one BCD scan direction.

    ``SCAN_ROWS`` is the exact transpose of ``SCAN_COLUMNS``: the mask is
    transposed, the column-scan decomposition runs unchanged, and the
    resulting geometry is mapped back to image coordinates, so both
    directions share one implementation of the method instead of two.
    """

    transpose = direction == SCAN_ROWS
    work = np.ascontiguousarray(binary.T) if transpose else binary
    component_count, _, stats, _ = cv2.connectedComponentsWithStats(
        work.astype(np.uint8), connectivity=8
    )
    entries: List[Tuple[int, int, Dict[str, object]]] = []
    for index in sorted(
        range(1, int(component_count)),
        key=lambda label: (
            int(stats[label, cv2.CC_STAT_TOP]),
            int(stats[label, cv2.CC_STAT_LEFT]),
            int(label),
        ),
    ):
        left = int(stats[index, cv2.CC_STAT_LEFT])
        top = int(stats[index, cv2.CC_STAT_TOP])
        width = int(stats[index, cv2.CC_STAT_WIDTH])
        height = int(stats[index, cv2.CC_STAT_HEIGHT])
        crop = work[top : top + height, left : left + width]
        cells = _decompose_cells(crop)
        polylines = _cell_boustrophedon(crop, cells, spacing_px)
        if not polylines:
            continue
        # Cells are ranges along the scan axis: image columns for a column
        # scan, image rows for a row scan (the working frame's column axis is
        # the image's y axis once transposed, so the crop's left offset is
        # the right shift on both axes).
        cell_scan_ranges = [
            [int(cell_first) + left, int(cell_last) + left]
            for cell_first, cell_last in cells
        ]
        if transpose:
            # A point (x, y) of the transposed frame is (y, x) in the image.
            origin_x, origin_y = top, left
            polylines = [[[y, x] for x, y in polyline] for polyline in polylines]
        else:
            origin_x, origin_y = left, top
        global_polylines = [
            [[int(x) + origin_x, int(y) + origin_y] for x, y in polyline]
            for polyline in polylines
        ]
        entries.append(
            (
                origin_y,
                origin_x,
                _route_dict(
                    global_polylines,
                    cell_scan_ranges=cell_scan_ranges,
                    spacing_px=spacing_px,
                    radius_px=radius_px,
                    direction=direction,
                ),
            )
        )
    entries.sort(key=lambda entry: (entry[0], entry[1]))
    return [route for _, _, route in entries]


def _route_dict(
    polylines: Sequence[Sequence[Sequence[int]]],
    *,
    cell_scan_ranges: Sequence[Sequence[int]],
    spacing_px: float,
    radius_px: float,
    direction: str,
) -> Dict[str, object]:
    """Build one route dict in the planner's exported shape.

    The motion breakdown is computed from the exported polylines and the
    planned length is their sweep plus transfer sum, so the identity the
    evaluator relies on holds by construction rather than by bookkeeping.
    ``cell_scan_ranges`` are the BCD cell boundaries along the scan axis in
    image coordinates (x for a column scan, y for a row scan).
    """

    planned_sweep_segments = [
        {"action_points_xy": [list(point) for point in polyline]}
        for polyline in polylines
    ]
    (
        sweep_length_px,
        transfer_length_px,
        turn_count,
        contact_switch_count,
    ) = path_motion_breakdown(polylines, min_run_px=radius_px)
    action_points_xy = [
        list(point) for polyline in polylines for point in polyline
    ]
    return {
        "planned_sweep_segments": planned_sweep_segments,
        "action_points_xy": action_points_xy,
        "planned_path_length_px": float(sweep_length_px + transfer_length_px),
        "trajectory_primitive_type": BOUSTROPHEDON_PRIMITIVE,
        "trajectory_pattern": BOUSTROPHEDON_PATTERN,
        "cleaning_primitive": {
            "primitive_type": BOUSTROPHEDON_PRIMITIVE,
            "pattern": BOUSTROPHEDON_SWEEP_PATTERN,
            "spacing_px": float(spacing_px),
            "tool_radius_px": float(radius_px),
            "scan_direction": str(direction),
            "cell_count": int(len(cell_scan_ranges)),
            "cell_scan_ranges": [
                [int(first), int(last)] for first, last in cell_scan_ranges
            ],
        },
        "path_motion_breakdown": {
            "sweep_length_px": float(sweep_length_px),
            "transfer_length_px": float(transfer_length_px),
            "turn_count": int(turn_count),
            "contact_switch_count": int(contact_switch_count),
        },
        "empty_pool_fallback": False,
    }


def _covered_dirt_pixels(
    binary: np.ndarray,
    routes: Sequence[Dict[str, object]],
    radius_px: float,
) -> int:
    """Dirt pixels inside the union of one plan's tool footprints.

    Uses the same footprint geometry and the same accounting segments the
    evaluator recomputes coverage from, so the direction comparison and the
    reported measure can never disagree about what a pass cleans.
    """

    segments = [
        segment
        for route in routes
        for segment in (route.get("planned_sweep_segments") or [])
    ]
    if not segments:
        return 0
    coverage, _ = coverage_for_route_segments(binary.shape, segments, radius_px)
    return int(np.logical_and(binary, coverage).sum())


def _decompose_cells(crop: np.ndarray) -> List[Tuple[int, int]]:
    """Cut one component into BCD cells along the scan direction.

    A scan line's coverage intervals are its maximal runs of dirt; the
    interval count is constant inside a cell and changes only where an
    obstacle boundary is crossed, so a cut is placed between every pair of
    neighbouring scan lines whose counts differ. Returns inclusive
    ``(first, last)`` scan-line ranges covering the whole crop; a component
    with no obstacle inside is a single cell.
    """

    height, width = int(crop.shape[0]), int(crop.shape[1])
    if height == 0 or width == 0:
        return []
    interval_counts = np.count_nonzero(crop[1:, :] & ~crop[:-1, :], axis=0)
    interval_counts = interval_counts + crop[0, :]
    changes = np.flatnonzero(interval_counts[1:] != interval_counts[:-1])
    bounds = [0]
    bounds.extend(int(change) + 1 for change in changes)
    bounds.append(width)
    return [(bounds[i], bounds[i + 1] - 1) for i in range(len(bounds) - 1)]


def _cell_boustrophedon(
    crop: np.ndarray,
    cells: Sequence[Tuple[int, int]],
    spacing_px: float,
) -> List[List[List[int]]]:
    """Serpentined sweep passes of every cell, in execution order.

    Inside a cell the sweep runs along the scan-perpendicular direction.
    Each dirt band of the cell is covered by pass lines spaced by the tool
    spacing with the band's first and last lines always included, every pass
    is clipped to the mask runs of its own line, and consecutive passes run
    in opposite directions so the tool repositions across one gap instead of
    retraversing the cell. Cells are emitted in scan order and the
    serpentine direction carries across them, so the whole route is one
    ordered polyline program whose inter-pass moves are the transfers.
    """

    step_px = max(1.0, float(spacing_px))
    sample_step_px = max(1.0, step_px / 2.0)
    polylines: List[List[List[int]]] = []
    left_to_right = True
    for cell_first, cell_last in cells:
        cell = crop[:, cell_first : cell_last + 1]
        for band_first, band_last in _dirt_bands(cell):
            pass_lines = list(range(band_first, band_last, int(round(step_px))))
            if not pass_lines or pass_lines[-1] != band_last:
                pass_lines.append(band_last)
            for line in pass_lines:
                runs = _line_runs(cell[line])
                if not runs:
                    continue
                if not left_to_right:
                    runs = [
                        (run_last, run_first)
                        for run_first, run_last in reversed(runs)
                    ]
                for run_first, run_last in runs:
                    polylines.append(
                        _resample_run(
                            cell_first + run_first,
                            cell_first + run_last,
                            line,
                            sample_step_px,
                        )
                    )
                left_to_right = not left_to_right
    return polylines


def _dirt_bands(cell: np.ndarray) -> List[Tuple[int, int]]:
    """Maximal contiguous line ranges in which the cell holds any dirt.

    Obstacles the decomposition cut around break the scan-perpendicular axis
    into bands; each band is swept on its own so the pass spacing stays at
    the tool spacing instead of stretching across an obstacle.
    """

    lines_with_dirt = np.flatnonzero(cell.any(axis=1))
    if lines_with_dirt.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(lines_with_dirt) > 1)
    if breaks.size == 0:
        return [(int(lines_with_dirt[0]), int(lines_with_dirt[-1]))]
    return [
        (int(band[0]), int(band[-1]))
        for band in np.split(lines_with_dirt, breaks + 1)
    ]


def _line_runs(line: np.ndarray) -> List[Tuple[int, int]]:
    """Maximal consecutive True intervals of one scan line, in scan order."""

    positions = np.flatnonzero(line)
    if positions.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(positions) > 1)
    if breaks.size == 0:
        return [(int(positions[0]), int(positions[-1]))]
    return [
        (int(run[0]), int(run[-1])) for run in np.split(positions, breaks + 1)
    ]


def _resample_run(
    start: int, end: int, line: int, step_px: float
) -> List[List[int]]:
    """Dense polyline samples across one pass, endpoints included.

    Sampled at half the pass spacing -- the same density the area-sweep
    candidates export -- so the accounting geometry the evaluator dilates
    and the program the executor regenerates describe the same motion.
    """

    span = abs(int(end) - int(start))
    if span == 0:
        return [[int(start), int(line)]]
    interval_count = max(1, int(round(span / float(step_px))))
    points: List[List[int]] = []
    for index in range(interval_count + 1):
        position = int(
            round(
                int(start) + (int(end) - int(start)) * index / interval_count
            )
        )
        points.append([position, int(line)])
    return points
