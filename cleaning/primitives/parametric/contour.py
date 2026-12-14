"""Parametric contour-following geometry: loop order, winding, start vertex.

The frozen ``contour_candidate`` extracts every loop with
``cv2.findContours(..., RETR_CCOMP, ...)``, sorts the loops by decreasing area,
keeps OpenCV's winding, starts each loop at vertex 0 and closes it by repeating
vertex 0. This module parameterises the three choices that change the *program*
without changing which pixels the tool touches:

* which loop runs first (and whether loops go largest or smallest first),
* the winding of every loop (``as_found`` / ``ccw`` / ``cw``), decided by the
  sign of the shoelace area rather than by an OpenCV flag, so it is a property
  of the polyline the plan actually declares;
* the vertex the loop starts on.

Coverage is a function of the point *set*, so every one of these variants
covers exactly the same pixels as the default. What changes is the entry pose,
the order of the points, and therefore every inter-loop connector -- which is
where the transfer cost and the direction of travel live.

``instantiate_contour_plan`` delegates footprint/coverage accounting to
``utils.candidates._candidate_from_path``, the same entry the kernel uses.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import cv2
import numpy as np

from utils.candidates import TrajectoryCandidate, _candidate_from_path, _resample
from utils.primitives import CONTOUR_FOLLOW, CONTOUR_FOLLOWING

from .parameters import (
    ContourGeometryParameters,
    ParametricGeometryError,
    ToolProfile,
)


def _signed_area(points: Sequence[Sequence[int]]) -> float:
    """Shoelace area of an open loop; positive is counter-clockwise in (x, y)."""

    if len(points) < 3:
        return 0.0
    array = np.asarray([[float(p[0]), float(p[1])] for p in points], dtype=np.float64)
    x = array[:, 0]
    y = array[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _loops(region_mask: np.ndarray) -> List[List[List[int]]]:
    """Every loop of the region, largest first (the kernel's own extraction)."""

    binary = np.asarray(region_mask, dtype=bool)
    if not binary.any():
        return []
    contours, _ = cv2.findContours(
        binary.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    ordered = sorted(contours, key=lambda contour: -cv2.contourArea(contour))
    loops: List[List[List[int]]] = []
    for contour in ordered:
        if len(contour) < 3:
            continue
        dense = [[int(point[0][0]), int(point[0][1])] for point in contour]
        if len(dense) < 2:
            continue
        loops.append(dense)
    return loops


def contour_loop_count(region_mask: np.ndarray) -> int:
    """How many loops a region declares; 0 means the family is unavailable."""

    return len(_loops(region_mask))


def _rotate(loop: List[List[int]], offset: int) -> List[List[int]]:
    if not loop:
        return loop
    step = int(offset) % len(loop)
    return loop[step:] + loop[:step]


def _orient(loop: List[List[int]], orientation: str) -> List[List[int]]:
    if orientation == "as_found":
        return loop
    area = _signed_area(loop)
    if area == 0.0:
        return loop
    counter_clockwise = area > 0.0
    if (orientation == "ccw") == counter_clockwise:
        return loop
    return list(reversed(loop))


def _approx(loop: Sequence[Sequence[int]]) -> List[List[int]]:
    """The loop as an exported boundary polygon (the kernel's own tolerance)."""

    array = np.asarray([[int(p[0]), int(p[1])] for p in loop], dtype=np.int32)
    approx = cv2.approxPolyDP(array.reshape(-1, 1, 2), 2.0, True)
    return [[int(p[0]), int(p[1])] for p in approx.reshape(-1, 2)]


def instantiate_contour_plan(
    region_mask: np.ndarray,
    params: ContourGeometryParameters,
    tool_profile: ToolProfile,
) -> TrajectoryCandidate:
    """One contour-follow candidate for one declared parameter record.

    The default record (``start_contour_index=0``, ``orientation="as_found"``,
    ``start_vertex_offset=0``, ``loop_order="largest_first"``) reproduces
    ``utils.candidates.contour_candidate`` point for point.
    """

    binary = np.asarray(region_mask, dtype=bool)
    if not binary.any():
        raise ParametricGeometryError("contour follow needs a non-empty region mask")
    loops = _loops(binary)
    if not loops:
        raise ParametricGeometryError(
            "no loop with at least three vertices: the region has no followable boundary"
        )
    ordered = list(loops)
    if params.loop_order == "smallest_first":
        ordered = list(reversed(ordered))
    start = int(params.start_contour_index) % len(ordered)
    if start:
        ordered = ordered[start:] + ordered[:start]
    prepared = [
        _orient(_rotate(loop, params.start_vertex_offset), params.orientation)
        for loop in ordered
    ]

    step = max(1.0, float(tool_profile.spacing_px) / 2.0)
    program: List[List[List[int]]] = []
    transitions: List[Dict[str, Sequence[int]]] = []
    for loop in prepared:
        # Close the loop so the boundary is one continuous circuit.
        closed = list(loop) + [list(loop[0])]
        polyline = _resample(closed, step)
        if program:
            connector = [program[-1][-1], polyline[0]]
            program.append(connector)
            transitions.append(
                {
                    "start": [int(connector[0][0]), int(connector[0][1])],
                    "end": [int(connector[1][0]), int(connector[1][1])],
                }
            )
        program.append(polyline)
    if not program:
        raise ParametricGeometryError("the contour program came out empty")

    exported = [_approx(loop) for loop in prepared]
    primitive = {
        "primitive_type": CONTOUR_FOLLOW,
        "pattern": CONTOUR_FOLLOWING,
        "execution_mode": "continuous",
        "contours": exported,
        # The straight moves between loops are real traversal: the executor
        # must replay them, and the swept credit must account for exactly the
        # same geometry, so both sides read this list.
        "transition_segments": transitions,
        "tool_radius": float(tool_profile.radius_px),
        "contour_count": len(exported),
    }
    candidate = _candidate_from_path(
        binary,
        candidate_type=CONTOUR_FOLLOW,
        pattern=CONTOUR_FOLLOWING,
        anchor_points=[program[0][0]],
        path_polylines=program,
        primitive=primitive,
        radius_px=float(tool_profile.radius_px),
        spacing_px=float(tool_profile.spacing_px),
    )
    if candidate is None:
        raise ParametricGeometryError(
            "the contour program produced no coverage; refusing to emit an empty plan"
        )
    return candidate


def default_contour_parameters() -> ContourGeometryParameters:
    """The kernel's member of the family, named explicitly."""

    return ContourGeometryParameters(
        start_contour_index=0,
        orientation="as_found",
        start_vertex_offset=0,
        loop_order="largest_first",
    )


def contour_parameter_candidates(region_mask: np.ndarray) -> List[ContourGeometryParameters]:
    """The discrete contour choices this region can actually support."""

    loops = _loops(region_mask)
    if not loops:
        return []
    options: List[ContourGeometryParameters] = [
        ContourGeometryParameters(
            start_contour_index=index,
            orientation=orientation,
            start_vertex_offset=0,
            loop_order=order,
        )
        for order in ("largest_first", "smallest_first")
        for index in range(min(2, len(loops)))
        for orientation in ("as_found", "ccw", "cw")
    ]
    # A vertex offset is only a distinct program when the loop is long enough
    # for the rotation to move the entry point somewhere else.
    if len(loops[0]) >= 6:
        options.append(
            ContourGeometryParameters(
                start_contour_index=0,
                orientation="as_found",
                start_vertex_offset=len(loops[0]) // 2,
                loop_order="largest_first",
            )
        )
    return options
