"""External baseline X3: Krupke's ALENEX24 partial-coverage planner (plan 4.2).

The one external baseline that uses the authors' own implementation: the
near-optimal coverage-path-planning pipeline of Krupke (ALENEX 2024,
https://github.com/d-krupke/ALENEX24-partial-coverage-path-planning),
adapted to run without a Gurobi license by porting its solver backend to
scipy's bundled HiGHS and its matching to networkx (see PATCH_NOTES.md in
the external tree). The algorithm itself -- fractional LP over vertex
passages with turn costs, atomic-strip matching, cycle cover, prize-
collecting-Steiner cycle connecting, integralizing branch phases -- is the
authors' code, unchanged; the port only swaps the backend the models are
handed to.

Instance construction (the adapter's own adaptation, documented honestly):
the raster dirt mask is discretised into a square grid whose step is the
calibrated tool diameter, mirroring the authors' RegularSquare conversion
(4-neighbour unit graph, tool covering one cell per pass). A cell is
MANDATORY when the mask intersects it and free-to-skip otherwise -- the
raster equivalent of their polygon region vertices: the tour may transit
clean cells at no coverage benefit, exactly as their model allows. The
method's INTERNAL touring weights are derived from the same frozen
execution cost model every other method is priced by (distance factor =
one cell width of sweep time, turn factor = one billed turn per pi of
heading change), so the internal optimisation is guided by the shared
controller physics rather than by arbitrary numbers; the OFFICIAL numbers
still come exclusively from the common evaluator, which re-prices the
exported geometry.

The LNS improvement layers (``cc_opt_steps``/``t_opt_steps``) are disabled
by default: on sparse raster instances they dominate the runtime (650 s
to 50 s per image) while the core pipeline is unchanged. This is a
tractability adaptation, not an algorithm change, and it is recorded in
the exported route's ``cleaning_primitive`` audit block.

The external tree lives outside this repository
(``DevTools/ALENEX24-partial-coverage-path-planning-main`` next to the other
locally installed toolchains); this adapter imports it lazily so the rest
of ``system/`` works without it, and raises a clear error naming the
expected location when it is missing.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from PRISM.utils.candidates import path_motion_breakdown
from PRISM.utils.settings import ActionPointSettings

_EXTERNAL_ROOT = (
    Path(__file__).resolve().parents[3]
    / "DevTools"
    / "ALENEX24-partial-coverage-path-planning-main"
)
_EXTERNAL_SRC = _EXTERNAL_ROOT / "src"

KRUPKE_PRIMITIVE = "krupke_alenex24"
KRUPKE_PATTERN = "krupke_alenex24_turn_cost_tour"


def _ensure_external_importable() -> None:
    """Make the (ported) authors' implementation importable.

    The tree is a local dependency of this baseline only; nothing else in
    PRISM may rely on it. A missing tree is a missing input, so it raises
    rather than silently degrading.
    """

    if not _EXTERNAL_SRC.is_dir():
        raise FileNotFoundError(
            "X3 (Krupke) needs the ported authors' implementation at "
            f"{_EXTERNAL_ROOT} (upstream: "
            "https://github.com/d-krupke/ALENEX24-partial-coverage-path-"
            "planning, see PATCH_NOTES.md there)."
        )
    root = str(_EXTERNAL_SRC)
    if root not in sys.path:
        sys.path.insert(0, root)


def _grid_instance_from_mask(
    binary: np.ndarray, settings: ActionPointSettings, cell_px: int
):
    """Build the authors' PointBasedInstance from the raster mask.

    Vertices are the cell centres of the tool-diameter grid over the mask's
    bounding box, connected in the 4-neighbourhood of the RegularSquare
    conversion. Dirt-intersecting cells must be covered; every other cell
    is free to skip (zero opportunity loss), giving the tour transit
    space without forcing it to sweep clean surface.
    """

    import networkx as nx

    from pcpptc.grid_solver.grid_instance import (
        CoverageNecessities,
        OptionalCoverage,
        PointBasedInstance,
        PointVertex,
        SimpleCoverage,
        SimpleTouringCosts,
    )

    height, width = binary.shape
    rows = height // cell_px + (1 if height % cell_px else 0)
    cols = width // cell_px + (1 if width % cell_px else 0)

    mandatory = np.zeros((rows, cols), dtype=bool)
    for row in range(rows):
        for col in range(cols):
            mandatory[row, col] = binary[
                row * cell_px : (row + 1) * cell_px,
                col * cell_px : (col + 1) * cell_px,
            ].any()

    vertices: Dict = {}
    graph = nx.Graph()
    for row in range(rows):
        for col in range(cols):
            vertex = PointVertex(float(col), float(row))
            vertices[(col, row)] = vertex
            graph.add_node(vertex)
            if col > 0:
                graph.add_edge(vertices[(col - 1, row)], vertex)
            if row > 0:
                graph.add_edge(vertices[(col, row - 1)], vertex)

    necessities = CoverageNecessities(OptionalCoverage())
    for row, col in zip(*np.nonzero(mandatory)):
        necessities[vertices[(int(col), int(row))]] = SimpleCoverage()

    from ..cost import default_execution_model

    model = default_execution_model(settings)
    cell_mm = float(cell_px) * float(settings.deployment_mm_per_px)
    touring_costs = SimpleTouringCosts(
        # One cell traversal = one sweep width at the calibrated speed; a
        # pi heading change = one billed controller turn. Both constants
        # come from the frozen execution cost model -- nothing here is
        # freehand.
        distance_factor=cell_mm / max(1e-9, float(model.sweep_speed_mm_s)),
        turn_factor=float(model.turn_time_s) / np.pi,
    )
    return (
        PointBasedInstance(graph, touring_costs, necessities),
        mandatory,
        (rows, cols),
    )


def _canonical_closed_cycle(
    centers: List[List[float]],
) -> List[List[float]]:
    """Pin the start vertex and direction of a closed tour polyline.

    The solver's cycle is unique; only its exported representation varies
    (upstream set iteration order). Rotating to the lexicographically
    smallest vertex and orienting towards the smaller neighbour makes the
    exported route deterministic without touching the solver.
    """

    cycle = [list(point) for point in centers]
    if cycle and cycle[0] == cycle[-1]:
        cycle = cycle[:-1]
    if len(cycle) < 2:
        return [list(point) for point in centers]
    start = min(range(len(cycle)), key=lambda i: (cycle[i][0], cycle[i][1]))
    rotated = cycle[start:] + cycle[:start]
    # Two traversal directions exist; pick the one whose first step goes
    # to the lexicographically smaller neighbour.
    forward_next = rotated[1]
    backward_next = rotated[-1]
    if (backward_next[0], backward_next[1]) < (forward_next[0], forward_next[1]):
        rotated = [rotated[0]] + list(reversed(rotated[1:]))
    closed = rotated + [list(rotated[0])]
    return closed


def plan_krupke(
    mask: np.ndarray,
    settings: ActionPointSettings,
    *,
    cc_opt_steps: int = 0,
    t_opt_steps: int = 0,
) -> List[Dict[str, object]]:
    """Plan X3 routes for one dirt mask with the authors' pipeline.

    Returns a single-route list in the planner's route-dict shape (the
    method produces one closed tour), or ``[]`` for an empty mask. The
    ``cc_opt_steps``/``t_opt_steps`` keyword arguments expose the LNS
    improvement layers for ablation; both default to 0 (disabled -- see
    the module docstring).
    """

    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError(f"mask must be a 2D array, got shape {array.shape}")
    binary = array > 0
    if not binary.any():
        return []

    _ensure_external_importable()
    from pcpptc.grid_solver.grid_solver import GridSolver

    radius_px = float(settings.effective_coverage_diameter_px) / 2.0
    cell_px = int(round(float(settings.effective_coverage_diameter_px)))

    instance, mandatory, (rows, cols) = _grid_instance_from_mask(
        binary, settings, cell_px
    )
    if not mandatory.any():
        return []

    solver = GridSolver(cc_opt_steps=int(cc_opt_steps), t_opt_steps=int(t_opt_steps))
    tour = solver(instance)

    # The closed cycle as one polyline through the visited cell centres,
    # in image coordinates. The solver's cycle is unique but its exported
    # representation (start vertex, traversal direction) follows Python
    # set-iteration order upstream, which is address-dependent; the
    # canonicalisation below pins both so repeated runs on the same mask
    # export byte-identical routes.
    centers: List[List[float]] = []
    for passage in tour.passages:
        vertex = passage.v
        centers.append(
            [
                (float(vertex.x) + 0.5) * float(cell_px),
                (float(vertex.y) + 0.5) * float(cell_px),
            ]
        )
    if len(centers) < 2:
        return []
    centers = _canonical_closed_cycle(centers)

    planned_sweep_segments = [{"action_points_xy": centers}]
    (
        sweep_length_px,
        transfer_length_px,
        turn_count,
        contact_switch_count,
    ) = path_motion_breakdown([centers], min_run_px=radius_px)
    return [
        {
            "planned_sweep_segments": planned_sweep_segments,
            "action_points_xy": [list(point) for point in centers],
            "planned_path_length_px": float(sweep_length_px + transfer_length_px),
            "trajectory_primitive_type": KRUPKE_PRIMITIVE,
            "trajectory_pattern": KRUPKE_PATTERN,
            "cleaning_primitive": {
                "primitive_type": KRUPKE_PRIMITIVE,
                "pattern": KRUPKE_PATTERN,
                "spacing_px": float(cell_px),
                "tool_radius_px": float(radius_px),
                "grid_cells_rows_cols": [int(rows), int(cols)],
                "mandatory_cells": int(mandatory.sum()),
                "cc_opt_steps": int(cc_opt_steps),
                "t_opt_steps": int(t_opt_steps),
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
