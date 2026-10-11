"""2D decontamination model for the closed-loop experiments (plan 7.3).

Frozen per experiment and identical for every method: a tool pass cleans
dirt only inside the effective core of the tool footprint (a fraction of
the calibrated radius), so dirt routinely survives a pass -- the plan
requires exactly this ("允许工具经过后存在残留"). The rule is
primitive-agnostic: methods differ only in the paths they travel, never
in how contact cleans. Two frozen variants exist: the primary
binary-core model (one contact inside the core removes the dirt) and the
sensitivity variant used by 7.4 (each contact removes a fixed fraction of
the remaining dirt, so repeated passes decay geometrically).

The footprint geometry is not reimplemented here: contact uses
``PRISM.utils.workspace.local_tool_coverage`` -- the same geometry the
planner costs and the common evaluator measures -- with the effective
core radius substituted for the full tool radius.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np

from PRISM.utils.workspace import local_tool_coverage

# A pixel counts as dirty while any dirt remains (the primary binary model
# only ever produces exact zeros; the fractional sensitivity model decays
# geometrically and never reaches zero, which is the point of 7.4).
DIRTY_THRESHOLD = 0.0


@dataclass(frozen=True)
class DecontaminationModel:
    """Frozen cleaning rule shared by every method in one experiment."""

    core_fraction: float = 0.8
    removal_fraction: float = 1.0
    required_passes: int = 1

    def effective_radius_px(self, tool_radius_px: float) -> float:
        return float(tool_radius_px) * float(self.core_fraction)


PRIMARY_DECON_MODEL = DecontaminationModel()
SENSITIVITY_DECON_MODEL = DecontaminationModel(removal_fraction=0.75)


def route_pass_polylines(route: Dict[str, object]) -> List[List[Sequence[float]]]:
    """Sweep polylines of one route (transfers never touch the surface)."""

    segments = route.get("planned_sweep_segments") or []
    polylines: List[List[Sequence[float]]] = []
    for segment in segments:
        points = segment.get("action_points_xy") or []
        if points:
            polylines.append(list(points))
    return polylines


def dirty_pixels(dirt_amount: np.ndarray) -> np.ndarray:
    return dirt_amount > DIRTY_THRESHOLD


def execute_route(
    route: Dict[str, object],
    dirt_amount: np.ndarray,
    contact_count: np.ndarray,
    model: DecontaminationModel,
    tool_radius_px: float,
) -> Dict[str, float]:
    """Apply one route's tool passes to the dirt state, in place.

    ``dirt_amount`` is a float array (1.0 = fully dirty) and
    ``contact_count`` accumulates core contacts per pixel; both are mutated.
    Returns the route's contact statistics in pixel-equivalents: how much
    dirt the tool actually reached and how much it removed.
    """

    radius = model.effective_radius_px(tool_radius_px)
    contacted_total = 0.0
    cleaned_total = 0.0
    for points in route_pass_polylines(route):
        bounds, footprint = local_tool_coverage(
            dirt_amount.shape, points, radius
        )
        x1, x2, y1, y2 = bounds
        if x2 <= x1 or y2 <= y1 or not footprint.any():
            continue
        dirt_crop = dirt_amount[y1:y2, x1:x2]
        count_crop = contact_count[y1:y2, x1:x2]
        contacted = np.logical_and(footprint, dirt_crop > DIRTY_THRESHOLD)
        if not contacted.any():
            continue
        count_crop[contacted] += 1
        matured = np.logical_and(
            contacted, count_crop >= int(model.required_passes)
        )
        if matured.any():
            removed = dirt_crop[matured] * float(model.removal_fraction)
            dirt_crop[matured] -= removed
            cleaned_total += float(removed.sum())
        contacted_total += float(contacted.sum())
    return {
        "contacted_px": float(contacted_total),
        "cleaned_px": float(cleaned_total),
    }
