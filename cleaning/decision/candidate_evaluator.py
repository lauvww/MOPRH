"""Read-only evaluation of candidate nodes.

Everything here comes from the declarations the representation already made:
the node's ``raw_descriptors`` and its ``coverage_geometry``. Nothing is
re-rasterized and nothing is written back into the geometry, so the decision
layer can never disagree with the representation about what a unit cleans.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from ..contracts.geometry import coverage_mask, coverage_origin
from .contracts.decision_problem import DecisionNode


def _place(union: np.ndarray, reference_shape, reference_origin, mask, origin) -> None:
    """OR one crop's mask into a reference-frame union array."""

    dx = int(origin[0]) - int(reference_origin[0])
    dy = int(origin[1]) - int(reference_origin[1])
    y1, y2 = max(0, dy), min(reference_shape[0], dy + mask.shape[0])
    x1, x2 = max(0, dx), min(reference_shape[1], dx + mask.shape[1])
    if y2 <= y1 or x2 <= x1:
        return
    union[y1:y2, x1:x2] |= mask[y1 - dy : y1 - dy + (y2 - y1), x1 - dx : x1 - dx + (x2 - x1)]


def coverage_union(nodes: Sequence[DecisionNode], required_geometry) -> np.ndarray:
    """Union of the selected nodes' footprints in the requirement's own frame."""

    reference = coverage_mask(required_geometry)
    reference_origin = coverage_origin(required_geometry)
    union = np.zeros(reference.shape, dtype=bool)
    for node in nodes:
        try:
            mask = coverage_mask(node.coverage_geometry)
        except ValueError:
            continue
        _place(union, reference.shape, reference_origin, mask, coverage_origin(node.coverage_geometry))
    return union


def covered_pixels(nodes: Sequence[DecisionNode], required_geometry) -> int:
    """Pixels of the requirement mask that the selected nodes actually touch."""

    reference = coverage_mask(required_geometry)
    union = coverage_union(nodes, required_geometry)
    return int(np.logical_and(union, reference).sum())


def required_pixels(required_geometry) -> int:
    return int(coverage_mask(required_geometry).sum())


def coverage_ratio(nodes: Sequence[DecisionNode], required_geometry) -> float:
    total = required_pixels(required_geometry)
    if total <= 0:
        return 0.0
    return float(covered_pixels(nodes, required_geometry)) / float(total)


def nodes_by_id(problem) -> Dict[str, DecisionNode]:
    return {node.unit_id: node for node in problem.nodes}


def nodes_of_plan(problem, plan_id: str) -> List[DecisionNode]:
    return [node for node in problem.nodes if node.plan_id == plan_id]
