"""Coverage constraints: build, then judge, in one place.

Coverage is a hard constraint of the task, not a preference to trade against
time. A unit's declared footprint mask and its own crop origin are the only
inputs; the comparison happens in the requirement's frame so two different
crops are never compared by array index.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

import numpy as np

from ..contracts.geometry import coverage_mask, coverage_origin
from .candidate_evaluator import coverage_union, required_pixels


def build_coverage_constraints(task_set) -> List[dict]:
    """Map the contract's constraints into plain decision-layer records."""

    constraints = []
    for item in task_set.coverage_constraints:
        constraints.append(
            {
                "constraint_id": str(item.constraint_id),
                "target_id": str(item.target_id),
                "minimum_fraction": float(item.minimum_fraction),
                "description": str(item.description),
                "required_geometry": item.required_geometry,
            }
        )
    return constraints


def node_covers_target(node, target_id: str) -> bool:
    """Whether ``node``'s footprint contributes to ``target_id``'s requirement.

    A node records the original source targets it covers in
    ``coverage_target_ids`` (merged programs list all their source targets);
    a node without that field falls back to its single ``target_id``.
    """

    target = str(target_id)
    if str(getattr(node, "target_id", "")) == target:
        return True
    for item in getattr(node, "coverage_target_ids", ()) or ():
        if str(item) == target:
            return True
    return False


def evaluate_coverage(constraint: dict, nodes: Sequence) -> Dict[str, object]:
    """Judge one constraint against an already selected node set."""

    target_id = str(constraint.get("target_id", ""))
    minimum = float(constraint.get("minimum_fraction", 1.0))
    applicable = [node for node in nodes if node_covers_target(node, target_id)]
    geometry = constraint.get("required_geometry")
    status: Dict[str, object] = {
        "constraint_id": str(constraint.get("constraint_id", "coverage")),
        "target_id": target_id,
        "minimum_fraction": minimum,
        "selected_unit_ids": sorted(node.unit_id for node in applicable),
    }
    if not isinstance(geometry, dict) or "mask" not in geometry:
        return {
            **status,
            "satisfied": False,
            "reason": "coverage constraint carries no required geometry",
            "required_pixels": 0,
            "covered_pixels": 0,
            "coverage_fraction": 0.0,
            "missing_pixels": None,
        }
    total = required_pixels(geometry)
    union = coverage_union(applicable, geometry)
    covered = int(np.logical_and(union, coverage_mask(geometry)).sum())
    fraction = float(covered) / float(max(1, total))
    satisfied = fraction + 1e-12 >= minimum
    missing = np.logical_and(coverage_mask(geometry), np.logical_not(union))
    return {
        **status,
        "satisfied": bool(satisfied),
        "reason": "" if satisfied else (
            f"coverage {fraction:.6f} is below the required {minimum:.6f} "
            f"({covered}/{total} px covered, {int(missing.sum())} px short)"
        ),
        "required_pixels": int(total),
        "covered_pixels": int(covered),
        "coverage_fraction": float(fraction),
        "missing_pixels": int(missing.sum()),
        "missing_origin_xy": list(coverage_origin(geometry)),
    }


def coverage_failures(constraints: Iterable[dict], nodes: Sequence) -> tuple:
    """All coverage statuses plus the explicit reasons that are unmet."""

    statuses = {}
    failures = []
    for constraint in constraints:
        result = evaluate_coverage(constraint, nodes)
        statuses[str(result["constraint_id"])] = result
        if not result["satisfied"]:
            failures.append(
                f"coverage constraint {result['constraint_id']} unmet: {result['reason']}"
            )
    return statuses, failures
