"""Parametric skeleton-traversal geometry: which branch, which order, which end.

The skeleton walk itself belongs to the frozen kernel. Re-deriving it here would
be a second geometry implementation of the same fact, which the single-source
rule forbids, so this module consumes the kernel's own branch programs
(``fallback_path_polylines``) and parameterises the *plan* built on top of them:

* ``start_branch_index`` -- which branch is executed first,
* ``order_direction`` -- whether the remaining branches follow in declared order
  or in reverse order,
* ``start_end`` -- whether each branch is entered from its head or its tail.

Every parameter changes the polylines (point order, entry pose, the straight
transfer between branches), and none of them changes the covered pixel set: the
footprint is a function of the point set. Accounting again goes through
``_candidate_from_path``.

The default record is the kernel's traversal: branches in declared order, each
entered at its head, no rotation.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from utils.candidates import TrajectoryCandidate, _candidate_from_path

from .parameters import (
    BranchTraversalParameters,
    ParametricGeometryError,
    ToolProfile,
)

BRANCH_SWEEP = "branch_sweep"
SKELETON_TRAVERSAL = "skeleton_traversal"


def _clean(paths: Sequence[Sequence[Sequence[int]]]) -> List[List[List[int]]]:
    return [
        [[int(point[0]), int(point[1])] for point in path]
        for path in paths
        if len(path) >= 1
    ]


def _program_signature(ordered: Sequence[Sequence[Sequence[int]]]) -> tuple:
    return tuple(
        (
            int(path[0][0]),
            int(path[0][1]),
            int(path[-1][0]),
            int(path[-1][1]),
            len(path),
        )
        for path in ordered
        if path
    )


def instantiate_branch_plan(
    region_mask: np.ndarray,
    params: BranchTraversalParameters,
    tool_profile: ToolProfile,
    *,
    branch_paths: Sequence[Sequence[Sequence[int]]],
) -> TrajectoryCandidate:
    """One skeleton-traversal candidate for one declared parameter record.

    ``branch_paths`` are the kernel's own branch programs in declared order.
    They are a required argument rather than something re-derived here: the
    kernel owns skeleton extraction, and a second derivation would let the two
    disagree about which walk the plan is.
    """

    region = np.asarray(region_mask, dtype=bool)
    if not region.any():
        raise ParametricGeometryError("skeleton traversal needs a non-empty region mask")
    paths = _clean(branch_paths)
    if not paths:
        raise ParametricGeometryError(
            "the kernel declared no skeleton branch program; there is nothing to traverse"
        )
    ordered = list(paths)
    start = int(params.start_branch_index) % len(ordered)
    if start:
        ordered = ordered[start:] + ordered[:start]
    if params.order_direction == "reverse":
        ordered = list(reversed(ordered))
    if params.start_end == "tail":
        ordered = [list(reversed(path)) for path in ordered]
    if not ordered:
        raise ParametricGeometryError("the branch program came out empty")
    # The kernel may emit a single interior point as a degenerate branch program
    # (a compact target whose skeleton has no edge).  That is real executable
    # geometry; keep it as a single point pass (no direction variant is invented
    # for it).  A zero-point path is refused.
    ordered = [path for path in ordered if path]
    if not ordered:
        raise ParametricGeometryError("the branch program came out empty")

    primitive = {
        "primitive_type": BRANCH_SWEEP,
        "pattern": SKELETON_TRAVERSAL,
        "execution_mode": "waypoint_traversal",
        "tool_radius": float(tool_profile.radius_px),
        "branch_count": len(ordered),
    }
    candidate = _candidate_from_path(
        region,
        candidate_type=BRANCH_SWEEP,
        pattern=SKELETON_TRAVERSAL,
        anchor_points=[ordered[0][0]],
        path_polylines=ordered,
        primitive=primitive,
        radius_px=float(tool_profile.radius_px),
        spacing_px=float(tool_profile.spacing_px),
    )
    if candidate is None:
        raise ParametricGeometryError(
            "the branch program produced no coverage; refusing to emit an empty plan"
        )
    return candidate


def default_branch_parameters() -> BranchTraversalParameters:
    """The kernel's member of the family, named explicitly."""

    return BranchTraversalParameters(
        start_branch_index=0, order_direction="forward", start_end="head"
    )


def branch_parameter_candidates(
    branch_paths: Sequence[Sequence[Sequence[int]]],
) -> List[BranchTraversalParameters]:
    """The discrete traversal choices this region's branch program supports.

    A record is kept only when it produces a program not already produced by an
    earlier record: a single branch has no ``order_direction`` choice (reversal
    is the direction variant action, not a parameter), and a one-point branch
    has no ``start_end`` choice.
    """

    paths = _clean(branch_paths)
    count = len(paths)
    if not count:
        return []
    options: List[BranchTraversalParameters] = []
    seen = set()
    for index in range(count):
        for direction in ("forward", "reverse"):
            for end in ("head", "tail"):
                params = BranchTraversalParameters(
                    start_branch_index=index,
                    order_direction=direction,
                    start_end=end,
                )
                ordered = list(paths)
                start = int(params.start_branch_index) % len(ordered)
                if start:
                    ordered = ordered[start:] + ordered[:start]
                if params.order_direction == "reverse":
                    ordered = list(reversed(ordered))
                if params.start_end == "tail":
                    ordered = [list(reversed(path)) for path in ordered]
                signature = _program_signature(ordered)
                if signature in seen:
                    continue
                seen.add(signature)
                options.append(params)
    return options


def branch_parameter_records(
    branch_paths: Sequence[Sequence[Sequence[int]]],
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Feasible branch records plus the explicit refusal when none exist."""

    options = branch_parameter_candidates(branch_paths)
    if not options:
        return [], [
            {
                "family": "branch",
                "parameters": default_branch_parameters().as_dict(),
                "reason": "the kernel declared no skeleton branch program",
            }
        ]
    return [params.as_dict() for params in options], []
