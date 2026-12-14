"""Parametric geometry generation: parameters -> MotionPlan, discretely.

Why this lives under ``cleaning.primitives`` rather than ``cleaning.decision``:
generating a sweep program is *representation* work. Paper one owns the
question "what geometries describe this dirt?", and paper two owns "which of
them to run, in what order". Putting the generators in the decision layer would
let the model's output vocabulary be defined by the consumer of that vocabulary,
and would make the representation reportable only through a deciding model.

The layer boundary is enforced by what this package imports: ``utils``
candidates and workspace helpers, ``cleaning.contracts``, and
``cleaning.primitives``. It imports nothing from ``cleaning.decision``.

The one property that must never regress: **the default parameter record
reproduces the frozen kernel's candidate**. ``default_area_parameters`` +
``instantiate_area_plan`` is ``utils.candidates.lawnmower_candidate``, point for
point; the same holds for contour and for the branch program's default
traversal. ``tests/decision/test_parametric_geometry.py`` asserts it against the
real kernel, so a change to either path that silently changes geometry fails
there.
"""

from __future__ import annotations

from .area import (
    AXIS_KEYS,
    AxisCandidate,
    default_area_parameters,
    discrete_axis_candidates,
    instantiate_area_plan as instantiate_area_candidate,
    resolve_layout_for_region,
)
from .assembler import (
    GeometryOption,
    InstantiatedPlan,
    enumerate_area_options,
    enumerate_branch_options,
    enumerate_contour_options,
    enumerate_decomposition_options,
    enumerate_merge_options,
    instantiate_area_plan,
    instantiate_branch_plan,
    instantiate_contour_plan,
    instantiate_decomposed_plan,
    instantiate_merged_plan,
    rebuild_from_reference,
)
from .branch import (
    default_branch_parameters,
    branch_parameter_candidates,
    instantiate_branch_plan as instantiate_branch_candidate,
)
from .contour import (
    contour_loop_count,
    contour_parameter_candidates,
    default_contour_parameters,
    instantiate_contour_plan as instantiate_contour_candidate,
)
from .decomposition import (
    decompose_region,
    parts_cover_region,
    split_by_concavity,
    split_by_constriction,
)
from .merge import (
    MergeFeasibility,
    check_merge_feasibility,
    aligned_group_masks,
    combined_box,
    cross_target_adjacency,
    merged_region,
    target_gap_px,
)
from .task_set import (
    AREA,
    BRANCH,
    CONTOUR,
    DECOMPOSITION,
    MERGE,
    ParametricTaskSet,
    PlanRequest,
    build_parametric_task_set,
    geometry_fields_from_plans,
    instantiate_request,
    resolve_request,
)
from .parameters import (
    AREA_START_SIDES,
    AREA_STRIP_ORDERS,
    AREA_TRAVEL_DIRECTIONS,
    DECOMPOSITION_MODES,
    DEFAULT_AXIS_STEP_DEG,
    AreaGeometryParameters,
    BranchTraversalParameters,
    ContourGeometryParameters,
    DecompositionParameters,
    MergeParameters,
    ParametricGeometryError,
    PlanKey,
    ToolProfile,
    parameters_from_dict,
)

__all__ = [
    "AREA",
    "AREA_START_SIDES",
    "AREA_STRIP_ORDERS",
    "AREA_TRAVEL_DIRECTIONS",
    "AXIS_KEYS",
    "AreaGeometryParameters",
    "BRANCH",
    "AxisCandidate",
    "BranchTraversalParameters",
    "CONTOUR",
    "ContourGeometryParameters",
    "DECOMPOSITION",
    "DECOMPOSITION_MODES",
    "DEFAULT_AXIS_STEP_DEG",
    "DecompositionParameters",
    "GeometryOption",
    "InstantiatedPlan",
    "MergeFeasibility",
    "MERGE",
    "MergeParameters",
    "ParametricGeometryError",
    "ParametricTaskSet",
    "PlanRequest",
    "PlanKey",
    "ToolProfile",
    "branch_parameter_candidates",
    "build_parametric_task_set",
    "check_merge_feasibility",
    "contour_loop_count",
    "contour_parameter_candidates",
    "decompose_region",
    "default_area_parameters",
    "default_branch_parameters",
    "default_contour_parameters",
    "discrete_axis_candidates",
    "enumerate_area_options",
    "enumerate_branch_options",
    "enumerate_contour_options",
    "enumerate_decomposition_options",
    "enumerate_merge_options",
    "geometry_fields_from_plans",
    "instantiate_area_candidate",
    "instantiate_area_plan",
    "instantiate_branch_candidate",
    "instantiate_branch_plan",
    "instantiate_contour_candidate",
    "instantiate_contour_plan",
    "instantiate_decomposed_plan",
    "instantiate_merged_plan",
    "instantiate_request",
    "aligned_group_masks",
    "combined_box",
    "cross_target_adjacency",
    "merged_region",
    "parameters_from_dict",
    "parts_cover_region",
    "rebuild_from_reference",
    "resolve_layout_for_region",
    "resolve_request",
    "split_by_concavity",
    "split_by_constriction",
    "target_gap_px",
]
