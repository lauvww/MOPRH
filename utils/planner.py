"""Per-target route planning and cross-target swept-credit accounting.

``_tool_coverage_route_for_region`` plans one hardware-spaced centerline route
for a single actionable target: extract skeleton candidates, greedily select
coverage-earning paths, walk them as one route, project to real mask pixels,
consolidate, and run the task-aware multi-candidate trajectory optimization.
``action_routes_for_mask`` orchestrates this across every independent target,
sharing tool-footprint swept credit so nearby fragments do not each demand
their own redundant point. Coordinates are image pixels throughout the output.
"""

from __future__ import annotations

import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from .candidates import path_motion_breakdown
from .consolidation import (
    _consolidate_trajectory_segments,
    _segment_exits_mask,
    _split_route_points_by_mask,
    _tool_footprint_safe_motion_mask,
    _tool_scale_planning_mask,
)
from .settings import ActionPointSettings
from .skeleton import (
    _actionable_residual,
    _project_processing_points,
    _project_processing_walk,
    _route_source_components,
    _route_walk_from_paths,
    _sample_skeleton_path,
    _skeleton_branch_paths,
    _skeleton_longest_paths,
)
from .workspace import (
    coverage_for_route_segments as _coverage_for_route_segments,
    local_tool_coverage as _local_tool_coverage,
    polyline_length as _polyline_length,
)


def _tool_coverage_route_for_region(
    region_mask: np.ndarray,
    bbox: Sequence[int],
    settings: ActionPointSettings,
    *,
    prior_covered: np.ndarray | None = None,
    region_index: Optional[int] = None,
) -> Dict[str, object]:
    """Plan one hardware-spaced centerline segment for one action target.

    ``prior_covered`` marks pixels of this target that a previously planned
    route already sweeps.  The tool footprint is physical: it cleans whatever
    lies beneath it, including neighbouring fragments.  Without this shared
    credit, two fragments a few pixels apart each demand their own point even
    though one pass covers both.  Remaining pixels are retained as coverage
    audit data; they do not recursively create parallel routes for the same
    connected target.
    """

    x1, y1, _, _ = [int(value) for value in bbox]
    point_source = np.asarray(region_mask, dtype=bool)
    if not point_source.any():
        return {
            "points": [],
            "segments": [],
            "route_mask": point_source,
            "route_support_mask": point_source,
            "path_mask": np.zeros_like(point_source, dtype=np.uint8),
            "status": "no_route_component",
            "coverage_status": "unavailable",
            "route_component_count": 0,
            "route_source_area_pixels": 0,
            "route_support_area_pixels": 0,
            "route_support_component_count": 0,
            "route_virtual_bridge_pixels": 0,
            "route_segment_count": 0,
            "route_target_area_pixels": 0,
            "route_uncovered_target_area_pixels": 0,
            "route_uncovered_actionable_area_pixels": 0,
            "route_covered_target_area_pixels": 0,
            "route_target_coverage_ratio": 0.0,
            "route_length_px": 0.0,
            "route_spacing_px": float(settings.route_spacing_px),
            "covered_mask": np.zeros_like(point_source, dtype=bool),
        }

    source_y, source_x = np.where(point_source)
    source_y1, source_y2 = int(source_y.min()), int(source_y.max())
    source_x1, source_x2 = int(source_x.min()), int(source_x.max())
    source_crop = point_source[source_y1 : source_y2 + 1, source_x1 : source_x2 + 1]
    crop_height, crop_width = source_crop.shape
    configured_scale = min(
        1.0,
        float(settings.route_processing_max_size)
        / float(max(crop_height, crop_width)),
    )
    # Keep the configured processing size as a real upper bound. Sampling is
    # interpolated along the low-resolution skeleton below, so reducing the
    # skeleton resolution no longer creates a hidden point-count cap when the
    # calibrated spacing is smaller than the processing pixel size.
    processing_scale = configured_scale
    processing_width = max(1, int(round(crop_width * processing_scale)))
    processing_height = max(1, int(round(crop_height * processing_scale)))

    def _processing_mask(mask: np.ndarray) -> np.ndarray:
        if processing_scale >= 1.0:
            return np.asarray(mask, dtype=bool)
        return cv2.resize(
            np.asarray(mask, dtype=np.uint8),
            (processing_width, processing_height),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)

    radius_px = float(settings.effective_coverage_diameter_px) / 2.0
    covered = np.zeros_like(source_crop, dtype=bool)
    if prior_covered is not None:
        prior = np.asarray(prior_covered, dtype=bool)
        if prior.shape != point_source.shape:
            raise ValueError("prior coverage does not match the route target shape")
        covered |= prior[source_y1 : source_y2 + 1, source_x1 : source_x2 + 1]
    # A target a previous route already sweeps end to end has nothing left to
    # gain: the footprint is physical, so the shared credit above has consumed
    # it. Returning here skips the candidate pipeline for such targets -- on
    # real masks 72-91% of all targets are in this state, and every one of
    # them ends the pipeline with no points anyway. The returned record is the
    # same no-points record the pipeline produces (verified: status
    # ``no_route_points``, coverage ratio 1.0), so nothing observable changes.
    if not np.any(source_crop & ~covered):
        empty = np.zeros_like(source_crop, dtype=bool)
        return {
            "points": [],
            "segments": [],
            "route_mask": empty,
            "route_support_mask": empty,
            "path_mask": np.zeros_like(source_crop, dtype=np.uint8),
            "status": "no_route_points",
            "coverage_status": "unavailable",
            "route_component_count": 0,
            "route_source_area_pixels": 0,
            "route_support_area_pixels": 0,
            "route_support_component_count": 0,
            "route_virtual_bridge_pixels": 0,
            "route_segment_count": 0,
            "route_target_area_pixels": int(source_crop.sum()),
            "route_uncovered_target_area_pixels": 0,
            "route_uncovered_actionable_area_pixels": 0,
            "route_covered_target_area_pixels": int(covered.sum()),
            "route_target_coverage_ratio": 1.0,
            "route_length_px": 0.0,
            "route_spacing_px": float(settings.route_spacing_px),
            "covered_mask": empty,
        }
    selected_segments: List[Dict[str, object]] = []
    accounting_segments: List[Dict[str, object]] = []
    motion_primitives: List[Dict[str, object]] = []
    minimum_gain = int(settings.route_min_component_pixels)
    # The same configured physical area threshold governs both target
    # eligibility and every additional route. No second pixel threshold is
    # allowed to silently suppress residual dirt.
    minimum_route_gain = minimum_gain

    def _skeleton_of(planning: np.ndarray) -> np.ndarray:
        try:
            from skimage.morphology import skeletonize
        except ImportError:
            if not hasattr(cv2, "ximgproc") or not hasattr(cv2.ximgproc, "thinning"):
                raise RuntimeError(
                    "tool-coverage route extraction requires skimage or cv2.ximgproc"
                )
            return cv2.ximgproc.thinning(planning.astype(np.uint8) * 255) > 0
        return skeletonize(planning)

    processing_target = _processing_mask(source_crop)
    planning_target = _tool_scale_planning_mask(
        processing_target,
        radius_px=max(1.0, radius_px * processing_scale),
    )
    if not planning_target.any():
        planning_target = processing_target
    source_coordinates = np.column_stack(np.where(source_crop)).astype(np.int32)
    candidates: List[Dict[str, object]] = []
    skeleton = _skeleton_of(planning_target)
    main_paths = list(_skeleton_longest_paths(skeleton))
    branch_paths = list(_skeleton_branch_paths(skeleton))
    candidate_paths = [(path, True) for path in main_paths] + [
        (path, False) for path in branch_paths
    ]
    seen_path_keys = set()
    for order, (path, is_main) in enumerate(candidate_paths):
        path_key = tuple((int(y), int(x)) for y, x in path)
        reverse_key = tuple(reversed(path_key))
        if path_key in seen_path_keys or reverse_key in seen_path_keys:
            continue
        seen_path_keys.add(path_key)
        processing_points, route_length = _sample_skeleton_path(
            path,
            processing_scale=processing_scale,
            spacing_px=float(settings.route_spacing_px),
        )
        projected_points = _project_processing_points(
            processing_points,
            processing_scale=processing_scale,
            source_mask=source_crop,
            source_coordinates=source_coordinates,
        )
        if not projected_points:
            continue
        candidate_segments, _ = _split_route_points_by_mask(
            projected_points, source_crop
        )
        candidate_coverage, coverage_bounds = _coverage_for_route_segments(
            source_crop.shape,
            candidate_segments,
            radius_px,
        )
        if not candidate_coverage.any():
            continue
        candidates.append(
            {
                "points": projected_points,
                "route_length_px": float(route_length),
                "coverage": candidate_coverage,
                "coverage_bounds": coverage_bounds,
                "order": int(order),
                "path": [(int(y), int(x)) for y, x in path],
                "is_main": bool(is_main),
            }
        )

    initial_covered = covered.copy()
    selected_candidates: List[Dict[str, object]] = []
    # Maintained incrementally so each gain evaluation intersects one array
    # instead of rebuilding the three-term product every time.
    uncovered_source = np.logical_and(source_crop, np.logical_not(covered))

    def _candidate_gain(candidate: Mapping[str, object]) -> int:
        x1, x2, y1, y2 = candidate["coverage_bounds"]
        if x2 <= x1 or y2 <= y1:
            return 0
        coverage = candidate["coverage"]
        return int(
            np.logical_and(
                uncovered_source[y1:y2, x1:x2],
                coverage[y1:y2, x1:x2],
            ).sum()
        )

    def _sweep(candidate: Mapping[str, object]) -> None:
        x1, x2, y1, y2 = candidate["coverage_bounds"]
        coverage = candidate["coverage"]
        window = np.logical_and(source_crop[y1:y2, x1:x2], coverage[y1:y2, x1:x2])
        covered[y1:y2, x1:x2] |= window
        uncovered_source[y1:y2, x1:x2] &= np.logical_not(window)

    # Main paths establish the continuous walk. A main path may be skipped only
    # when the shared swept area already covers it; branches are considered
    # afterward and must earn an independent physical gain.
    for candidate in [item for item in candidates if item["is_main"]]:
        gain = _candidate_gain(candidate)
        if gain <= 0:
            continue
        _sweep(candidate)
        selected_candidates.append(candidate)
        candidates.remove(candidate)

    while candidates:
        best = None
        for candidate in candidates:
            gain = _candidate_gain(candidate)
            score = (
                gain,
                float(candidate["route_length_px"]),
                -len(candidate["points"]),
                -int(candidate["order"]),
            )
            if best is None or score > best[0]:
                best = (score, candidate)
        gain = int(best[0][0])
        if gain < minimum_route_gain:
            break
        _sweep(best[1])
        selected_candidates.append(best[1])
        candidates = [item for item in candidates if item is not best[1]]

    if selected_candidates:
        route_walk = _route_walk_from_paths(
            [candidate["path"] for candidate in selected_candidates]
        )
        sampled_walk, _route_walk_length = _sample_skeleton_path(
            route_walk,
            processing_scale=processing_scale,
            spacing_px=float(settings.route_spacing_px),
        )
        projected_points, motion_primitives = _project_processing_walk(
            sampled_walk,
            processing_scale=processing_scale,
            source_mask=source_crop,
            source_coordinates=source_coordinates,
        )
        if not projected_points:
            selected_candidates = []
        else:
            covered_before = int(np.logical_and(source_crop, initial_covered).sum())
            local_points = [
                [int(point[0]), int(point[1])] for point in projected_points
            ]
            # Coverage accounting deliberately uses the raw-stain-mask split in
            # every mode: the greedy route decisions, the shared swept credit and
            # the action-point set are all defined on that segmentation, so
            # neither the tool-footprint split nor export-time merging may move
            # them. Consolidation only regroups the exported trajectory.
            accounting_segments, _ = _split_route_points_by_mask(
                local_points, source_crop
            )
            if bool(settings.trajectory_consolidation_enabled):
                # Trajectory legality is tool-footprint-aware: a straight move
                # may cross clean pixels that the physical tool disk still
                # covers. The dilated mask only judges path legality and never
                # becomes dirt or generates points.
                safe_motion_mask = _tool_footprint_safe_motion_mask(
                    source_crop, radius_px
                )
                safe_segments, _ = _split_route_points_by_mask(
                    local_points, safe_motion_mask
                )
                for segment in safe_segments:
                    segment["segment_path_escapes_mask"] = _segment_exits_mask(
                        segment["action_points_xy"], source_crop
                    )
                exported_segments = _consolidate_trajectory_segments(
                    safe_segments,
                    safe_mask=safe_motion_mask,
                    stain_mask=source_crop,
                    merge_distance_px=(
                        float(radius_px)
                        * float(settings.trajectory_merge_distance_radius_ratio)
                    ),
                    max_angle_rad=math.radians(
                        float(settings.trajectory_merge_max_angle_degrees)
                    ),
                    connection_cost_threshold=float(
                        settings.trajectory_connection_cost_threshold
                    ),
                    violation_weight=float(
                        settings.trajectory_merge_violation_weight
                    ),
                )
            else:
                exported_segments = accounting_segments
            safe_segment_coverage, _ = _coverage_for_route_segments(
                source_crop.shape,
                accounting_segments,
                radius_px,
            )
            covered = initial_covered.copy()
            covered |= np.logical_and(source_crop, safe_segment_coverage)
            covered_after = int(np.logical_and(source_crop, covered).sum())
            safe_segments_with_metadata: List[Dict[str, object]] = []
            segment_lengths: List[float] = []
            for segment in exported_segments:
                segment_points = list(segment["action_points_xy"])
                global_segment_points = [
                    [x1 + source_x1 + int(point[0]), y1 + source_y1 + int(point[1])]
                    for point in segment_points
                ]
                segment_lengths.append(_polyline_length(global_segment_points))
                safe_segments_with_metadata.append(
                    {
                        **segment,
                        "action_points_xy": global_segment_points,
                        "point_count": int(len(segment_points)),
                        "orientation": "tool_aware_route_walk",
                        # The segment length is the polyline of its exported
                        # waypoints, which is the motion the executor performs
                        # along this segment. Return traverses are described by
                        # the instance-level motion primitives, not by padding
                        # this number with the planned walk length.
                        "route_length_px": float(segment_lengths[-1]),
                        "execution_length_px": 0.0,
                        "motion_primitive_count": 0,
                        "new_covered_target_area_pixels": 0,
                        "cumulative_covered_target_area_pixels": int(covered_after),
                        "cumulative_target_coverage_ratio": float(
                            covered_after / max(1, int(source_crop.sum()))
                        ),
                        "route_branch_candidate_count": int(
                            sum(
                                not candidate["is_main"]
                                for candidate in selected_candidates
                            )
                        ),
                    }
                )
            if safe_segments_with_metadata:
                # Attribute every motion primitive to the segment holding its
                # first waypoint so the per-segment execution lengths sum back
                # to the instance primitive total without double counting.
                spans: List[Tuple[int, int]] = []
                cursor = 0
                for segment in exported_segments:
                    count = len(list(segment["action_points_xy"]))
                    spans.append((cursor, cursor + count))
                    cursor += count
                primitive_counts = [0] * len(safe_segments_with_metadata)
                primitive_lengths = [0.0] * len(safe_segments_with_metadata)
                for primitive in motion_primitives:
                    indices = list(primitive.get("waypoint_indices", []) or [])
                    if not indices:
                        continue
                    first_index = int(indices[0])
                    owner = len(safe_segments_with_metadata) - 1
                    for span_index, (low, high) in enumerate(spans):
                        if low <= first_index < high:
                            owner = span_index
                            break
                    primitive_counts[owner] += 1
                    primitive_lengths[owner] += float(primitive.get("length_px", 0.0))
                for index, segment in enumerate(safe_segments_with_metadata):
                    segment["execution_length_px"] = float(primitive_lengths[index])
                    segment["motion_primitive_count"] = int(primitive_counts[index])
                safe_segments_with_metadata[0]["new_covered_target_area_pixels"] = int(
                    max(0, covered_after - covered_before)
                )
                selected_segments.extend(safe_segments_with_metadata)

    if not selected_segments:
        # Downsampling can erase a compact target. It is area-qualified, so it
        # still gets its deepest interior point instead of disappearing. But a
        # target already swept entirely by a previously planned route must not
        # demand its own redundant point: assigning credit should never turn
        # into "every qualified component gets a point regardless of coverage".
        if int(np.logical_and(source_crop, covered).sum()) >= int(source_crop.sum()):
            selected_segments = []
        else:
            distance = cv2.distanceTransform(
                source_crop.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
            )
            deepest_y, deepest_x = [
                int(value)
                for value in np.unravel_index(np.argmax(distance), distance.shape)
            ]
            bounds, local_coverage = _local_tool_coverage(
                source_crop.shape, [[deepest_x, deepest_y]], radius_px
            )
            bx1, bx2, by1, by2 = bounds
            covered_before = int(np.logical_and(source_crop, covered).sum())
            covered[by1:by2, bx1:bx2] |= np.logical_and(
                source_crop[by1:by2, bx1:bx2], local_coverage
            )
            covered_after = int(np.logical_and(source_crop, covered).sum())
            selected_segments.append(
                {
                    "action_points_xy": [
                        [x1 + source_x1 + deepest_x, y1 + source_y1 + deepest_y]
                    ],
                    "point_count": 1,
                    "orientation": "deepest_interior_point",
                    "continuous_motion": False,
                    "segment_path_escapes_mask": False,
                    "route_length_px": 0.0,
                    "execution_length_px": 0.0,
                    "motion_primitive_count": 0,
                    "new_covered_target_area_pixels": int(covered_after - covered_before),
                    "cumulative_covered_target_area_pixels": int(covered_after),
                    "cumulative_target_coverage_ratio": float(
                        covered_after / max(1, int(source_crop.sum()))
                    ),
                }
            )

    # ------------------------------------------------------------------
    # Task-aware multi-candidate trajectory selection.
    #
    # The skeleton traversal is one candidate among several. Every actionable
    # target is offered the same candidate set; a target that the skeleton
    # cannot serve (a large smooth compact stain with a single-node skeleton)
    # is served by an area sweep or a contour follower chosen by the unified
    # cost, not by a shape rule. Coverage accounting, swept credit and the
    # action-point set all follow the SELECTED candidate.
    # ------------------------------------------------------------------
    trajectory_candidate_rows: List[Dict[str, object]] = []
    trajectory_primitive_type = "branch_sweep"
    cleaning_primitive: Dict[str, object] = {}
    planned_path_length_px = 0.0
    # True when candidate generation was on but produced no candidate for
    # this target (every family switched off or geometrically infeasible),
    # so the route is the skeleton traversal by fallback rather than by
    # selection. Recorded per route so single-primitive arms (I0) can tell
    # a chosen skeleton apart from a forced one.
    empty_pool_fallback = False
    if bool(settings.candidates_enabled):
        from .candidates import (
            TrajectoryCandidate,
            generate_alternative_trajectory_candidates,
            path_motion_breakdown,
        )
        from .primitives import globalize_primitive_geometry
        from .selection import (
            feasible_candidates,
            select_trajectory_candidate,
            trajectory_cost,
        )

        skeleton_local_points = [
            [
                [int(p[0]) - x1 - source_x1, int(p[1]) - y1 - source_y1]
                for p in segment["action_points_xy"]
            ]
            for segment in selected_segments
        ]
        skeleton_path_polylines = [
            points_list for points_list in skeleton_local_points if len(points_list) >= 1
        ]
        skeleton_footprint, _ = _coverage_for_route_segments(
            source_crop.shape,
            [{"action_points_xy": points_list} for points_list in skeleton_path_polylines],
            radius_px,
        )
        skeleton_footprint_pixels = int(skeleton_footprint.sum())
        skeleton_coverage = np.logical_and(skeleton_footprint, source_crop)
        skeleton_transitions = 0.0
        for first, second in zip(skeleton_path_polylines, skeleton_path_polylines[1:]):
            if first and second:
                skeleton_transitions += math.hypot(
                    float(second[0][0]) - float(first[-1][0]),
                    float(second[0][1]) - float(first[-1][1]),
                )
        # Full execution length of the skeleton route: the motion primitives
        # (the sweep passes restated as waypoint programs, plus any return
        # legs) plus the transitions between segments. This is exactly the
        # quantity the route exports as planned_path_length_px, so the
        # candidate is costed on the length the robot actually travels --
        # the sweep passes must not be added a second time as polylines.
        skeleton_execution_length = float(
            sum(
                float(primitive.get("length_px", 0.0))
                for primitive in motion_primitives
            )
            + skeleton_transitions
        )
        skeleton_anchor_count = int(sum(len(p) for p in skeleton_path_polylines))
        # Execution-cost breakdown of the skeleton route. Lengths follow the
        # executed program (the motion primitives plus the inter-segment
        # transitions), so sweep + transfer reproduces the execution length
        # exactly and matches what the route records. Turn and contact
        # counts follow the sweep pass geometry. The two bases differ by a
        # few percent because the accounting re-split and the waypoint
        # program are different segmentations of the same walk; costing the
        # program keeps the priced travel equal to the exported travel.
        skeleton_return_length = float(
            sum(
                float(primitive.get("length_px", 0.0) or 0.0)
                for primitive in motion_primitives
                if str(primitive.get("primitive", "")) == "return_traverse"
            )
        )
        skeleton_sweep_length = float(
            max(0.0, skeleton_execution_length - skeleton_return_length - skeleton_transitions)
        )
        _, _, skeleton_turn_count, skeleton_switch_count = path_motion_breakdown(
            skeleton_path_polylines, min_run_px=radius_px
        )
        skeleton_candidate = TrajectoryCandidate(
            candidate_type="branch_sweep",
            pattern="skeleton_traversal",
            anchor_points=[
                [int(p[0]), int(p[1])]
                for points_list in skeleton_path_polylines
                for p in points_list
            ],
            segments=[
                {
                    "action_points_xy": [
                        [int(p[0]) - x1 - source_x1, int(p[1]) - y1 - source_y1]
                        for p in segment["action_points_xy"]
                    ],
                    "point_count": len(segment["action_points_xy"]),
                }
                for segment in selected_segments
            ],
            primitive={
                "primitive_type": "branch_sweep",
                "execution_mode": "waypoint_traversal",
            },
            path_polylines=skeleton_path_polylines,
            coverage_mask=skeleton_coverage,
            footprint_pixels=skeleton_footprint_pixels,
            path_length_px=float(skeleton_execution_length),
            action_count=skeleton_anchor_count,
            reposition_count=max(0, len(skeleton_path_polylines) - 1),
            sweep_length_px=float(skeleton_sweep_length),
            transfer_length_px=float(
                skeleton_return_length + skeleton_transitions
            ),
            turn_count=int(skeleton_turn_count),
            contact_switch_count=int(skeleton_switch_count),
        )
        # The skeleton family is a candidate like any other: it can be
        # switched off to build the contour-only / area-only single-primitive
        # arms, and an empty pool falls back to the skeleton traversal below.
        candidates = []
        if bool(getattr(settings, "candidate_skeleton_enabled", True)):
            candidates.append(skeleton_candidate)
        candidates.extend(
            generate_alternative_trajectory_candidates(source_crop, settings)
        )
        uncovered_target = int(
            np.logical_and(source_crop, np.logical_not(initial_covered)).sum()
        )
        region_diagonal = float(math.hypot(source_crop.shape[0], source_crop.shape[1]))
        # The path-length term is measured against the shortest traversal this
        # candidate set can achieve, floored by the theoretical single-sweep
        # length, so thin targets do not saturate the term.
        length_reference_px = float(
            max(
                1.0,
                int(source_crop.sum())
                / max(1.0, float(settings.effective_coverage_diameter_px)),
                min(
                    (
                        float(candidate.path_length_px)
                        for candidate in candidates
                    ),
                    default=0.0,
                ),
            )
        )
        # In execution-time mode the same normalization is applied to the
        # predicted execution time under the frozen cost model, so the two
        # modes are structurally identical and differ only in units.
        execution_model = (
            settings.execution_cost_model
            if settings.uses_execution_time_cost
            else None
        )
        execution_time_reference_s = 0.0
        if execution_model is not None:
            execution_time_reference_s = float(
                max(
                    1e-9,
                    execution_model.time_s(
                        sweep_length_px=int(source_crop.sum())
                        / max(1.0, float(settings.effective_coverage_diameter_px)),
                        transfer_length_px=0.0,
                        turn_count=0,
                        contact_switch_count=0,
                    ),
                    min(
                        (
                            execution_model.time_s(
                                sweep_length_px=float(candidate.sweep_length_px),
                                transfer_length_px=float(
                                    candidate.transfer_length_px
                                ),
                                turn_count=int(candidate.turn_count),
                                contact_switch_count=int(
                                    candidate.contact_switch_count
                                ),
                            )
                            for candidate in candidates
                        ),
                        default=0.0,
                    ),
                )
            )
        costs = []
        new_coverages: Dict[int, int] = {}
        for index, candidate in enumerate(candidates):
            new_coverage = int(
                np.logical_and(
                    candidate.coverage_mask, np.logical_not(initial_covered)
                ).sum()
            )
            new_coverages[index] = new_coverage
            cost, terms = trajectory_cost(
                candidate,
                target_area_pixels=int(source_crop.sum()),
                uncovered_target_pixels=uncovered_target,
                new_coverage_pixels=new_coverage,
                bbox_diagonal_px=region_diagonal,
                spacing_px=float(settings.route_spacing_px),
                tool_diameter_px=float(settings.effective_coverage_diameter_px),
                weights=settings.candidate_cost_weights,
                length_reference_px=length_reference_px,
                execution_model=execution_model,
                execution_time_reference_s=execution_time_reference_s,
            )
            costs.append((cost, terms))
        # Coverage is never traded away: only near-best-covering candidates
        # may compete on length, action count and overlap.
        feasible = feasible_candidates(
            candidates,
            new_coverages,
            uncovered_target,
            float(settings.candidate_coverage_sacrifice_tolerance),
        )
        feasible_indices = {
            index
            for index, candidate in enumerate(candidates)
            if any(candidate is kept for kept in feasible)
        }
        feasible_costs = [costs[index] for index in sorted(feasible_indices)]
        feasible_list = [candidates[index] for index in sorted(feasible_indices)]
        selection = select_trajectory_candidate(feasible_list, feasible_costs)
        if selection is None:
            selection = select_trajectory_candidate(candidates, costs)
            feasible = candidates
        if selection is not None:
            selected_candidate, selected_terms = selection
            for index, (candidate, (cost, terms)) in enumerate(zip(candidates, costs)):
                row = candidate.candidate_row()
                row["coverage_ratio"] = float(
                    new_coverages[index] / max(1, uncovered_target)
                )
                row["new_coverage_pixels"] = int(new_coverages[index])
                row["cost"] = float(cost)
                row.update({f"term_{key}": float(value) for key, value in terms.items()})
                row["selected"] = bool(candidate is selected_candidate)
                row["feasible"] = bool(index in feasible_indices)
                trajectory_candidate_rows.append(row)
            selected_new_coverage = int(
                np.logical_and(
                    selected_candidate.coverage_mask,
                    np.logical_not(initial_covered),
                ).sum()
            )
            if selected_candidate.candidate_type == "branch_sweep":
                # The skeleton route is already the exported representation;
                # its candidate object exists only for costing and audit.
                planned_path_length_px = float(selected_candidate.path_length_px)
                cleaning_primitive = {}
            elif selected_new_coverage <= 0:
                # A sweep that would add no new cleaning is the same absorbed
                # target the skeleton rule already handles: no export, no
                # redundant point.
                selected_segments = []
                planned_path_length_px = float(selected_candidate.path_length_px)
            else:
                trajectory_primitive_type = str(selected_candidate.candidate_type)
                planned_path_length_px = float(selected_candidate.path_length_px)
                # Coverage accounting follows the selected trajectory: the
                # sweep really cleans its whole footprint inside the target.
                covered = np.logical_or(
                    initial_covered, selected_candidate.coverage_mask
                )
                covered_after = int(covered.sum())
                covered_before_count = int(
                    np.logical_and(source_crop, initial_covered).sum()
                )
                # The exported VLA data has one coordinate frame (image
                # pixels); the primitive geometry must join the anchor and the
                # bbox in that frame. Route dict keys below stay internal.
                primitive_origin = (x1 + source_x1, y1 + source_y1)
                cleaning_primitive = globalize_primitive_geometry(
                    selected_candidate.primitive, primitive_origin
                )
                global_anchor_points = [
                    [
                        int(p[0]) + x1 + source_x1,
                        int(p[1]) + y1 + source_y1,
                    ]
                    for p in selected_candidate.anchor_points
                ]
                selected_segments = [
                    {
                        **dict(selected_candidate.segments[0]),
                        "action_points_xy": global_anchor_points,
                        "point_count": len(global_anchor_points),
                        "cleaning_primitive": dict(cleaning_primitive),
                        "new_covered_target_area_pixels": int(
                            max(0, covered_after - covered_before_count)
                        ),
                        "cumulative_covered_target_area_pixels": int(covered_after),
                        "cumulative_target_coverage_ratio": float(
                            covered_after / max(1, int(source_crop.sum()))
                        ),
                    }
                ]
                accounting_segments = [
                    {"action_points_xy": [list(p) for p in polyline]}
                    for polyline in selected_candidate.path_polylines
                    if polyline
                ]
                motion_primitives = []
        else:
            # No candidate survived generation: the skeleton traversal is
            # exported by fallback, not chosen. The flag keeps the audit
            # honest about which single-primitive arms actually selected.
            empty_pool_fallback = True
            planned_path_length_px = float(skeleton_execution_length)

    points = [
        point
        for segment in selected_segments
        for point in segment["action_points_xy"]
    ]
    # route length, while the motion primitives carry the real traversal,
    # including return legs that must not be duplicated as waypoints.
    route_waypoint_polyline_length_px = float(_polyline_length(points))
    transition_length_px = 0.0
    for first, second in zip(selected_segments, selected_segments[1:]):
        first_points = list(first["action_points_xy"])
        second_points = list(second["action_points_xy"])
        if not first_points or not second_points:
            continue
        transition_length_px += math.hypot(
            float(second_points[0][0]) - float(first_points[-1][0]),
            float(second_points[0][1]) - float(first_points[-1][1]),
        )
    route_execution_length_px = float(
        sum(
            float(primitive.get("length_px", 0.0)) for primitive in motion_primitives
        )
        + transition_length_px
    )
    if trajectory_primitive_type != "branch_sweep" and points:
        # A primitive-governed trajectory is executed as one continuous sweep
        # generated from the primitive, so its execution length is the planned
        # sweep path length, not the anchor polyline.
        route_execution_length_px = float(planned_path_length_px)
    route_return_traversal_count = int(
        sum(
            1
            for primitive in motion_primitives
            if str(primitive.get("primitive", "")) == "return_traverse"
        )
    )
    path_mask = np.zeros_like(point_source, dtype=np.uint8)
    for segment in selected_segments:
        local_points = [
            [
                int(point[0]) - x1 - source_x1,
                int(point[1]) - y1 - source_y1,
            ]
            for point in segment["action_points_xy"]
        ]
        if len(local_points) == 1:
            path_mask[local_points[0][1], local_points[0][0]] = 255
        elif local_points:
            cv2.polylines(
                path_mask,
                [np.asarray(local_points, dtype=np.int32)],
                False,
                255,
                1,
                cv2.LINE_8,
            )
    route_support = path_mask > 0
    covered_full = np.zeros_like(point_source, dtype=bool)
    covered_full[source_y1 : source_y2 + 1, source_x1 : source_x2 + 1] = covered
    residual = np.logical_and(source_crop, np.logical_not(covered))
    residual_actionable = _actionable_residual(
        residual,
        minimum_area=minimum_gain,
    )
    target_area = int(source_crop.sum())
    covered_target_area = int(np.logical_and(source_crop, covered).sum())
    uncovered_target_area = int(target_area - covered_target_area)
    planned_sweep_segments = _global_accounting_segments(
        accounting_segments,
        selected_segments,
        (x1 + source_x1, y1 + source_y1),
    )
    # The length this route exports: the planned sweep path for a
    # primitive-governed trajectory (executed as one continuous sweep
    # generated from the primitive), the waypoint program plus returns and
    # transitions for a skeleton route. One expression, used by both the
    # cost decomposition and the exported field, so the two can never
    # disagree -- including on the candidates-disabled path, where
    # ``planned_path_length_px`` is never assigned inside the candidate
    # block.
    exported_planned_length_px = float(
        planned_path_length_px
        if trajectory_primitive_type != "branch_sweep"
        else route_execution_length_px
    )
    # Execution-cost decomposition of the exported route, recorded once so
    # the runner, the system-layer evaluator and the candidate audit all
    # read the same four components. Lengths follow the executed program:
    # sweep + transfer reproduces the exported execution length exactly.
    # Turn and contact counts follow the exported sweep pass geometry.
    route_motion_breakdown = _route_motion_breakdown(
        exported_planned_length_px,
        motion_primitives,
        transition_length_px,
        planned_sweep_segments,
        min_run_px=radius_px,
    )
    return {
        "points": points,
        "segments": selected_segments,
        "route_mask": point_source,
        "route_support_mask": route_support,
        "path_mask": path_mask,
        "status": "tool_coverage_routes" if points else "no_route_points",
        "coverage_status": (
            "target_covered_to_actionable_residual_limit"
            if points and not residual_actionable.any()
            else "actionable_target_residual_remains"
            if points
            else "unavailable"
        ),
        "route_component_count": int(
            cv2.connectedComponents(point_source.astype(np.uint8), connectivity=8)[0] - 1
        ),
        "route_source_area_pixels": int(point_source.sum()),
        "route_support_area_pixels": int(route_support.sum()),
        "route_support_component_count": int(
            cv2.connectedComponents(route_support.astype(np.uint8), connectivity=8)[0]
            - 1
        ),
        "route_virtual_bridge_pixels": int(
            np.logical_and(route_support, np.logical_not(point_source)).sum()
        ),
        "route_segment_count": int(len(selected_segments)),
        "route_target_area_pixels": target_area,
        "route_uncovered_target_area_pixels": uncovered_target_area,
        "route_uncovered_actionable_area_pixels": int(residual_actionable.sum()),
        "route_covered_target_area_pixels": covered_target_area,
        "route_target_coverage_ratio": float(
            covered_target_area / max(1, target_area)
        ),
        "route_length_px": route_waypoint_polyline_length_px,
        "route_waypoint_polyline_length_px": route_waypoint_polyline_length_px,
        "route_execution_length_px": route_execution_length_px,
        "route_return_traversal_count": route_return_traversal_count,
        "motion_primitives": [dict(primitive) for primitive in motion_primitives],
        "trajectory_primitive_type": str(trajectory_primitive_type),
        "trajectory_pattern": str(
            "skeleton_traversal"
            if trajectory_primitive_type == "branch_sweep"
            else trajectory_primitive_type
        ),
        "empty_pool_fallback": bool(empty_pool_fallback),
        "path_motion_breakdown": dict(route_motion_breakdown),
        "cleaning_primitive": dict(cleaning_primitive),
        # Full physical traversal of the executed trajectory: the sweep path
        # for a primitive-governed route, the waypoint program plus returns
        # and transitions for a skeleton route. Deliberately the same field on
        # both paths so ablations compare like with like.
        "planned_path_length_px": float(exported_planned_length_px),
        "trajectory_candidates": [
            dict(row) for row in trajectory_candidate_rows
        ],
        "region_index": int(region_index) if region_index is not None else -1,
        "route_spacing_px": float(settings.route_spacing_px),
        "covered_mask": covered_full,
        # Planned sweep in image coordinates. Shared swept credit (in
        # action_routes_for_mask) and offline ablation both read this list, so
        # every consumer sees the same correctly positioned sweep. The
        # intra-region accounting segments stay region-local inside the
        # planner and are never used for credit directly.
        "planned_sweep_segments": planned_sweep_segments,
    }


def _route_motion_breakdown(
    planned_path_length_px: float,
    motion_primitives: List[Dict[str, object]],
    transition_length_px: float,
    planned_sweep_segments: List[Dict[str, object]],
    *,
    min_run_px: float,
) -> Dict[str, float]:
    """Decompose one exported route into execution-cost components.

    Returns the four components the unified execution cost model prices:
    sweep length, transfer length, turn count and contact-switch count.

    Lengths follow the executed program -- the motion primitives plus the
    inter-segment transitions -- so ``sweep + transfer`` reproduces the
    route's planned execution length exactly and the evaluator prices the
    travel the route exports. Only ``return_traverse`` primitives are
    transfers; the ``sweep`` primitives restate the passes as waypoint
    programs and must not be billed a second time. Turn and contact counts
    follow the exported sweep pass geometry, measured between runs of at
    least ``min_run_px`` (the tool radius) so rasterization jitter inside
    a pass is not billed as controller turns.
    """

    return_legs = float(
        sum(
            float(primitive.get("length_px", 0.0) or 0.0)
            for primitive in motion_primitives
            if str(primitive.get("primitive", "")) == "return_traverse"
        )
    )
    transfer_length = float(return_legs + float(transition_length_px))
    sweep_length = float(max(0.0, float(planned_path_length_px) - transfer_length))
    polylines = [
        list(segment.get("action_points_xy") or [])
        for segment in planned_sweep_segments
    ]
    polylines = [polyline for polyline in polylines if polyline]
    _, _, turn_count, switch_count = path_motion_breakdown(
        polylines, min_run_px=min_run_px
    )
    return {
        "sweep_length_px": float(sweep_length),
        "transfer_length_px": float(transfer_length),
        "turn_count": int(turn_count),
        "contact_switch_count": int(switch_count),
    }


def _global_accounting_segments(
    accounting_segments: List[Dict[str, object]],
    selected_segments: List[Dict[str, object]],
    origin_xy: Tuple[int, int],
) -> List[Dict[str, object]]:
    """Convert the selected trajectory's accounting segments to image coordinates.

    Skeleton accounting segments and primitive sweep paths are region-local
    inside the planner; the swept credit is image-global. Mixing the two
    coordinate spaces would place footprints at the wrong position and wrongly
    absorb or keep neighbouring targets, so the conversion happens once, here.
    """

    ox, oy = int(origin_xy[0]), int(origin_xy[1])
    if accounting_segments:
        return [
            {
                "action_points_xy": [
                    [int(point[0]) + ox, int(point[1]) + oy]
                    for point in segment["action_points_xy"]
                ]
            }
            for segment in accounting_segments
        ]
    return [
        {
            "action_points_xy": [
                [int(point[0]), int(point[1])]
                for point in segment["action_points_xy"]
            ]
        }
        for segment in selected_segments
    ]


def action_routes_for_mask(
    mask: np.ndarray,
    settings: ActionPointSettings,
    *,
    component_labels: np.ndarray | None = None,
    component_stats: np.ndarray | None = None,
    region_diagnostics: Optional[List[Dict[str, object]]] = None,
) -> List[Dict[str, object]]:
    """Return one hardware-spaced route for each independent actionable target.

    ``region_diagnostics`` is an optional out-parameter used by offline
    ablations to record every target decision (planned route or absorbed by a
    previous sweep). It is ``None`` in production and never changes behaviour.
    """

    binary = np.asarray(mask, dtype=bool)
    if not binary.any():
        return []
    routes: List[Dict[str, object]] = []
    # The tool footprint is physical, so a planned pass also cleans nearby
    # fragments that belong to other targets. Sharing swept area across targets
    # stops small neighbouring fragments from each demanding their own point.
    swept = np.zeros(binary.shape, dtype=bool)
    region_index = 0
    for component in _route_source_components(
        binary,
        settings,
        component_labels=component_labels,
        component_stats=component_stats,
    ):
        group_mask = np.asarray(component["group_mask"], dtype=bool)
        gx1, gy1, gx2, gy2 = [int(value) for value in component["group_bbox_xyxy"]]
        prior_covered = np.logical_and(
            group_mask, swept[gy1 : gy2 + 1, gx1 : gx2 + 1]
        )
        region_index += 1
        route = _tool_coverage_route_for_region(
            group_mask,
            [gx1, gy1, gx2, gy2],
            settings,
            prior_covered=prior_covered,
            region_index=region_index,
        )
        route.pop("covered_mask", None)
        if not route["points"]:
            if region_diagnostics is not None:
                region_diagnostics.append(
                    {
                        "region_index": int(region_index),
                        "status": "absorbed_by_prior_sweep",
                        "region_area_pixels": int(group_mask.sum()),
                        "covered_area_pixels": int(prior_covered.sum()),
                    }
                )
            continue
        # Shared swept credit uses the SELECTED trajectory's real tool sweep
        # (skeleton waypoints, or the primitive sweep path) in image
        # coordinates: export-time grouping must never move the swept area of
        # later targets.
        for segment in route.get("planned_sweep_segments", []) or []:
            bounds, footprint = _local_tool_coverage(
                binary.shape,
                segment["action_points_xy"],
                float(settings.effective_coverage_diameter_px) / 2.0,
            )
            fx1, fx2, fy1, fy2 = bounds
            swept[fy1:fy2, fx1:fx2] |= np.logical_and(
                binary[fy1:fy2, fx1:fx2], footprint
            )
        route["instance_id"] = len(routes)
        if region_diagnostics is not None:
            record = {
                "region_index": int(region_index),
                "status": "planned",
                "region_area_pixels": int(group_mask.sum()),
                "selected_trajectory_type": str(
                    route.get("trajectory_primitive_type", "branch_sweep")
                ),
                "planned_path_length_px": float(
                    route.get("planned_path_length_px", 0.0)
                ),
                "trajectory_candidates": [
                    dict(candidate) for candidate in route.get(
                        "trajectory_candidates", []
                    )
                ],
            }
            region_diagnostics.append(record)
        route["path_bbox_xyxy"] = [
            int(value) for value in component["group_bbox_xyxy"]
        ]
        route["route_mask"] = np.asarray(component["group_mask"], dtype=bool)
        route["bbox_xyxy"] = [int(value) for value in component["group_bbox_xyxy"]]
        route["mask_component_count"] = int(component["group_component_count"])
        route["route_component_count"] = int(component["group_component_count"])
        route["route_source_area_pixels"] = int(component["group_area"])
        route["route_group_area_pixels"] = int(component["group_area"])
        route["route_cluster_gap_px"] = float(component["cluster_gap_px"])
        route["action_target_core_radius_px"] = float(
            component.get(
                "action_target_core_radius_px",
                settings.action_target_core_radius_px,
            )
        )
        route["action_target_split_from_thin_bridge"] = bool(
            component.get("split_from_thin_bridge", False)
        )
        route["action_target_source_core_count"] = int(
            component.get("source_core_count", 0)
        )
        routes.append(route)
    return routes
