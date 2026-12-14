"""Per-target candidate pool: mask -> targets -> candidate geometry.

``candidate_pools_for_mask`` is the only public entry point. It splits the
mask into actionable targets and returns, per target, the full candidate pool
(skeleton traversal, contour follow, area sweeps) with its coverage mask and
motion decomposition. Nothing is ranked, costed, selected or ordered here:
that is the decision layer's work, and it consumes these objects.

Every target is planned on its own geometry. Cross-target swept credit would
be a sequencing decision, so it deliberately does not exist here. Coordinates
are image pixels.
"""

from __future__ import annotations

import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from .consolidation import (
    _consolidate_trajectory_segments,
    _segment_exits_mask,
    _split_route_points_by_mask,
    _tool_footprint_safe_motion_mask,
    _tool_scale_planning_mask,
)
from .settings import ActionPointSettings
from .skeleton import (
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
    region_index: Optional[int] = None,
) -> Dict[str, object]:
    """Plan one hardware-spaced centerline route for one action target.

    The target is planned on its own geometry only. Cross-target swept credit
    ("a previous route already cleaned part of this target") is a sequencing
    decision and deliberately does not exist here: whether one target's sweep
    absorbs a neighbour depends on execution order, so it belongs to the
    decision layer, not to representation. Each target therefore yields its
    full candidate pool, unconditionally.

    The returned route stops at the true representation boundary: candidate
    geometry only, with no carrier chosen and no final route assembled.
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

    # Main paths establish the continuous walk. A main path is skipped only
    # when an earlier path in THIS target already covers it; branches are
    # considered afterward and must earn an independent physical gain.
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
            # every mode: the greedy walk inside this target and the
            # action-point set are both defined on that segmentation, so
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
        # still gets its deepest interior point instead of disappearing. The
        # skeleton walk above may already have swept the whole target; in that
        # case a point would be redundant, so nothing is emitted.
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
    # Candidate pool construction. The candidate set is the deliverable: every
    # actionable target gets the same pool and nothing is ranked here. No cost
    # function, coverage gate or tie-break lives in this module; those are the
    # decision layer's vocabulary.
    # ------------------------------------------------------------------
    trajectory_candidate_rows: List[Dict[str, object]] = []
    if bool(settings.candidates_enabled):
        from .candidates import (
            TrajectoryCandidate,
            generate_alternative_trajectory_candidates,
            path_motion_breakdown,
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
        # The candidate pool is the deliverable. Every candidate is recorded
        # with the geometry a decision layer needs to score it (footprint,
        # coverage, shape-free motion decomposition); nothing is ranked here.
        uncovered_target = int(
            np.logical_and(source_crop, np.logical_not(initial_covered)).sum()
        )
        for candidate in candidates:
            new_coverage = int(
                np.logical_and(
                    candidate.coverage_mask, np.logical_not(initial_covered)
                ).sum()
            )
            row = candidate.candidate_row()
            row["coverage_ratio"] = float(
                new_coverage / max(1, uncovered_target)
            )
            row["new_coverage_pixels"] = int(new_coverage)
            # Cost terms are NOT computed here: they are the decision layer's
            # vocabulary, and a default cost kept in this kernel would make
            # the declaration look like a decision.
            trajectory_candidate_rows.append(row)
        candidate_objects = list(candidates)
    else:
        candidate_objects = []
    # The candidate pool is the only product. ``fallback_path_polylines``
    # carries the skeleton walk for the degenerate case where no candidate
    # object could be built, so a caller never has to special-case an empty
    # pool by regenerating geometry itself.
    return {
        "route_mask": point_source,
        "bbox_xyxy": [x1, y1, x1 + point_source.shape[1] - 1,
                      y1 + point_source.shape[0] - 1],
        "coverage_origin_xy": [x1 + source_x1, y1 + source_y1],
        "region_index": int(region_index) if region_index is not None else -1,
        "trajectory_candidates": [dict(row) for row in trajectory_candidate_rows],
        "trajectory_candidate_objects": candidate_objects,
        "fallback_path_polylines": [
            [list(point) for point in segment.get("action_points_xy", [])]
            for segment in selected_segments if segment.get("action_points_xy")
        ],
        "branch_path_polylines": [
            [[int(p[0]), int(p[1])] for p in points_list]
            for points_list in (
                [
                    [
                        [int(p[0]) - x1 - source_x1, int(p[1]) - y1 - source_y1]
                        for p in segment["action_points_xy"]
                    ]
                    for segment in selected_segments
                    if segment.get("action_points_xy")
                ]
                if bool(settings.candidates_enabled)
                else []
            )
            if len(points_list) >= 1
        ],
    }


def candidate_pools_for_mask(
    mask: np.ndarray,
    settings: ActionPointSettings,
    *,
    component_labels: np.ndarray | None = None,
    component_stats: np.ndarray | None = None,
) -> List[Dict[str, object]]:
    """Split one final mask into actionable targets and their candidate pools.

    This is the frozen geometry kernel's only public entry point: it returns
    target masks, candidate objects, coverage masks and motion decompositions,
    and stops there. Ranking, costing and ordering are the decision layer's.
    """
    binary = np.asarray(mask, dtype=bool)
    if not binary.any():
        return []
    targets = _route_source_components(
        binary, settings, component_labels=component_labels,
        component_stats=component_stats,
    )
    routes = []
    for region_index, component in enumerate(targets, start=1):
        gx1, gy1, gx2, gy2 = [int(value) for value in component["group_bbox_xyxy"]]
        route = _tool_coverage_route_for_region(
            np.asarray(component["group_mask"], dtype=bool),
            [gx1, gy1, gx2, gy2], settings,
            region_index=region_index,
        )
        route["route_source_area_pixels"] = int(component["group_area"])
        route["route_group_area_pixels"] = int(component["group_area"])
        route["route_cluster_gap_px"] = float(component["cluster_gap_px"])
        route["action_target_core_radius_px"] = float(component["action_target_core_radius_px"])
        route["action_target_split_from_thin_bridge"] = bool(component["split_from_thin_bridge"])
        routes.append(route)
    return routes
