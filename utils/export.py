"""Mask audit geometry and downstream VLA instance export.

``_mask_geometry`` is the single entry point that turns an exported ``draft
mask`` into the downstream VLA structure: it recomputes ``instances``,
``bbox_from_mask_xyxy`` and ``action_points_xy`` from the real exported mask,
attaches the route/trajectory audit for each instance, and validates every
point against the mask through the consumer-facing contract.

The Ground_SAM allowed-region orchestration (``apply_...`` and its I/O helpers)
is intentionally not part of PRISM: this module recomputes geometry from an
in-memory mask and settings only.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence

import cv2
import numpy as np

from .contracts import normalize_action_points_xy
from .planner import action_routes_for_mask
from .settings import ACTION_POINT_SOURCE, ActionPointSettings
from .workspace import mask_to_bbox_xyxy


def _mask_geometry(
    mask: np.ndarray,
    *,
    include_action_points: bool = True,
    action_point_settings: Optional[ActionPointSettings] = None,
    route_records: Optional[Sequence[Mapping[str, object]]] = None,
    mask_component_count: Optional[int] = None,
) -> Dict[str, object]:
    """Build mask audit geometry and, when enabled, one route instance."""

    binary = np.asarray(mask, dtype=bool)
    if action_point_settings is None:
        raise ValueError("action_point_settings is required for route geometry")
    routes = (
        list(route_records)
        if route_records is not None
        else (
            action_routes_for_mask(
                binary,
                action_point_settings,
            )
            if include_action_points
            else []
        )
    )
    instances: List[Dict[str, object]] = []
    for instance_id, route in enumerate(routes):
        bbox = [int(value) for value in route["bbox_xyxy"]]
        route_mask = np.asarray(route["route_mask"], dtype=bool)
        instance = {
            "index": int(instance_id),
            "instance_id": int(instance_id),
            "phrase": "dirty_region",
            "target_label": "dirty_region",
            "accepted": True,
            "reject_reason": "",
            "area_pixels": int(route_mask.sum()),
            "bbox_from_mask_xyxy": bbox,
            "mask_component_count": int(route.get("mask_component_count", 1)),
        }
        if include_action_points:
            instance["action_points_xy"] = normalize_action_points_xy(
                route["points"],
                field_name=f"instances[{instance_id}].action_points_xy",
                mask=binary,
            )
            instance["action_point_source"] = ACTION_POINT_SOURCE
            instance["action_point_status"] = str(route["status"])
            instance["action_point_coverage_status"] = str(
                route["coverage_status"]
            )
            instance["action_point_count"] = len(instance["action_points_xy"])
            instance["action_point_route_component_count"] = int(
                route["route_component_count"]
            )
            instance["action_point_route_source_area_pixels"] = int(
                route["route_source_area_pixels"]
            )
            instance["action_point_route_group_area_pixels"] = int(
                route.get("route_group_area_pixels", route["route_source_area_pixels"])
            )
            instance["action_point_route_cluster_gap_px"] = float(
                route.get(
                    "route_cluster_gap_px",
                    action_point_settings.route_cluster_gap_px,
                )
            )
            instance["action_target_core_radius_px"] = float(
                route.get(
                    "action_target_core_radius_px",
                    action_point_settings.action_target_core_radius_px,
                )
            )
            instance["action_target_split_from_thin_bridge"] = bool(
                route.get("action_target_split_from_thin_bridge", False)
            )
            instance["action_target_source_core_count"] = int(
                route.get("action_target_source_core_count", 0)
            )
            instance["action_point_route_length_px"] = float(
                route["route_length_px"]
            )
            # Route length is the exported waypoint-sequence polyline; the
            # motion-primitive program carries the real traversal, including
            # return legs that are never duplicated as action points.
            instance["action_point_waypoint_polyline_length_px"] = float(
                route.get("route_waypoint_polyline_length_px", route["route_length_px"])
            )
            instance["action_point_execution_length_px"] = float(
                route.get("route_execution_length_px", 0.0)
            )
            instance["action_point_return_traversal_count"] = int(
                route.get("route_return_traversal_count", 0)
            )
            instance["action_point_requires_return_traversal"] = bool(
                int(route.get("route_return_traversal_count", 0)) > 0
            )
            instance["action_point_motion_primitive_count"] = int(
                len(route.get("motion_primitives", []) or [])
            )
            instance["action_point_motion_primitives"] = [
                dict(primitive)
                for primitive in (route.get("motion_primitives", []) or [])
            ]
            # Carried trajectory record: which candidate the representer
            # declared, what it plans, and the data-only pool rows. The
            # candidate OBJECTS are stripped here because they carry arrays --
            # an in-process decision layer reads them off the route directly.
            instance["trajectory_primitive_type"] = str(
                route.get("trajectory_primitive_type", "branch_sweep")
            )
            instance["trajectory_pattern"] = str(
                route.get("trajectory_pattern", "skeleton_traversal")
            )
            instance["cleaning_primitive"] = dict(
                route.get("cleaning_primitive", {}) or {}
            )
            instance["action_point_planned_path_length_px"] = float(
                route.get("planned_path_length_px", 0.0)
            )
            instance["trajectory_candidates"] = [
                dict(row) for row in (route.get("trajectory_candidates", []) or [])
            ]
            instance["action_point_route_spacing_px"] = float(
                route["route_spacing_px"]
            )
            instance["action_point_route_support_area_pixels"] = int(
                route.get("route_support_area_pixels", route["route_source_area_pixels"])
            )
            instance["action_point_route_support_component_count"] = int(
                route.get("route_support_component_count", route["route_component_count"])
            )
            instance["action_point_route_virtual_bridge_pixels"] = int(
                route.get("route_virtual_bridge_pixels", 0)
            )
            instance["action_segments"] = [
                {
                    **dict(segment),
                    "action_points_xy": normalize_action_points_xy(
                        segment["action_points_xy"],
                        field_name=(
                            f"instances[{instance_id}].action_segments"
                            f"[{segment_id}].action_points_xy"
                        ),
                        mask=binary,
                    ),
                }
                for segment_id, segment in enumerate(route.get("segments", []))
            ]
            instance["action_point_route_segment_count"] = int(
                route.get("route_segment_count", len(instance["action_segments"]))
            )
            instance["action_point_route_target_area_pixels"] = int(
                route.get("route_target_area_pixels", 0)
            )
            instance["action_point_route_uncovered_target_area_pixels"] = int(
                route.get("route_uncovered_target_area_pixels", 0)
            )
            instance["action_point_route_uncovered_actionable_area_pixels"] = int(
                route.get("route_uncovered_actionable_area_pixels", 0)
            )
            instance["action_point_route_covered_target_area_pixels"] = int(
                route.get("route_covered_target_area_pixels", 0)
            )
            instance["action_point_route_target_coverage_ratio"] = float(
                route.get("route_target_coverage_ratio", 0.0)
            )
            instance["action_point_ordered"] = bool(instance["action_segments"])
        instances.append(instance)

    bbox = mask_to_bbox_xyxy(binary)
    component_count = (
        int(mask_component_count)
        if mask_component_count is not None
        else int(cv2.connectedComponents(binary.astype(np.uint8), connectivity=8)[0] - 1)
    )
    routed_component_count = int(
        sum(int(route.get("mask_component_count", 0)) for route in routes)
    )
    geometry = {
        "area_pixels": int(binary.sum()),
        "instance_count": int(len(instances)),
        "bbox_from_mask_xyxy": [int(value) for value in bbox],
        "mask_component_count": component_count,
        "instances": instances,
        "action_route_count": int(len(routes)),
        "action_route_filtered_component_count": int(
            max(0, component_count - routed_component_count)
        ),
    }
    if include_action_points:
        geometry["action_points_xy"] = normalize_action_points_xy([
            point for instance in instances for point in instance["action_points_xy"]
        ])
        geometry["action_point_source"] = ACTION_POINT_SOURCE if instances else (
            "subthreshold_dirty_area"
            if int(geometry["area_pixels"]) > 0
            else "empty_mask"
        )
        geometry["action_point_config"] = action_point_settings.as_dict()
        geometry["action_point_route_count"] = int(
            sum(1 for instance in instances if instance["action_points_xy"])
        )
        geometry["action_point_status_counts"] = {
            status: sum(
                1 for instance in instances if instance["action_point_status"] == status
            )
            for status in sorted(
                {str(instance["action_point_status"]) for instance in instances}
            )
        }
        geometry["action_point_coverage_status_counts"] = {
            status: sum(
                1
                for instance in instances
                if instance["action_point_coverage_status"] == status
            )
            for status in sorted(
                {
                    str(instance["action_point_coverage_status"])
                    for instance in instances
                }
            )
            }
        geometry["action_point_route_support_area_pixels"] = int(
            sum(
                int(route.get("route_support_area_pixels", 0))
                for route in routes
            )
        )
        geometry["action_point_route_support_component_count"] = int(
            sum(
                int(route.get("route_support_component_count", 0))
                for route in routes
            )
        )
        geometry["action_point_route_virtual_bridge_pixels"] = int(
            sum(int(route.get("route_virtual_bridge_pixels", 0)) for route in routes)
        )
        geometry["action_point_route_segment_count"] = int(
            sum(int(route.get("route_segment_count", 0)) for route in routes)
        )
        geometry["action_point_route_target_area_pixels"] = int(
            sum(
                int(route.get("route_target_area_pixels", 0))
                for route in routes
            )
        )
        geometry["action_point_route_uncovered_target_area_pixels"] = int(
            sum(
                int(route.get("route_uncovered_target_area_pixels", 0))
                for route in routes
            )
        )
        geometry["action_point_route_uncovered_actionable_area_pixels"] = int(
            sum(
                int(route.get("route_uncovered_actionable_area_pixels", 0))
                for route in routes
            )
        )
        geometry["action_point_route_covered_target_area_pixels"] = int(
            sum(
                int(route.get("route_covered_target_area_pixels", 0))
                for route in routes
            )
        )
        target_area = int(geometry["action_point_route_target_area_pixels"])
        geometry["action_point_route_target_coverage_ratio"] = float(
            int(geometry["action_point_route_covered_target_area_pixels"])
            / max(1, target_area)
        )
    return geometry
