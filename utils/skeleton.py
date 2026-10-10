"""Skeleton-based route extraction and mask-space projection helpers.

These functions turn one actionable target into candidate centerline paths:
decompose the region into independent action targets, extract graph-diameter
and branch paths from the tool-scale skeleton, walk selected paths as one
continuous route, sample the walk at the calibrated spacing, and project the
sampled walk back onto real exported-mask pixels as a motion-primitive program.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .settings import ActionPointSettings


def dropped_subthreshold_components(
    region_mask: np.ndarray,
    settings: ActionPointSettings,
) -> List[int]:
    """Areas of mask components below the actionable threshold.

    The planner never turns these into targets -- at the tool scale they
    cannot carry an independent action -- but the plan's acceptance
    threshold must sit above the largest such residual in every scenario
    (``T_e > F_max``), so their sizes are recorded instead of silently
    discarded. The threshold is the same ``route_min_component_pixels``
    the target builder uses, so there is one definition of "too small to
    act on".
    """

    binary = np.asarray(region_mask, dtype=np.uint8)
    if not binary.any():
        return []
    label_count, _, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    minimum_area = int(settings.route_min_component_pixels)
    return [
        int(stats[label, cv2.CC_STAT_AREA])
        for label in range(1, label_count)
        if int(stats[label, cv2.CC_STAT_AREA]) < minimum_area
    ]


def _route_source_components(
    region_mask: np.ndarray,
    settings: ActionPointSettings,
    *,
    component_labels: np.ndarray | None = None,
    component_stats: np.ndarray | None = None,
) -> List[Dict[str, object]]:
    """Build independent actionable targets without trusting thin bridges."""

    binary = np.asarray(region_mask, dtype=np.uint8)
    if component_labels is None or component_stats is None:
        label_count, labels, stats, _ = cv2.connectedComponentsWithStats(
            binary, connectivity=8
        )
    else:
        labels = np.asarray(component_labels, dtype=np.int32)
        stats = np.asarray(component_stats, dtype=np.int32)
        if labels.shape != binary.shape or stats.ndim != 2 or stats.shape[0] < 1:
            raise ValueError("component analysis does not match route mask shape")
        label_count = int(stats.shape[0])
    minimum_area = int(settings.route_min_component_pixels)
    core_radius = float(settings.action_target_core_radius_px)
    if label_count <= 1:
        if not binary.any():
            return []
        # ``connectedComponentsWithStats`` includes background in label 0. A
        # single foreground component therefore has label_count == 2, but keep
        # this fallback explicit for callers that provide a stats array without
        # a background row.
        foreground = np.asarray(binary, dtype=bool)
        if int(foreground.sum()) < minimum_area:
            return []
        ys, xs = np.where(foreground)
        return [
            {
                "group_mask": foreground,
                "group_bbox_xyxy": [
                    int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
                ],
                "group_area": int(foreground.sum()),
                "group_component_count": 1,
                "cluster_gap_px": float(settings.route_cluster_gap_px),
                "source_core_count": 1,
                "split_from_thin_bridge": False,
                "action_target_core_radius_px": float(core_radius),
            }
        ]

    component_ids = sorted(
        range(1, label_count),
        key=lambda label: (
            -int(stats[label, cv2.CC_STAT_AREA]),
            int(stats[label, cv2.CC_STAT_TOP]),
            int(stats[label, cv2.CC_STAT_LEFT]),
        ),
    )
    targets: List[Dict[str, object]] = []

    for label in component_ids:
        left = int(stats[label, cv2.CC_STAT_LEFT])
        top = int(stats[label, cv2.CC_STAT_TOP])
        width = int(stats[label, cv2.CC_STAT_WIDTH])
        height = int(stats[label, cv2.CC_STAT_HEIGHT])
        component = labels[top : top + height, left : left + width] == int(label)
        component_area = int(component.sum())
        if component_area < minimum_area:
            continue

        distance = cv2.distanceTransform(
            component.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
        )
        core = np.logical_and(component, distance > core_radius)
        core_count = int(
            cv2.connectedComponents(core.astype(np.uint8), connectivity=8)[0] - 1
        )
        if core_count <= 0:
            target_masks = [component]
        else:
            _, nearest_core = cv2.distanceTransformWithLabels(
                np.logical_not(core).astype(np.uint8),
                cv2.DIST_L2,
                cv2.DIST_MASK_5,
                labelType=cv2.DIST_LABEL_CCOMP,
            )
            target_masks = [
                np.logical_and(component, nearest_core == core_label)
                for core_label in range(1, core_count + 1)
            ]

        for target_mask in target_masks:
            target_area = int(target_mask.sum())
            if target_area < minimum_area:
                continue
            target_y, target_x = np.where(target_mask)
            local_left = int(target_x.min())
            local_right = int(target_x.max())
            local_top = int(target_y.min())
            local_bottom = int(target_y.max())
            cropped_target = target_mask[
                local_top : local_bottom + 1,
                local_left : local_right + 1,
            ]
            targets.append(
                {
                    "group_mask": cropped_target,
                    "group_bbox_xyxy": [
                        left + local_left,
                        top + local_top,
                        left + local_right,
                        top + local_bottom,
                    ],
                    "group_area": target_area,
                    "group_component_count": 1,
                    "cluster_gap_px": float(settings.route_cluster_gap_px),
                    "source_core_count": core_count,
                    "split_from_thin_bridge": bool(core_count > 1),
                    "action_target_core_radius_px": core_radius,
                }
            )

    # Independent action targets stay separate: merging nearby disconnected
    # targets here would turn separate large dirt regions into one instance and
    # make the branch behaviour impossible to audit. Largest area first, then
    # top-left, so the route order is deterministic.
    return sorted(
        [dict(target) for target in targets],
        key=lambda target: (
            -int(target["group_area"]),
            int(target["group_bbox_xyxy"][1]),
            int(target["group_bbox_xyxy"][0]),
        ),
    )


def _actionable_residual(
    residual_mask: np.ndarray,
    *,
    minimum_area: int,
) -> np.ndarray:
    """Keep residual components that independently remain actionable."""

    residual = np.asarray(residual_mask, dtype=bool)
    if not residual.any():
        return residual
    component_count, component_labels, stats, _ = cv2.connectedComponentsWithStats(
        residual.astype(np.uint8), connectivity=8
    )
    # A per-component boolean lookup keeps this one pass over the label image.
    # Comparing each label separately re-scanned the whole mask per component,
    # which dominated runtime on heavily fragmented masks.
    keep_label = (
        np.asarray(stats[:, cv2.CC_STAT_AREA], dtype=np.int64) >= int(minimum_area)
    )
    keep_label[0] = False
    return keep_label[component_labels]


def _skeleton_longest_paths(
    skeleton: np.ndarray,
) -> List[List[Tuple[int, int]]]:
    """Return one graph-diameter path per skeleton component.

    Skeleton branches are candidates for one route segment, not independent
    execution obligations.  Selecting a diameter path here gives the coverage
    planner a stable main route while residual coverage is decided separately.
    """

    binary = np.asarray(skeleton, dtype=bool)
    component_count, labels = cv2.connectedComponents(
        binary.astype(np.uint8), connectivity=8
    )
    offsets = (
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1), (0, 1),
        (1, -1), (1, 0), (1, 1),
    )

    def neighbors(node, node_set):
        y, x = node
        for dy, dx in offsets:
            candidate = (y + dy, x + dx)
            if candidate in node_set:
                yield candidate

    def farthest(start, node_set):
        distances = {start: 0}
        parents: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {start: None}
        queue = deque([start])
        while queue:
            current = queue.popleft()
            for neighbor in neighbors(current, node_set):
                if neighbor in distances:
                    continue
                distances[neighbor] = distances[current] + 1
                parents[neighbor] = current
                queue.append(neighbor)
        endpoint = max(
            distances,
            key=lambda node: (distances[node], -node[0], -node[1]),
        )
        return endpoint, parents

    paths: List[List[Tuple[int, int]]] = []
    for component_id in range(1, int(component_count)):
        nodes = {
            (int(y), int(x))
            for y, x in zip(*np.where(labels == component_id))
        }
        if not nodes:
            continue
        endpoints = sorted(
            node for node in nodes if sum(1 for _ in neighbors(node, nodes)) <= 1
        )
        first_start = endpoints[0] if endpoints else min(nodes)
        first_endpoint, _ = farthest(first_start, nodes)
        last_endpoint, parents = farthest(first_endpoint, nodes)
        path: List[Tuple[int, int]] = []
        current: Optional[Tuple[int, int]] = last_endpoint
        while current is not None:
            path.append(current)
            current = parents.get(current)
        path.reverse()
        paths.append(path)
    return paths


def _skeleton_branch_paths(
    skeleton: np.ndarray,
) -> List[List[Tuple[int, int]]]:
    """Return branch candidates between skeleton endpoints and junctions.

    These paths are only candidates for the coverage selector.  The selector
    may keep one path for an entire action neighborhood and discard all other
    branches that touch the same physical neighborhood.
    """

    binary = np.asarray(skeleton, dtype=bool)
    component_count, labels = cv2.connectedComponents(
        binary.astype(np.uint8), connectivity=8
    )
    offsets = (
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1), (0, 1),
        (1, -1), (1, 0), (1, 1),
    )
    paths: List[List[Tuple[int, int]]] = []

    for component_id in range(1, int(component_count)):
        nodes = {
            (int(y), int(x))
            for y, x in zip(*np.where(labels == component_id))
        }
        if not nodes:
            continue
        component_path_start = len(paths)

        def neighbors(node):
            y, x = node
            for dy, dx in offsets:
                candidate = (y + dy, x + dx)
                if candidate in nodes:
                    yield candidate

        degree = {node: sum(1 for _ in neighbors(node)) for node in nodes}
        junctions = {node for node in nodes if degree[node] != 2}
        if not junctions:
            longest = _skeleton_longest_paths(
                np.logical_and(binary, labels == component_id)
            )
            paths.extend(longest)
            continue

        visited_edges = set()

        def edge_key(first, second):
            return tuple(sorted((first, second)))

        for start in sorted(junctions):
            for first_neighbor in sorted(neighbors(start)):
                first_edge = edge_key(start, first_neighbor)
                if first_edge in visited_edges:
                    continue
                visited_edges.add(first_edge)
                path = [start, first_neighbor]
                previous = start
                current = first_neighbor
                while current not in junctions:
                    next_nodes = sorted(
                        neighbor for neighbor in neighbors(current) if neighbor != previous
                    )
                    if not next_nodes:
                        break
                    next_node = next_nodes[0]
                    visited_edges.add(edge_key(current, next_node))
                    path.append(next_node)
                    previous, current = current, next_node
                if len(path) > 1:
                    paths.append(path)
        if len(paths) == component_path_start:
            paths.append([min(nodes)])
    return paths


def _route_walk_from_paths(
    paths: Sequence[Sequence[Tuple[int, int]]],
) -> List[Tuple[int, int]]:
    """Traverse selected skeleton paths as one continuous route walk.

    The selected paths share junctions on the planning skeleton in the normal
    case.  An edge walk visits each accepted branch and explicitly backtracks
    to the junction, so a branch becomes a detour in one route instead of a
    new action segment.  Disconnected planning components are connected by a
    virtual straight bridge; the caller projects sampled points back to the
    real exported mask, so bridge pixels never become exported coordinates.
    """

    normalized_paths: List[List[Tuple[int, int]]] = []
    for path in paths:
        normalized: List[Tuple[int, int]] = []
        for node in path:
            point = (int(node[0]), int(node[1]))
            if not normalized or normalized[-1] != point:
                normalized.append(point)
        if normalized:
            normalized_paths.append(normalized)
    if not normalized_paths:
        return []

    adjacency: Dict[Tuple[int, int], set[Tuple[int, int]]] = {}
    for path in normalized_paths:
        for node in path:
            adjacency.setdefault(node, set())
        for first, second in zip(path, path[1:]):
            adjacency[first].add(second)
            adjacency[second].add(first)

    unassigned = set(adjacency)
    components: List[set[Tuple[int, int]]] = []
    while unassigned:
        start = min(unassigned)
        component = {start}
        queue = deque([start])
        unassigned.remove(start)
        while queue:
            current = queue.popleft()
            for neighbor in adjacency[current]:
                if neighbor in unassigned:
                    unassigned.remove(neighbor)
                    component.add(neighbor)
                    queue.append(neighbor)
        components.append(component)

    def edge_key(first: Tuple[int, int], second: Tuple[int, int]):
        return tuple(sorted((first, second)))

    def component_walk(
        component: set[Tuple[int, int]],
        preferred_start: Tuple[int, int] | None,
    ) -> List[Tuple[int, int]]:
        endpoints = sorted(
            node for node in component if len(adjacency[node] & component) <= 1
        )
        start = (
            preferred_start
            if preferred_start in component
            else endpoints[0]
            if endpoints
            else min(component)
        )
        visited_edges = set()
        walk = [start]
        # The walk must stop at the last genuinely new node. The DFS backtracks
        # after the final branch, and appending that pure backtrack would double
        # a straight dirt band's route length and its point count.
        last_new_position = 0
        stack: List[Tuple[Tuple[int, int], int]] = [(start, 0)]
        while stack:
            current, index = stack[-1]
            neighbors = sorted(adjacency[current] & component)
            while index < len(neighbors) and edge_key(
                current, neighbors[index]
            ) in visited_edges:
                index += 1
            if index >= len(neighbors):
                stack.pop()
                if stack:
                    parent = stack[-1][0]
                    if walk[-1] != parent:
                        walk.append(parent)
                continue
            stack[-1] = (current, index + 1)
            neighbor = neighbors[index]
            visited_edges.add(edge_key(current, neighbor))
            walk.append(neighbor)
            last_new_position = len(walk) - 1
            stack.append((neighbor, 0))
        return walk[: last_new_position + 1]

    def virtual_bridge(
        first: Tuple[int, int], second: Tuple[int, int]
    ) -> List[Tuple[int, int]]:
        steps = max(abs(int(second[0]) - int(first[0])), abs(int(second[1]) - int(first[1])))
        if steps <= 1:
            return [first, second]
        return [
            (
                int(round(first[0] + (second[0] - first[0]) * index / steps)),
                int(round(first[1] + (second[1] - first[1]) * index / steps)),
            )
            for index in range(steps + 1)
        ]

    first_path_start = normalized_paths[0][0]
    remaining_components = list(components)
    first_component = next(
        component
        for component in remaining_components
        if first_path_start in component
    )
    remaining_components.remove(first_component)
    ordered_components = [first_component]
    first_component_route = component_walk(first_component, first_path_start)
    # Chain the remaining components from where the first walk actually ends,
    # not from where it starts, so the route never folds back across itself.
    current_end = first_component_route[-1]
    while remaining_components:
        next_component = min(
            remaining_components,
            key=lambda component: min(
                (node[0] - current_end[0]) ** 2 + (node[1] - current_end[1]) ** 2
                for node in component
            ),
        )
        remaining_components.remove(next_component)
        ordered_components.append(next_component)
        current_end = min(
            next_component,
            key=lambda node: (node[0] - current_end[0]) ** 2
            + (node[1] - current_end[1]) ** 2,
        )

    walk: List[Tuple[int, int]] = []
    previous_end: Tuple[int, int] | None = None
    for index, component in enumerate(ordered_components):
        if index == 0:
            component_route = first_component_route
        else:
            preferred = min(
                component,
                key=lambda node: (node[0] - previous_end[0]) ** 2
                + (node[1] - previous_end[1]) ** 2,
            )
            bridge = virtual_bridge(previous_end, preferred)
            walk.extend(bridge if not walk else bridge[1:])
            component_route = component_walk(component, preferred)
        walk.extend(component_route if not walk else component_route[1:])
        previous_end = walk[-1]
    return walk


def _sample_skeleton_path(
    path: Sequence[Tuple[int, int]],
    *,
    processing_scale: float,
    spacing_px: float,
) -> Tuple[List[Tuple[float, float]], float]:
    if not path:
        return [], 0.0
    coordinates = np.asarray(path, dtype=np.float64)
    if len(coordinates) <= 1:
        cumulative = np.asarray([0.0], dtype=np.float64)
    else:
        cumulative = np.concatenate(
            (
                np.asarray([0.0]),
                np.cumsum(
                    np.linalg.norm(np.diff(coordinates, axis=0), axis=1)
                    / float(processing_scale)
                ),
            )
        )
    route_length = float(cumulative[-1])
    if route_length <= float(spacing_px):
        distances = [route_length * 0.5]
    else:
        count = max(1, int(math.ceil(route_length / float(spacing_px))))
        distances = [
            route_length * (index + 0.5) / count
            for index in range(count)
        ]
    sampled: List[Tuple[float, float]] = []
    for distance in distances:
        index = int(np.searchsorted(cumulative, distance, side="left"))
        index = min(index, len(path) - 1)
        if index <= 0 or cumulative[index] <= cumulative[index - 1]:
            y_value, x_value = path[index]
        else:
            previous_distance = float(cumulative[index - 1])
            interval = float(cumulative[index] - previous_distance)
            fraction = float((distance - previous_distance) / interval)
            previous_y, previous_x = path[index - 1]
            current_y, current_x = path[index]
            y_value = float(previous_y) + fraction * (float(current_y) - float(previous_y))
            x_value = float(previous_x) + fraction * (float(current_x) - float(previous_x))
        sampled.append((float(x_value), float(y_value)))
    return sampled, route_length


def _nearest_source_pixel(
    source: np.ndarray,
    y: int,
    x: int,
    *,
    source_coordinates: np.ndarray,
) -> Tuple[int, int]:
    """Snap one coordinate onto the nearest true pixel of ``source``.

    Only a growing local window is inspected, so the cost scales with the real
    projection error instead of the whole target crop.  A full-crop nearest
    coordinate transform was the dominant runtime cost while producing the same
    snapped point, because projection error is bounded by the processing scale.
    """

    height, width = source.shape
    if bool(source[y, x]):
        return int(y), int(x)
    limit = max(height, width)
    radius = 1
    while radius <= limit:
        y1 = max(0, y - radius)
        y2 = min(height, y + radius + 1)
        x1 = max(0, x - radius)
        x2 = min(width, x + radius + 1)
        window = source[y1:y2, x1:x2]
        if window.any():
            window_y, window_x = np.where(window)
            offsets_y = window_y.astype(np.int64) + y1 - int(y)
            offsets_x = window_x.astype(np.int64) + x1 - int(x)
            squared = offsets_y * offsets_y + offsets_x * offsets_x
            # Deterministic tie-break: closest, then smallest row, then column.
            order = np.lexsort((window_x, window_y, squared))
            best = int(order[0])
            return int(window_y[best] + y1), int(window_x[best] + x1)
        radius *= 2
    deltas = source_coordinates.astype(np.int64) - np.asarray(
        [int(y), int(x)], dtype=np.int64
    )
    squared = np.sum(deltas * deltas, axis=1)
    nearest_index = int(np.argmin(squared))
    return (
        int(source_coordinates[nearest_index, 0]),
        int(source_coordinates[nearest_index, 1]),
    )


def _motion_primitive(
    kind: str, run: Sequence[Tuple[Tuple[int, int], int]]
) -> Dict[str, object]:
    """Describe one run of a projected walk as a motion primitive."""

    length = 0.0
    for (point_a, _), (point_b, _) in zip(run, run[1:]):
        length += math.hypot(
            float(point_b[0]) - float(point_a[0]),
            float(point_b[1]) - float(point_a[1]),
        )
    return {
        "primitive": str(kind),
        "waypoint_indices": [int(index) for _, index in run],
        "length_px": float(length),
    }


def _project_processing_walk(
    points: Sequence[Tuple[int, int]],
    *,
    processing_scale: float,
    source_mask: np.ndarray,
    source_coordinates: np.ndarray | None = None,
) -> Tuple[List[List[int]], List[Dict[str, object]]]:
    """Project a planned walk onto real mask pixels and describe its execution.

    The planned walk may retrace its own steps (a spur is walked out and back),
    while exported waypoints stay deduplicated. Both are kept: the return is a
    motion primitive, never a duplicated waypoint. ``sweep`` primitives move
    over fresh waypoints; ``return_traverse`` primitives retrace existing
    waypoints back along the same line. Indices refer to the deduplicated
    waypoint list, so the executor can rebuild the true traversal from the
    exported points alone.
    """

    source = np.asarray(source_mask, dtype=bool)
    if source_coordinates is None:
        source_coordinates = np.column_stack(np.where(source)).astype(np.int32)
    if not len(source_coordinates):
        return [], []
    height, width = source.shape
    projected: List[List[int]] = []
    seen: Dict[Tuple[int, int], int] = {}
    visited: List[Tuple[Tuple[int, int], int, bool]] = []
    for x, y in points:
        original_x = int(round((float(x) + 0.5) / processing_scale - 0.5))
        original_y = int(round((float(y) + 0.5) / processing_scale - 0.5))
        original_x = int(np.clip(original_x, 0, width - 1))
        original_y = int(np.clip(original_y, 0, height - 1))
        original_y, original_x = _nearest_source_pixel(
            source,
            original_y,
            original_x,
            source_coordinates=source_coordinates,
        )
        point = (original_x, original_y)
        index = seen.get(point)
        if index is None:
            index = len(projected)
            seen[point] = index
            projected.append([original_x, original_y])
            visited.append((point, index, True))
        else:
            visited.append((point, index, False))

    primitives: List[Dict[str, object]] = []
    if not visited:
        return projected, primitives
    run_kind = "sweep" if visited[0][2] else "return_traverse"
    run: List[Tuple[Tuple[int, int], int]] = [(visited[0][0], visited[0][1])]
    for point, index, is_new in visited[1:]:
        if index == run[-1][1]:
            continue
        kind = "sweep" if is_new else "return_traverse"
        if kind == run_kind:
            run.append((point, index))
            continue
        primitives.append(_motion_primitive(run_kind, run))
        if kind == "return_traverse":
            # A return retraces from the waypoint just reached, so that pivot
            # waypoint leads the run and each primitive stays self-contained.
            run = [run[-1], (point, index)]
        else:
            run = [(point, index)]
        run_kind = kind
    primitives.append(_motion_primitive(run_kind, run))
    return projected, primitives


def _project_processing_points(
    points: Sequence[Tuple[int, int]],
    *,
    processing_scale: float,
    source_mask: np.ndarray,
    source_coordinates: np.ndarray | None = None,
) -> List[List[int]]:
    projected, _ = _project_processing_walk(
        points,
        processing_scale=processing_scale,
        source_mask=source_mask,
        source_coordinates=source_coordinates,
    )
    return projected
