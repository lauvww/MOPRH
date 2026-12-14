"""State encoding for the joint motion policy.

Two things are encoded, and they are different facts:

* **state query** -- what is true right now: the tool's real current pose
  (heading included), the most recently executed unit (by stable unit id),
  which targets are still unowned, how many generated slots remain, how much
  coverage of each original requirement is still unmet, what the current draft
  organisation is, and how expensive the route has grown relative to the
  problem's step reference.  The query enters the decoder as a residual added
  to the frozen decoder's context embedding (never as one scalar added to every
  logit).
* **per-action local facts** -- for each candidate action, the geometric facts
  of the action itself (primitive, axis/layout/contour/branch parameters,
  component scope, entry/exit, heading, length, turns, coverage increment,
  duplicate coverage, pending work) and its relation edges (same
  program/component/slot, same pass adjacent fragment, real directed transition,
  endpoint distance and angle, footprint overlap, target adjacency).

None of this is cached across optimizer steps; the numbers are recomputed from
the context (which only advances through ``apply_action``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ...contracts.geometry import coverage_mask, coverage_origin

STATE_QUERY_DIM = 24
LOCAL_ACTION_DIM = 16
LOCAL_RELATION_DIM = 8
LOCAL_MOTION_EMBED_DIM = 128

_STATE_QUERY_NAMES: Tuple[str, ...] = (
    "current_x_mm",
    "current_y_mm",
    "current_heading_sin",
    "current_heading_cos",
    "has_current_pose",
    "current_valid",
    "recent_unit_age_frac",
    "recent_unit_has_pose",
    "unowned_target_fraction",
    "unowned_target_count_norm",
    "pending_slot_fraction",
    "pending_slot_count_norm",
    "remaining_coverage_mean",
    "remaining_coverage_min",
    "draft_active",
    "draft_pending_component",
    "draft_complete_fraction",
    "accumulated_cost_quantile",
    "step_fraction",
    "committed_program_count_norm",
    "committed_slot_count_norm",
    "owned_target_fraction",
    "route_cost_so_far_norm",
    "initial_pose_fraction",
)

_LOCAL_ACTION_NAMES: Tuple[str, ...] = (
    "kind_organization",
    "kind_primitive",
    "kind_geometry",
    "kind_next_unit",
    "kind_finish",
    "is_area",
    "is_contour",
    "is_branch",
    "sweep_length_norm",
    "turn_count_log",
    "coverage_increment",
    "duplicate_coverage",
    "entry_x_norm",
    "entry_y_norm",
    "heading_sin",
    "heading_cos",
)

_LOCAL_RELATION_NAMES: Tuple[str, ...] = (
    "same_program",
    "same_component",
    "same_slot",
    "same_pass_adjacent",
    "directed_transition_feasible",
    "endpoint_distance_norm",
    "heading_angle_gap",
    "footprint_overlap",
)


def _norm(value: float, scale: float) -> float:
    if scale <= 0.0:
        return 0.0
    return float(max(-1.0, min(1.0, float(value) / float(scale))))


def _heading_sin_cos(heading: Optional[float]) -> Tuple[float, float]:
    if heading is None:
        return 0.0, 0.0
    return float(math.sin(heading)), float(math.cos(heading))


def _local_unit_positions(problem) -> Tuple[np.ndarray, float]:
    count = len(problem.nodes)
    positions = np.zeros((count, 2), dtype=np.float32)
    max_abs = 1.0
    for index, node in enumerate(problem.nodes):
        if node.entry_pose is not None:
            positions[index, 0] = float(node.entry_pose.x)
            positions[index, 1] = float(node.entry_pose.y)
            max_abs = max(max_abs, abs(float(node.entry_pose.x)), abs(float(node.entry_pose.y)))
    return positions, max_abs


def encode_state_query(context, *, reference_cost_s: float = 0.0) -> np.ndarray:
    """The dynamic state query vector of shape ``(STATE_QUERY_DIM,)``."""

    problem = context.problem
    domain = context.domain
    total_targets = max(1, len(domain.targets))
    unowned = context.unowned_targets()
    total_slots = len(context.slots)
    pending = context.pending_slots()
    covered_fractions = []
    for target_id in domain.target_ids():
        requirement = context.requirements.get(target_id)
        if requirement is None:
            continue
        # Remaining coverage of the requirement given executed footprints.
        covered_fractions.append(1.0 - context.coverage_fraction(target_id))
    if covered_fractions:
        remaining_mean = float(np.mean(covered_fractions))
        remaining_min = float(np.min(covered_fractions))
    else:
        remaining_mean = 0.0
        remaining_min = 0.0
    draft = context.draft
    draft_pending = 0.0
    draft_complete_fraction = 0.0
    if draft is not None and draft.components:
        complete = sum(1 for item in draft.components if item.complete)
        draft_complete_fraction = float(complete) / float(len(draft.components))
        draft_pending = 1.0 if draft.pending() is not None else 0.0
    pose = context.current_pose
    heading_sin, heading_cos = _heading_sin_cos(None if pose is None else pose.heading_rad)
    profile = dict(getattr(problem, "metadata", {}).get("tool_profile", {}) or {})
    mm_per_px = float(profile.get("deployment_mm_per_px", 0.2))
    pose_scale = 1000.0
    recent_age = 0.0
    if context.executed_unit_ids:
        recent_age = 1.0 / float(max(1, len(context.executed_unit_ids)))
    initial_frac = 0.0
    if context.initial_pose is not None:
        initial_frac = 1.0
    vector = np.asarray(
        [
            _norm(0.0 if pose is None else pose.x * mm_per_px, pose_scale),
            _norm(0.0 if pose is None else pose.y * mm_per_px, pose_scale),
            heading_sin,
            heading_cos,
            1.0 if pose is not None else 0.0,
            1.0 if context.current_unit_id is not None else 0.0,
            recent_age,
            1.0 if pose is not None else 0.0,
            float(len(unowned)) / float(total_targets),
            _norm(len(unowned), 8.0),
            float(len(pending)) / float(max(1, total_slots)),
            _norm(len(pending), 64.0),
            remaining_mean,
            remaining_min,
            1.0 if draft is not None else 0.0,
            draft_pending,
            draft_complete_fraction,
            context.accumulated_cost_quantile(reference_cost_s),
            _norm(len(context.executed_unit_ids), 64.0),
            _norm(len(context.programs), 8.0),
            _norm(len(context.slots), 128.0),
            float(len(context.owned_targets)) / float(total_targets),
            _norm(context.cost_s, max(reference_cost_s, 1e-6)),
            initial_frac,
        ],
        dtype=np.float32,
    )
    return vector


def _action_basic_features(context, action, *, position_scale: float = 1.0) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Per-action local geometric facts (16 columns) plus a relation descriptor."""

    payload = action.payload
    kind = action.kind
    row = np.zeros((LOCAL_ACTION_DIM,), dtype=np.float32)
    row[0] = 1.0 if kind.value == "select_organization" else 0.0
    row[1] = 1.0 if kind.value == "select_primitive" else 0.0
    row[2] = 1.0 if kind.value == "select_geometry" else 0.0
    row[3] = 1.0 if kind.value == "select_next_unit" else 0.0
    row[4] = 1.0 if kind.value == "finish" else 0.0
    relation = {
        "program_id": "",
        "component_id": "",
        "slot_id": "",
        "plan_id": "",
        "fragment_key": None,
        "entry_xy": None,
        "exit_xy": None,
        "heading": None,
        "footprint": None,
        "target_id": str(getattr(payload, "target_id", "")),
    }
    problem = context.problem
    if kind.value == "select_next_unit":
        slot = context.slots.get(payload.slot_id)
        if slot is not None:
            node = slot.variants.get(payload.variant_id)
            if node is not None:
                primitive = str(node.primitive_type)
                row[5] = 1.0 if primitive == "area" else 0.0
                row[6] = 1.0 if primitive == "contour" else 0.0
                row[7] = 1.0 if primitive == "branch" else 0.0
                row[8] = _norm(float(node.sweep_length_px), 2000.0)
                row[9] = math.log1p(max(0, int(node.local_turn_count))) / math.log1p(64.0)
                requirement = context.requirements.get(str(node.target_id))
                if requirement is not None:
                    total = float(max(1, int(requirement["mask"].sum())))
                    footprint = node.coverage_geometry
                    covered_now = context.covered_union_for(str(node.target_id))
                    if isinstance(footprint, dict) and "mask" in footprint:
                        mask = coverage_mask(footprint)
                        origin = coverage_origin(footprint)
                        ref_origin = requirement["origin_xy"]
                        dx = origin[0] - ref_origin[0]
                        dy = origin[1] - ref_origin[1]
                        h, w = covered_now.shape
                        y1, y2 = max(0, dy), min(h, dy + mask.shape[0])
                        x1, x2 = max(0, dx), min(w, dx + mask.shape[1])
                        increment = 0
                        overlap = 0
                        if y2 > y1 and x2 > x1:
                            piece = mask[
                                y1 - dy : y1 - dy + (y2 - y1), x1 - dx : x1 - dx + (x2 - x1)
                            ]
                            new_pixels = np.logical_and(
                                piece, np.logical_not(covered_now[y1:y2, x1:x2])
                            )
                            overlap_pixels = np.logical_and(piece, covered_now[y1:y2, x1:x2])
                            requirement_mask = requirement["mask"]
                            increment = int(
                                np.logical_and(
                                    new_pixels, requirement_mask[y1:y2, x1:x2]
                                ).sum()
                            )
                            overlap = int(
                                np.logical_and(
                                    overlap_pixels, requirement_mask[y1:y2, x1:x2]
                                ).sum()
                            )
                        row[10] = _norm(float(increment) / total, 1.0)
                        row[11] = _norm(float(overlap) / total, 1.0)
                if node.entry_pose is not None:
                    row[12] = _norm(float(node.entry_pose.x), 4096.0)
                    row[13] = _norm(float(node.entry_pose.y), 4096.0)
                    h_sin, h_cos = _heading_sin_cos(node.entry_pose.heading_rad)
                    row[14] = h_sin
                    row[15] = h_cos
                relation["program_id"] = str(slot.program_id)
                relation["component_id"] = str(slot.geometry_unit_id.split(":pass:")[0])
                relation["slot_id"] = str(slot.slot_id)
                relation["plan_id"] = str(slot.plan_id)
                relation["fragment_key"] = node.fragment_key
                relation["heading"] = None if node.entry_pose is None else node.entry_pose.heading_rad
                relation["entry_xy"] = (
                    (node.entry_pose.x, node.entry_pose.y) if node.entry_pose is not None else None
                )
                relation["exit_xy"] = (
                    (node.exit_pose.x, node.exit_pose.y) if node.exit_pose is not None else None
                )
                relation["footprint"] = node.coverage_geometry
                relation["target_id"] = str(node.target_id)
    elif kind.value == "select_organization":
        relation["target_id"] = str(payload.target_id)
    elif kind.value == "select_primitive":
        draft = context.draft
        component = None if draft is None else draft.pending()
        if component is not None:
            relation["component_id"] = str(component.component_id)
            relation["program_id"] = str(draft.program_id())
            relation["target_id"] = str(component.target_id)
            primitive = str(payload.primitive)
            row[5] = 1.0 if primitive == "area" else 0.0
            row[6] = 1.0 if primitive == "contour" else 0.0
            row[7] = 1.0 if primitive == "branch" else 0.0
    elif kind.value == "select_geometry":
        draft = context.draft
        component = None if draft is None else draft.pending()
        if component is not None:
            relation["component_id"] = str(component.component_id)
            relation["program_id"] = str(draft.program_id())
            relation["target_id"] = str(component.target_id)
            primitive = str(payload.primitive)
            row[5] = 1.0 if primitive == "area" else 0.0
            row[6] = 1.0 if primitive == "contour" else 0.0
            row[7] = 1.0 if primitive == "branch" else 0.0
            probe = context.probe.probe(
                component.scope_key,
                component.target_id,
                primitive,
                dict(payload.parameters),
                target_ids=component.target_ids,
                decomposition=component.decomposition,
                part_id=component.part_id,
                region_override=component.region_override,
            )
            relation["footprint"] = probe.get("coverage")
            parameters = dict(payload.parameters)
            axis_deg = parameters.get("sweep_axis_deg")
            if axis_deg is not None:
                radians = math.radians(float(axis_deg))
                row[14] = math.sin(radians)
                row[15] = math.cos(radians)
            start_side = str(parameters.get("start_side", ""))
            strip_order = str(parameters.get("strip_order", ""))
            orientation = str(parameters.get("orientation", ""))
            loop_order = str(parameters.get("loop_order", ""))
            value = (
                (1.0 if start_side == "high" else 0.0)
                + (1.0 if strip_order == "boustrophedon" else 0.0)
                + (1.0 if strip_order == "longest_first" else 0.0)
                + (1.0 if orientation == "ccw" else 0.0)
                + (1.0 if orientation == "cw" else 0.0)
                + (1.0 if loop_order == "smallest_first" else 0.0)
            )
            row[10] = min(1.0, value / 4.0)
    return row, relation


def _relation_features(first: Dict[str, Any], second: Dict[str, Any], max_distance: float) -> np.ndarray:
    row = np.zeros((LOCAL_RELATION_DIM,), dtype=np.float32)
    row[0] = 1.0 if first["program_id"] and first["program_id"] == second["program_id"] else 0.0
    row[1] = 1.0 if first["component_id"] and first["component_id"] == second["component_id"] else 0.0
    row[2] = 1.0 if first["slot_id"] and first["slot_id"] == second["slot_id"] else 0.0
    fk1, fk2 = first.get("fragment_key"), second.get("fragment_key")
    if fk1 and fk2:
        same_pass = (
            fk1[0] == fk2[0]
            and fk1[1] == fk2[1]
            and fk1[3] == fk2[3]
            and abs(int(fk1[2]) - int(fk2[2])) == 1
        )
        row[3] = 1.0 if same_pass else 0.0
        row[4] = 1.0 if same_pass else 0.0
    e1, e2 = first.get("exit_xy"), second.get("entry_xy")
    if e1 is not None and e2 is not None:
        distance = math.hypot(e2[0] - e1[0], e2[1] - e1[1])
        row[5] = _norm(distance, max_distance)
    h1, h2 = first.get("heading"), second.get("heading")
    if h1 is not None and h2 is not None:
        gap = abs(((h2 - h1 + math.pi) % (2 * math.pi)) - math.pi)
        row[6] = float(gap / math.pi)
    f1, f2 = first.get("footprint"), second.get("footprint")
    if isinstance(f1, dict) and isinstance(f2, dict) and "mask" in f1 and "mask" in f2:
        try:
            m1 = coverage_mask(f1)
            m2 = coverage_mask(f2)
            o1 = coverage_origin(f1)
            o2 = coverage_origin(f2)
            if m1.shape == m2.shape and o1 == o2 and m1.any() and m2.any():
                inter = int(np.logical_and(m1, m2).sum())
                union = int(np.logical_or(m1, m2).sum())
                row[7] = float(inter) / float(max(1, union))
        except ValueError:
            pass
    return row


def build_action_features(
    context, actions: Sequence[Any], *, max_distance_hint: float = 1000.0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-action features ``(N, LOCAL_ACTION_DIM)``, local relation edges
    ``(2, E)`` and edge features ``(E, LOCAL_RELATION_DIM)``.

    Edges connect actions that share a program/component/slot, adjacent pass
    fragments, or are spatial neighbours by directed transition; no dense
    all-pairs graph is built.
    """

    rows: List[np.ndarray] = []
    relations: List[Dict[str, Any]] = []
    for action in actions:
        row, relation = _action_basic_features(context, action)
        rows.append(row)
        relations.append(relation)
    count = len(actions)
    matrix = (
        np.stack(rows, axis=0)
        if rows
        else np.zeros((0, LOCAL_ACTION_DIM), dtype=np.float32)
    )
    source_edges: List[int] = []
    target_edges: List[int] = []
    edge_rows: List[np.ndarray] = []
    for i in range(count):
        for j in range(count):
            if i == j:
                continue
            rel = relations[i]
            other = relations[j]
            same_scope = (
                (rel["program_id"] and rel["program_id"] == other["program_id"])
                or (rel["component_id"] and rel["component_id"] == other["component_id"])
                or (rel["slot_id"] and rel["slot_id"] == other["slot_id"])
                or (rel["target_id"] and rel["target_id"] == other["target_id"])
            )
            spatial = False
            if rel.get("exit_xy") is not None and other.get("entry_xy") is not None:
                distance = math.hypot(
                    other["entry_xy"][0] - rel["exit_xy"][0],
                    other["entry_xy"][1] - rel["exit_xy"][1],
                )
                spatial = distance <= max_distance_hint
            if not (same_scope or spatial):
                continue
            features = _relation_features(rel, other, max_distance_hint)
            if (
                features[0] == 0.0
                and features[1] == 0.0
                and features[2] == 0.0
                and features[3] == 0.0
                and features[5] == 0.0
            ):
                continue
            source_edges.append(i)
            target_edges.append(j)
            edge_rows.append(features)
    edges = (
        np.asarray([source_edges, target_edges], dtype=np.int64).reshape(2, -1)
        if source_edges
        else np.zeros((2, 0), dtype=np.int64)
    )
    edge_features = (
        np.stack(edge_rows, axis=0)
        if edge_rows
        else np.zeros((0, LOCAL_RELATION_DIM), dtype=np.float32)
    )
    return matrix, edges, edge_features


def local_feature_dimensions() -> Dict[str, int]:
    return {
        "state_query": STATE_QUERY_DIM,
        "local_action": LOCAL_ACTION_DIM,
        "local_relation": LOCAL_RELATION_DIM,
        "local_motion_embed": LOCAL_MOTION_EMBED_DIM,
    }
