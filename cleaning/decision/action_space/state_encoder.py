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
* **per-action local facts** -- for each candidate action, the complete
  discrete choice that defines it (organisation kind / decomposition parts /
  merge target set and adjacency facts, every discrete geometry field of the
  chosen primitive, and the real plan facts returned by the geometry probe:
  entry/exit pose, heading, sweep length, turns, coverage increment and
  duplicate coverage) plus its relation edges (same program/component/slot,
  same pass adjacent fragment, real directed transition, endpoint distance and
  angle, footprint overlap, target adjacency).

None of this is cached across optimizer steps; the numbers are recomputed from
the context (which only advances through ``apply_action``).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ...contracts.geometry import coverage_mask, coverage_origin

STATE_QUERY_DIM = 24
LOCAL_RELATION_DIM = 8
LOCAL_MOTION_EMBED_DIM = 128

#: Named local-action columns.  Each discrete field has its own dedicated
#: column (or one-hot block); mutually exclusive values are never summed into a
#: single scalar.
_LOCAL_ACTION_NAMES: Tuple[str, ...] = (
    # -- action kind (5) --
    "kind_organization",
    "kind_primitive",
    "kind_geometry",
    "kind_next_unit",
    "kind_finish",
    # -- primitive family (3) --
    "primitive_area",
    "primitive_contour",
    "primitive_branch",
    # -- organisation choice (7) --
    "organization_whole",
    "organization_decomposition",
    "organization_merge",
    "decomposition_contour_residual",
    "decomposition_split_by_constriction",
    "decomposition_split_by_concavity",
    "decomposition_part_count_norm",
    # -- source target set / merge facts (5) --
    "source_target_count_norm",
    "merge_gap_norm",
    "merge_min_pair_gap_norm",
    "merge_max_pair_gap_norm",
    "merge_adjacency_pair_count_norm",
    # -- area discrete parameters (8) --
    "area_axis_sin",
    "area_axis_cos",
    "area_start_side_high",
    "area_travel_direction_reverse",
    "area_strip_order_serpentine",
    "area_strip_order_boustrophedon",
    "area_strip_order_longest_first",
    "area_axis_key_index_norm",
    # -- contour discrete parameters (6) --
    "contour_start_index_norm",
    "contour_orientation_as_found",
    "contour_orientation_ccw",
    "contour_orientation_cw",
    "contour_start_vertex_offset_norm",
    "contour_loop_order_smallest_first",
    # -- branch discrete parameters (5) --
    "branch_start_index_norm",
    "branch_order_direction_reverse",
    "branch_order_direction_forward",
    "branch_start_end_tail",
    "branch_start_end_head",
    # -- real plan geometry facts from the probe (15) --
    "plan_entry_x_norm",
    "plan_entry_y_norm",
    "plan_entry_heading_sin",
    "plan_entry_heading_cos",
    "plan_exit_x_norm",
    "plan_exit_y_norm",
    "plan_exit_heading_sin",
    "plan_exit_heading_cos",
    "plan_sweep_length_norm",
    "plan_turn_count_log",
    "plan_transfer_length_norm",
    "plan_coverage_increment",
    "plan_duplicate_coverage",
    "plan_coverage_fraction",
    "plan_has_geometry",
)
_LOCAL_ACTION_INDEX: Dict[str, int] = {
    name: index for index, name in enumerate(_LOCAL_ACTION_NAMES)
}
LOCAL_ACTION_DIM = len(_LOCAL_ACTION_NAMES)
LOCAL_ACTION_FEATURE_NAMES: Tuple[str, ...] = _LOCAL_ACTION_NAMES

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

assert len(_STATE_QUERY_NAMES) == STATE_QUERY_DIM
assert len(_LOCAL_RELATION_NAMES) == LOCAL_RELATION_DIM
assert len(_LOCAL_ACTION_NAMES) == LOCAL_ACTION_DIM

_AXIS_KEY_ORDER = (
    "pca_long",
    "pca_long_pos30",
    "pca_long_neg30",
    "pca_short",
    "pca_short_pos30",
    "pca_short_neg30",
)


def _norm(value: float, scale: float) -> float:
    if scale <= 0.0:
        return 0.0
    return float(max(-1.0, min(1.0, float(value) / float(scale))))


def _heading_sin_cos(heading: Optional[float]) -> Tuple[float, float]:
    if heading is None:
        return 0.0, 0.0
    return float(math.sin(heading)), float(math.cos(heading))


def _log_norm(value: float, scale: float) -> float:
    return float(math.log1p(max(0.0, float(value))) / math.log1p(max(1.0, float(scale))))


def _set(row: np.ndarray, name: str, value: float) -> None:
    row[_LOCAL_ACTION_INDEX[name]] = float(value)


def _action_row() -> np.ndarray:
    return np.zeros((LOCAL_ACTION_DIM,), dtype=np.float32)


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


def _node_coverage_effects(context, node, geometry: Optional[Dict[str, Any]] = None):
    """Coverage increment / duplicate for one footprint against its targets."""

    footprint = node.coverage_geometry if geometry is None else geometry
    if not isinstance(footprint, dict) or "mask" not in footprint:
        return 0.0, 0.0
    target_ids = list(getattr(node, "coverage_target_ids", ()) or ())
    if not target_ids:
        target_ids = [str(node.target_id)]
    total_required = 0
    total_increment = 0
    total_overlap = 0
    for target_id in target_ids:
        requirement = context.requirements.get(str(target_id))
        if requirement is None:
            continue
        total_required += int(requirement["mask"].sum())
        covered_now = context.covered_union_for(str(target_id))
        mask = coverage_mask(footprint)
        origin = coverage_origin(footprint)
        ref_origin = requirement["origin_xy"]
        dx = origin[0] - ref_origin[0]
        dy = origin[1] - ref_origin[1]
        h, w = covered_now.shape
        y1, y2 = max(0, dy), min(h, dy + mask.shape[0])
        x1, x2 = max(0, dx), min(w, dx + mask.shape[1])
        if y2 > y1 and x2 > x1:
            piece = mask[
                y1 - dy : y1 - dy + (y2 - y1),
                x1 - dx : x1 - dx + (x2 - x1),
            ]
            inside = requirement["mask"][y1:y2, x1:x2]
            now = covered_now[y1:y2, x1:x2]
            new_pixels = np.logical_and(piece, np.logical_not(now))
            overlap_pixels = np.logical_and(piece, now)
            total_increment += int(np.logical_and(new_pixels, inside).sum())
            total_overlap += int(np.logical_and(overlap_pixels, inside).sum())
    denominator = float(max(1, total_required))
    return (
        min(1.0, float(total_increment) / denominator),
        min(1.0, float(total_overlap) / denominator),
    )


def _plan_entry_exit(plan) -> Tuple[Optional[Any], Optional[Any]]:
    if plan is None:
        return None, None
    units = list(getattr(plan, "motion_units", ()) or ())
    if not units:
        return None, None
    forward = sorted(
        (unit for unit in units if str(getattr(unit, "variant_id", "")) == "forward"),
        key=lambda unit: int(
            dict(getattr(unit, "raw_descriptors", {}) or {}).get("pass_index", 0)
        ),
    )
    ordered = forward if forward else units
    return (
        getattr(ordered[0], "entry_pose", None),
        getattr(ordered[-1], "exit_pose", None),
    )


def _encode_organization(row: np.ndarray, context, payload) -> None:
    organization = str(getattr(payload, "organization", "") or getattr(payload, "value", ""))
    if not organization:
        organization = "whole"
    if organization == "whole":
        _set(row, "organization_whole", 1.0)
    elif organization == "decomposition":
        _set(row, "organization_decomposition", 1.0)
    elif organization == "merge":
        _set(row, "organization_merge", 1.0)
    source_targets: Tuple[str, ...] = tuple(
        str(item) for item in (getattr(payload, "source_target_ids", ()) or ())
    )
    target_id = str(getattr(payload, "target_id", ""))
    if organization == "merge":
        merge_id = str(getattr(payload, "merge_id", ""))
        merge = next(
            (item for item in context.domain.merges if item.merge_id == merge_id), None
        )
        if merge is not None:
            source_targets = tuple(str(item) for item in merge.target_ids)
            tool_diameter = max(
                1.0, 2.0 * float(getattr(context.tool_profile, "radius_px", 1.0))
            )
            _set(row, "merge_gap_norm", _norm(float(merge.gap_px), tool_diameter))
            pair_gaps = [float(pair[2]) for pair in merge.adjacency_pairs]
            if pair_gaps:
                _set(row, "merge_min_pair_gap_norm", _norm(min(pair_gaps), tool_diameter))
                _set(row, "merge_max_pair_gap_norm", _norm(max(pair_gaps), tool_diameter))
            _set(row, "merge_adjacency_pair_count_norm", _norm(len(pair_gaps), 8.0))
    elif organization == "decomposition":
        decomposition_id = str(getattr(payload, "decomposition_id", ""))
        target = context.domain.targets.get(target_id)
        if target is not None:
            record = next(
                (
                    item
                    for item in target.decompositions
                    if str(item.get("decomposition_id")) == decomposition_id
                ),
                None,
            )
            if record is not None:
                mode = str(record.get("mode", decomposition_id))
                parts = list(record.get("parts", ()) or ())
                _set(row, "decomposition_part_count_norm", _norm(len(parts), 8.0))
                if decomposition_id == "contour_residual" or mode == "contour_residual":
                    _set(row, "decomposition_contour_residual", 1.0)
                elif mode == "split_by_constriction":
                    _set(row, "decomposition_split_by_constriction", 1.0)
                elif mode == "split_by_concavity":
                    _set(row, "decomposition_split_by_concavity", 1.0)
        source_targets = (target_id,) if target_id else source_targets
    elif target_id:
        source_targets = (target_id,)
    _set(row, "source_target_count_norm", _norm(len(source_targets), 8.0))


def _encode_geometry_parameters(row: np.ndarray, primitive: str, parameters: Dict[str, Any]) -> None:
    params = dict(parameters or {})
    if primitive == "area":
        axis_deg = params.get("sweep_axis_deg")
        if axis_deg is not None:
            radians = math.radians(float(axis_deg))
            _set(row, "area_axis_sin", math.sin(radians))
            _set(row, "area_axis_cos", math.cos(radians))
        _set(row, "area_start_side_high", 1.0 if str(params.get("start_side", "low")) == "high" else 0.0)
        _set(
            row,
            "area_travel_direction_reverse",
            1.0 if str(params.get("travel_direction", "forward")) == "reverse" else 0.0,
        )
        strip_order = str(params.get("strip_order", "serpentine"))
        _set(row, "area_strip_order_serpentine", 1.0 if strip_order == "serpentine" else 0.0)
        _set(row, "area_strip_order_boustrophedon", 1.0 if strip_order == "boustrophedon" else 0.0)
        _set(row, "area_strip_order_longest_first", 1.0 if strip_order == "longest_first" else 0.0)
        key = str(params.get("sweep_axis_key", ""))
        if key in _AXIS_KEY_ORDER:
            _set(row, "area_axis_key_index_norm", float(_AXIS_KEY_ORDER.index(key)) / float(len(_AXIS_KEY_ORDER) - 1))
        elif key:
            _set(row, "area_axis_key_index_norm", 1.0)
    elif primitive == "contour":
        _set(
            row,
            "contour_start_index_norm",
            _log_norm(float(params.get("start_contour_index", 0) or 0), 8.0),
        )
        orientation = str(params.get("orientation", "as_found"))
        _set(row, "contour_orientation_as_found", 1.0 if orientation == "as_found" else 0.0)
        _set(row, "contour_orientation_ccw", 1.0 if orientation == "ccw" else 0.0)
        _set(row, "contour_orientation_cw", 1.0 if orientation == "cw" else 0.0)
        _set(
            row,
            "contour_start_vertex_offset_norm",
            _log_norm(float(params.get("start_vertex_offset", 0) or 0), 512.0),
        )
        _set(
            row,
            "contour_loop_order_smallest_first",
            1.0 if str(params.get("loop_order", "largest_first")) == "smallest_first" else 0.0,
        )
    elif primitive == "branch":
        _set(
            row,
            "branch_start_index_norm",
            _log_norm(float(params.get("start_branch_index", 0) or 0), 8.0),
        )
        direction = str(params.get("order_direction", "forward"))
        _set(row, "branch_order_direction_forward", 1.0 if direction == "forward" else 0.0)
        _set(row, "branch_order_direction_reverse", 1.0 if direction == "reverse" else 0.0)
        end = str(params.get("start_end", "head"))
        _set(row, "branch_start_end_head", 1.0 if end == "head" else 0.0)
        _set(row, "branch_start_end_tail", 1.0 if end == "tail" else 0.0)


def _encode_plan_facts(
    context,
    row: np.ndarray,
    plan,
    *,
    coverage_geometry_record: Optional[Dict[str, Any]] = None,
    coverage_target_ids: Sequence[str] = (),
) -> None:
    if plan is None:
        return
    _set(row, "plan_has_geometry", 1.0)
    descriptors = dict(getattr(plan, "raw_descriptors", {}) or {})
    entry_pose, exit_pose = _plan_entry_exit(plan)
    if entry_pose is not None:
        _set(row, "plan_entry_x_norm", _norm(float(entry_pose.x), 4096.0))
        _set(row, "plan_entry_y_norm", _norm(float(entry_pose.y), 4096.0))
        h_sin, h_cos = _heading_sin_cos(entry_pose.heading_rad)
        _set(row, "plan_entry_heading_sin", h_sin)
        _set(row, "plan_entry_heading_cos", h_cos)
    if exit_pose is not None:
        _set(row, "plan_exit_x_norm", _norm(float(exit_pose.x), 4096.0))
        _set(row, "plan_exit_y_norm", _norm(float(exit_pose.y), 4096.0))
        h_sin, h_cos = _heading_sin_cos(exit_pose.heading_rad)
        _set(row, "plan_exit_heading_sin", h_sin)
        _set(row, "plan_exit_heading_cos", h_cos)
    _set(
        row,
        "plan_sweep_length_norm",
        _norm(float(descriptors.get("sweep_length_px", 0.0) or 0.0), 2000.0),
    )
    _set(
        row,
        "plan_turn_count_log",
        math.log1p(max(0, int(descriptors.get("turn_count", 0) or 0))) / math.log1p(64.0),
    )
    _set(
        row,
        "plan_transfer_length_norm",
        _norm(float(descriptors.get("transfer_length_px", 0.0) or 0.0), 2000.0),
    )
    footprint = coverage_geometry_record
    if footprint is None:
        footprint = getattr(plan, "coverage_geometry", None)
    if isinstance(footprint, dict) and "mask" in footprint:
        target_ids = list(coverage_target_ids) or []
        total_required = 0
        total_covered = 0
        # Coverage fraction of the plan footprint over its own requirement(s).
        for target_id in target_ids:
            requirement = context.requirements.get(str(target_id))
            if requirement is None:
                continue
            required = int(requirement["mask"].sum())
            total_required += required
            mask = coverage_mask(footprint)
            origin = coverage_origin(footprint)
            ref_origin = requirement["origin_xy"]
            dx = origin[0] - ref_origin[0]
            dy = origin[1] - ref_origin[1]
            h, w = requirement["mask"].shape
            y1, y2 = max(0, dy), min(h, dy + mask.shape[0])
            x1, x2 = max(0, dx), min(w, dx + mask.shape[1])
            if y2 > y1 and x2 > x1:
                piece = mask[y1 - dy : y1 - dy + (y2 - y1), x1 - dx : x1 - dx + (x2 - x1)]
                total_covered += int(np.logical_and(piece, requirement["mask"][y1:y2, x1:x2]).sum())
        if total_required > 0:
            _set(row, "plan_coverage_fraction", min(1.0, float(total_covered) / float(total_required)))


def _action_basic_features(context, action, *, position_scale: float = 1.0) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Per-action local facts plus a relation descriptor."""

    payload = action.payload
    kind = action.kind
    row = _action_row()
    if kind.value == "select_organization":
        _set(row, "kind_organization", 1.0)
    elif kind.value == "select_primitive":
        _set(row, "kind_primitive", 1.0)
    elif kind.value == "select_geometry":
        _set(row, "kind_geometry", 1.0)
    elif kind.value == "select_next_unit":
        _set(row, "kind_next_unit", 1.0)
    elif kind.value == "finish":
        _set(row, "kind_finish", 1.0)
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
                primitive = str(node.primitive_family)
                _set(row, f"primitive_{primitive}" if primitive in ("area", "contour", "branch") else "primitive_area", 1.0)
                # Parent component's discrete parameter record, when available.
                program = context.programs.get(str(slot.program_id))
                if program is not None:
                    component = next(
                        (
                            item
                            for item in program.components
                            if item.plan.plan_id == slot.plan_id
                        ),
                        None,
                    )
                    if component is not None:
                        _encode_geometry_parameters(row, primitive, dict(component.parameters))
                _set(row, "plan_has_geometry", 1.0)
                _set(row, "plan_sweep_length_norm", _norm(float(node.sweep_length_px), 2000.0))
                _set(
                    row,
                    "plan_turn_count_log",
                    math.log1p(max(0, int(node.local_turn_count))) / math.log1p(64.0),
                )
                increment, overlap = _node_coverage_effects(context, node)
                _set(row, "plan_coverage_increment", increment)
                _set(row, "plan_duplicate_coverage", overlap)
                # Backwards-compatible named coverage columns are the same facts.
                requirement = context.requirements.get(str(node.target_id))
                if requirement is not None:
                    _set(row, "plan_coverage_fraction", 0.0)
                if node.entry_pose is not None:
                    _set(row, "plan_entry_x_norm", _norm(float(node.entry_pose.x), 4096.0))
                    _set(row, "plan_entry_y_norm", _norm(float(node.entry_pose.y), 4096.0))
                    h_sin, h_cos = _heading_sin_cos(node.entry_pose.heading_rad)
                    _set(row, "plan_entry_heading_sin", h_sin)
                    _set(row, "plan_entry_heading_cos", h_cos)
                if node.exit_pose is not None:
                    _set(row, "plan_exit_x_norm", _norm(float(node.exit_pose.x), 4096.0))
                    _set(row, "plan_exit_y_norm", _norm(float(node.exit_pose.y), 4096.0))
                    h_sin, h_cos = _heading_sin_cos(node.exit_pose.heading_rad)
                    _set(row, "plan_exit_heading_sin", h_sin)
                    _set(row, "plan_exit_heading_cos", h_cos)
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
        _encode_organization(row, context, payload)
        relation["target_id"] = str(
            getattr(payload, "target_id", "") or getattr(payload, "merge_id", "")
        )
    elif kind.value == "select_primitive":
        draft = context.draft
        component = None if draft is None else draft.pending()
        if component is not None:
            relation["component_id"] = str(component.component_id)
            relation["program_id"] = str(draft.program_id())
            relation["target_id"] = str(component.target_id)
            primitive = str(payload.primitive)
            if primitive in ("area", "contour", "branch"):
                _set(row, f"primitive_{primitive}", 1.0)
    elif kind.value == "select_geometry":
        draft = context.draft
        component = None if draft is None else draft.pending()
        if component is not None:
            relation["component_id"] = str(component.component_id)
            relation["program_id"] = str(draft.program_id())
            relation["target_id"] = str(component.target_id)
            primitive = str(payload.primitive)
            if primitive in ("area", "contour", "branch"):
                _set(row, f"primitive_{primitive}", 1.0)
            parameters = dict(payload.parameters)
            _encode_geometry_parameters(row, primitive, parameters)
            probe = context.probe.probe(
                component.scope_key,
                component.target_id,
                primitive,
                parameters,
                target_ids=component.target_ids,
                decomposition=component.decomposition,
                part_id=component.part_id,
                region_override=component.region_override,
            )
            relation["footprint"] = probe.get("coverage")
            plan = probe.get("plan")
            if plan is not None:
                target_ids = list(component.target_ids) or [str(component.target_id)]
                _encode_plan_facts(
                    context,
                    row,
                    plan,
                    coverage_geometry_record=probe.get("coverage"),
                    coverage_target_ids=target_ids,
                )
                # Coverage increment / duplicate of the probed tight coverage.
                if isinstance(probe.get("coverage"), dict):
                    class _ProbeNode:
                        pass
                    proxy = _ProbeNode()
                    proxy.coverage_geometry = probe["coverage"]
                    proxy.coverage_target_ids = tuple(target_ids)
                    proxy.target_id = str(component.target_id)
                    increment, overlap = _node_coverage_effects(context, proxy)
                    _set(row, "plan_coverage_increment", increment)
                    _set(row, "plan_duplicate_coverage", overlap)
                plan_entry, plan_exit = _plan_entry_exit(plan)
                relation["entry_xy"] = (
                    (plan_entry.x, plan_entry.y) if plan_entry is not None else None
                )
                relation["exit_xy"] = (
                    (plan_exit.x, plan_exit.y) if plan_exit is not None else None
                )
                relation["heading"] = (
                    plan_entry.heading_rad if plan_entry is not None else None
                )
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
