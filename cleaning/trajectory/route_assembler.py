from __future__ import annotations

from copy import deepcopy

from ..contracts.pose import Pose


def _pose_record(pose):
    if pose is None:
        return None
    if not isinstance(pose, Pose):
        raise ValueError("route assembly expects Pose or None")
    return {"x": pose.x, "y": pose.y, "heading_rad": pose.heading_rad}


def _unit_index(decision_result):
    """Index real units from the decision's generated plans (never re-derive)."""

    index = {}
    generated = getattr(decision_result, "generated_plans", None) or {}
    for program in generated.values():
        for component in program.components:
            for unit in component.plan.motion_units:
                if unit.unit_id in index:
                    raise ValueError(
                        f"generated plans repeat unit_id {unit.unit_id!r}"
                    )
                index[unit.unit_id] = unit
    return index


def assemble_routes(task_set, decision_result):
    """Read the selected units in result order; never creates or edits a choice.

    Units come from the decision's ``generated_plans`` (the real instantiated
    geometry), never re-derived.  ``task_set`` is kept only for the exported
    frame metadata.

    The unit geometry is deep-copied so the exporter cannot mutate the contract
    in place, and no field is recomputed: a route is exactly what was selected.
    """

    order = list(decision_result.execution_order)
    selected = list(decision_result.selected_unit_ids)
    if len(order) != len(selected) or set(order) != set(selected):
        raise ValueError("route assembly requires execution_order to cover selected units exactly")
    units = _unit_index(decision_result)
    routes = []
    for sequence_index, unit_id in enumerate(order):
        if unit_id not in units:
            raise ValueError(f"DecisionResult refers to unknown unit_id {unit_id!r}")
        unit = units[unit_id]
        geometry = deepcopy(unit.geometry)
        lines = geometry.get("path_polylines", [])
        routes.append(
            {
                "route_id": f"route:{sequence_index:04d}",
                "unit_id": unit.unit_id,
                "plan_id": unit.plan_id,
                "target_id": unit.target_id,
                "primitive_type": unit.primitive_type,
                "variant_id": unit.variant_id,
                "motion_direction": unit.motion_direction,
                "geometry": geometry,
                "raw_descriptors": deepcopy(unit.raw_descriptors),
                "fragment_key": list(unit.fragment_key),
                "planned_sweep_segments": [
                    {"action_points_xy": deepcopy(line)} for line in lines
                ],
                "entry_pose": _pose_record(unit.entry_pose),
                "exit_pose": _pose_record(unit.exit_pose),
                "coverage_geometry": {
                    "kind": unit.coverage_geometry.get("kind"),
                    "origin_xy": list(unit.coverage_geometry.get("origin_xy", [0, 0])),
                    "covered_pixels": int(unit.coverage_geometry["mask"].sum()),
                }
                if isinstance(unit.coverage_geometry, dict) and "mask" in unit.coverage_geometry
                else None,
            }
        )
    return routes


def assemble_transitions(task_set, decision_result):
    """Describe the selected visit-to-visit connections without replanning them."""

    units = _unit_index(decision_result)
    transitions = []
    for source_id, target_id in zip(
        decision_result.execution_order, decision_result.execution_order[1:]
    ):
        if source_id not in units or target_id not in units:
            raise ValueError(
                f"DecisionResult refers to unknown transition unit: {source_id!r}, {target_id!r}"
            )
        source, target = units[source_id], units[target_id]
        transitions.append(
            {
                "from_unit_id": source_id,
                "to_unit_id": target_id,
                "start_pose": _pose_record(source.exit_pose),
                "end_pose": _pose_record(target.entry_pose),
                "path_status": "straight_line_geometric_lower_bound_not_collision_checked",
            }
        )
    return transitions


def assemble_initial_leg(task_set, decision_result, initial_pose=None):
    """The open path's start: from the given initial pose to the first unit."""

    if initial_pose is None or not decision_result.execution_order:
        return None
    units = _unit_index(decision_result)
    first_id = decision_result.execution_order[0]
    if first_id not in units:
        raise ValueError(f"DecisionResult refers to unknown unit_id {first_id!r}")
    return {
        "start_pose": _pose_record(initial_pose) if isinstance(initial_pose, Pose) else initial_pose,
        "end_pose": _pose_record(units[first_id].entry_pose),
        "first_unit_id": first_id,
        "path_status": "straight_line_geometric_lower_bound_not_collision_checked",
    }
