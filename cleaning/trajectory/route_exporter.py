"""Trajectory JSON export (``cleaning-trajectory/1.0``).

The exporter only serializes what the decision selected. It reads the
``DecisionResult`` for order and the ``CandidateTaskSet`` for geometry, and it
must not re-select, reorder, re-cost or mutate either input.

Hard invariants enforced here, not just by convention:

* every route is a hop of ``execution_order``, in that order;
* route geometry is deep-copied out of the contract, never shared;
* the assembled payloads equal the contract geometry byte for byte (checked by
  the test suite with serialized equality, not object identity);
* every number is finite JSON (``allow_nan=False`` on write).

The export switches and the schema version come from ``configs/trajectory.yaml``
through ``load_trajectory_settings``. Keeping them there means a declared export
option that nothing reads cannot exist: either the exporter honours it or the
config entry is absent.
"""

from __future__ import annotations

from .action_sequence import expand_routes
from .route_assembler import assemble_initial_leg, assemble_routes, assemble_transitions


def _action_payload(sequence) -> dict:
    return {
        "instance_id": sequence.instance_id,
        "primitive_type": sequence.primitive_type,
        "actions": [
            {
                "kind": action.kind,
                "length_px": float(action.length_px),
                "count": int(action.count),
                "start_xy": list(action.start_xy) if action.start_xy else None,
                "end_xy": list(action.end_xy) if action.end_xy else None,
                "angle_deg": float(action.angle_deg),
            }
            for action in sequence.actions
        ],
        "components": sequence.components(),
    }


_DECISION_RECORD_VERSION = "cleaning-decision-record/1.0"


def _decision_record(decision_result) -> dict:
    """JSON-safe serialisation of the joint decision (no live objects)."""

    programs = []
    for program in list(getattr(decision_result, "motion_programs", ()) or ()):
        if hasattr(program, "as_dict"):
            programs.append(program.as_dict())
        elif isinstance(program, dict):
            programs.append(dict(program))
        else:
            raise TypeError(
                f"motion_programs entries must be pure data or expose as_dict(), got "
                f"{type(program).__name__}"
            )
    record = {
        "schema_version": _DECISION_RECORD_VERSION,
        "motion_programs": programs,
        "geometry_parameters": {
            str(key): dict(value)
            for key, value in dict(getattr(decision_result, "geometry_parameters", {}) or {}).items()
        },
        "generated_geometry_reference": {
            str(key): dict(value)
            for key, value in dict(
                getattr(decision_result, "generated_geometry_reference", {}) or {}
            ).items()
        },
        "selected_decompositions": dict(
            getattr(decision_result, "selected_decompositions", {}) or {}
        ),
        "merged_target_groups": [
            [str(item) for item in group]
            for group in list(getattr(decision_result, "merged_target_groups", []) or [])
        ],
        "action_sequence_audit": [
            dict(item) for item in list(getattr(decision_result, "action_sequence_audit", []) or [])
        ],
        "executed_slots": [str(item) for item in list(getattr(decision_result, "executed_slots", []) or [])],
    }
    return record


def export_trajectory(
    task_set,
    decision_result,
    *,
    initial_pose=None,
    cost_model=None,
    settings=None,
) -> dict:
    """Assemble the selected route and serialize it. Selection is read-only."""

    from ..configuration import load_trajectory_settings

    export = load_trajectory_settings() if settings is None else settings
    export = export.get("trajectory", {})

    routes = assemble_routes(task_set, decision_result)
    payload = {
        "schema_version": str(export.get("schema_version")),
        "task_id": task_set.task_id,
        "coordinate_frame": task_set.coordinate_frame,
        "coordinate_unit": task_set.coordinate_unit,
        "decision_model": decision_result.model_id,
        "selected_plan_ids": list(decision_result.selected_plan_ids),
        "selected_unit_ids": list(decision_result.selected_unit_ids),
        "execution_order": list(decision_result.execution_order),
        "initial_leg": (
            assemble_initial_leg(task_set, decision_result, initial_pose)
            if bool(export.get("include_initial_leg", True))
            else None
        ),
        "routes": routes,
        "transitions": assemble_transitions(task_set, decision_result),
        "decision": {
            "legal": decision_result.legal,
            "failure_reasons": list(decision_result.failure_reasons),
            "coverage_status": dict(decision_result.coverage_status),
            "cost_breakdown": dict(decision_result.cost_breakdown),
            "metadata": dict(decision_result.metadata),
        },
    }
    # Joint decision record (pure data only): program specs, geometry
    # parameters, references, organisation choices and the action audit.
    payload["decision_record"] = _decision_record(decision_result)
    if bool(export.get("include_action_sequences", True)):
        # The expansion reads its two measurement constants from the same
        # calibration the representation used: the tool radius is the turn
        # horizon, and the turn threshold is the config's payable heading
        # change. Neither is defaulted here, so the exported sequence cannot
        # silently be measured on a different scale than the decision that
        # selected it.
        turn_run_px = float(task_set.tool_profile["effective_coverage_diameter_px"]) / 2.0
        if cost_model is not None:
            turn_angle_deg = float(cost_model.turn_threshold_deg)
        else:
            from ..configuration import load_turn_threshold_degrees

            turn_angle_deg = load_turn_threshold_degrees()
        sequences = expand_routes(
            routes, turn_run_px=turn_run_px, turn_angle_deg=turn_angle_deg,
            initial_pose=initial_pose,
        )
        payload["action_sequences"] = [_action_payload(sequence) for sequence in sequences]
        if cost_model is not None:
            payload["action_sequence_time_s"] = float(
                sum(sequence.time_s(cost_model) for sequence in sequences)
            )
    else:
        payload["action_sequences"] = []
    return payload
