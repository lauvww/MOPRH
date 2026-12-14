"""The only state transition of the joint motion rollout.

``apply_action(context, action)`` applies one legal action to a per-rollout
``PlanningContext``.  It is the only place that:

* claims target ownership from an organisation action;
* records primitive and parameter choices on the draft and, when the draft is
  complete, instantiates real ``MotionPlan`` objects through the deterministic
  geometry service and registers their mandatory slots;
* executes one generated slot with its chosen direction variant, updates the
  current pose, coverage and accumulated cost using the single cost model and
  the single transition model.

The action mask is produced by ``constraint_manager``; an illegal action raises
rather than being silently replaced.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ...contracts.pose import Pose, continues_motion_pass
from ..contracts.decision_problem import DecisionNode
from ..constraint_manager import (
    geometry_is_legal,
    organization_is_legal,
    primitive_is_legal,
    slot_variant_is_legal,
)
from ..cost_model import ExecutionCostModel
from ..planning_context import (
    DraftComponent,
    DraftOrganization,
    SlotState,
    slot_identifier,
)
from ..transition_model import (
    initial_transition_event_cost,
    transition_event_cost,
)


def _internal_cost(cost_model: ExecutionCostModel, descriptors: Dict[str, Any]) -> float:
    return float(
        cost_model.time_s(
            sweep_length_px=float(descriptors.get("sweep_length_px", 0.0)),
            transfer_length_px=0.0,
            turn_count=int(descriptors.get("turn_count", 0)),
            contact_switch_count=0,
        )
    )


def decision_node_from_unit(
    unit,
    cost_model: ExecutionCostModel,
    *,
    program_id: str = "",
    source_target_ids: Tuple[str, ...] = (),
) -> DecisionNode:
    """Map one real ``MotionUnit`` into a decision node for the final view."""

    descriptors = dict(getattr(unit, "raw_descriptors", {}) or {})
    internal = _internal_cost(cost_model, descriptors)
    node = DecisionNode(
        unit_id=unit.unit_id,
        target_id=unit.target_id,
        plan_id=unit.plan_id,
        primitive_type=unit.primitive_type,
        geometry=unit.geometry,
        entry_pose=unit.entry_pose,
        exit_pose=unit.exit_pose,
        execution_role=unit.execution_role,
        alternative_group_id=unit.alternative_group_id,
        variant_id=unit.variant_id,
        geometry_unit_id=unit.geometry_unit_id,
        coverage_geometry=unit.coverage_geometry,
        internal_cost_s=float(internal),
        geometry_valid=bool(unit.geometry_validity.valid),
        target_coverage_fraction=float(descriptors.get("target_coverage_fraction", 0.0)),
        plan_selectable=True,
        pass_id=str(descriptors.get("pass_id", "")),
        fragment_index=int(descriptors.get("fragment_index", 0)),
        motion_direction=unit.motion_direction,
        sweep_length_px=float(descriptors.get("sweep_length_px", 0.0)),
        local_turn_count=int(descriptors.get("turn_count", 0)),
        invalid_reasons=list(unit.geometry_validity.reasons),
        program_id=str(program_id),
        source_target_ids=tuple(str(item) for item in source_target_ids),
        coverage_target_ids=tuple(str(item) for item in source_target_ids),
    )
    return node


def _claim_ownership(context, draft: DraftOrganization) -> None:
    program_id = draft.program_id()
    for target_id in draft.target_ids:
        if target_id in context.owned_targets:
            raise ValueError(
                f"target {target_id!r} is already owned by {context.owned_targets[target_id]!r}"
            )
        context.owned_targets[target_id] = program_id


def _register_program(context, draft: DraftOrganization, geometry) -> None:
    program_id = geometry.program_id
    if program_id in context.programs:
        raise ValueError(f"program {program_id!r} was committed twice")
    context.programs[program_id] = geometry
    for component in geometry.components:
        plan = component.plan
        for geometry_unit_id in plan.geometry_unit_ids:
            slot_id = slot_identifier(plan.plan_id, geometry_unit_id)
            variants: Dict[str, Any] = {}
            for unit in plan.motion_units:
                if unit.geometry_unit_id != geometry_unit_id:
                    continue
                variants[str(unit.variant_id)] = decision_node_from_unit(
                    unit,
                    context.cost_model,
                    program_id=program_id,
                    source_target_ids=tuple(component.target_ids),
                )
            context.slots[slot_id] = SlotState(
                slot_id=slot_id,
                plan_id=plan.plan_id,
                geometry_unit_id=geometry_unit_id,
                program_id=program_id,
                target_ids=tuple(component.target_ids),
                variants=variants,
            )
            context.slot_order.append(slot_id)


def _commit_draft(context) -> None:
    draft = context.draft
    if draft is None or not draft.complete:
        return
    from ...primitives.parametric.program import instantiate_program
    from ..contracts.motion_program import ComponentSpec, ProgramSpec

    components = []
    for component in draft.components:
        components.append(
            ComponentSpec(
                component_id=component.component_id,
                organization=component.organization,
                target_ids=component.target_ids,
                primitive=component.primitive,
                parameters=dict(component.parameters or {}),
                decomposition=component.decomposition,
                part_id=component.part_id,
            )
        )
    spec = ProgramSpec(
        program_id=draft.program_id(),
        organization=draft.organization,
        source_target_ids=tuple(draft.target_ids),
        decomposition=draft.decomposition or None,
        components=tuple(components),
    )
    geometry = instantiate_program(spec, context.domain, context.tool_profile)
    _register_program(context, draft, geometry)
    context.executed_actions.append(
        {
            "kind": "commit_program",
            "program_id": geometry.program_id,
            "organization": geometry.organization,
            "source_target_ids": list(geometry.source_target_ids),
            "component_ids": [component.component_id for component in geometry.components],
        }
    )
    context.draft = None


def _apply_organization(context, action) -> None:
    payload = action.payload
    organization = str(getattr(payload, "organization", "whole"))
    if not organization_is_legal(
        context,
        organization,
        target_id=getattr(payload, "target_id", ""),
        decomposition_id=getattr(payload, "decomposition_id", ""),
        merge_id=getattr(payload, "merge_id", ""),
    ):
        raise ValueError(f"illegal organization action: {payload.as_dict()}")
    from ..planning_context import draft_from_organization

    draft = draft_from_organization(
        context,
        organization,
        {
            "target_id": getattr(payload, "target_id", ""),
            "decomposition_id": getattr(payload, "decomposition_id", ""),
            "merge_id": getattr(payload, "merge_id", ""),
        },
    )
    _claim_ownership(context, draft)
    context.draft = draft


def _apply_primitive(context, action) -> None:
    draft = context.draft
    if draft is None:
        raise ValueError("SELECT_PRIMITIVE requires an active draft")
    component = draft.pending()
    if component is None:
        raise ValueError("SELECT_PRIMITIVE has no pending component")
    payload = action.payload
    if str(getattr(payload, "component_id", "")) != component.component_id:
        raise ValueError("SELECT_PRIMITIVE references a non-pending component")
    primitive = str(getattr(payload, "primitive", ""))
    if not primitive_is_legal(context, component, primitive):
        raise ValueError(f"illegal primitive {primitive!r} for component {component.component_id}")
    component.primitive = primitive


def _apply_geometry(context, action) -> None:
    draft = context.draft
    if draft is None:
        raise ValueError("SELECT_GEOMETRY requires an active draft")
    component = draft.pending()
    if component is None:
        raise ValueError("SELECT_GEOMETRY has no pending component")
    payload = action.payload
    if str(getattr(payload, "component_id", "")) != component.component_id:
        raise ValueError("SELECT_GEOMETRY references a non-pending component")
    parameters = dict(getattr(payload, "parameters", {}) or {})
    if not geometry_is_legal(context, component, parameters):
        raise ValueError(
            f"illegal geometry record for component {component.component_id}: {parameters}"
        )
    probe = context.probe.probe(
        component.scope_key,
        component.target_id,
        component.primitive,
        parameters,
        target_ids=component.target_ids,
        decomposition=component.decomposition,
        part_id=component.part_id,
        region_override=component.region_override,
    )
    if not probe["feasible"]:
        raise ValueError(
            f"geometry probe refused component {component.component_id}: {probe['reason']}"
        )
    component.parameters = parameters
    component.coverage = probe["coverage"]
    if draft.decomposition == "contour_residual" and component.part_id == "contour":
        _derive_residual_region(context, draft, component)
    if draft.complete:
        _commit_draft(context)


def _derive_residual_region(context, draft, contour_component) -> None:
    """Derive the residual interior region from the contour's real footprint."""

    from ...primitives.parametric.program import remainder_after_coverage

    residual = next(
        (item for item in draft.components if item.part_id == "residual"), None
    )
    if residual is None:
        return
    region = context.domain.region_for(contour_component.target_id)
    remainder = remainder_after_coverage(
        np.asarray(region["mask"], dtype=bool),
        tuple(region["origin_xy"]),
        contour_component.coverage,
    )
    if remainder is None:
        draft.components = [item for item in draft.components if item.part_id != "residual"]
        return
    residual.region_override = remainder


def _apply_next_unit(context, action) -> None:
    payload = action.payload
    slot_id = str(getattr(payload, "slot_id", ""))
    variant_id = str(getattr(payload, "variant_id", ""))
    slot = context.slots.get(slot_id)
    if slot is None:
        raise ValueError(f"unknown slot {slot_id!r}")
    if not slot_variant_is_legal(context, slot, variant_id):
        raise ValueError(f"illegal next unit {slot_id!r}/{variant_id!r}")
    node = slot.variant_node(variant_id)
    if context.current_node is None:
        addition = initial_transition_event_cost(
            context.initial_pose, node.entry_pose, context.cost_model
        )
    else:
        current_node = context.current_node
        continuous = continues_motion_pass(
            current_node.fragment_key,
            node.fragment_key,
            current_node.exit_pose,
            node.entry_pose,
        )
        addition = transition_event_cost(
            current_node.exit_pose, node.entry_pose, context.cost_model, continuous=continuous
        )
    context.cost_s = float(context.cost_s + float(node.internal_cost_s) + float(addition))
    slot.executed_variant = variant_id
    context.executed_unit_ids.append(node.unit_id)
    context.executed_actions.append(
        {
            "kind": "select_next_unit",
            "slot_id": slot_id,
            "plan_id": slot.plan_id,
            "geometry_unit_id": slot.geometry_unit_id,
            "variant_id": variant_id,
            "unit_id": node.unit_id,
            "step_cost_s": float(float(node.internal_cost_s) + float(addition)),
        }
    )
    context.current_pose = node.exit_pose
    context.current_fragment_key = node.fragment_key
    context.current_unit_id = node.unit_id
    context.current_node = node
    context.invalidate_coverage_cache()


def apply_action(context, action):
    """Apply one legal action; returns the same context (mutated in place)."""

    kind = action.kind
    context.executed_actions.append(
        {"kind": "action", "payload": action.payload.as_dict()}
    )
    if kind.value == "select_organization":
        _apply_organization(context, action)
    elif kind.value == "select_primitive":
        _apply_primitive(context, action)
    elif kind.value == "select_geometry":
        _apply_geometry(context, action)
    elif kind.value == "select_next_unit":
        _apply_next_unit(context, action)
    elif kind.value == "finish":
        if not context.is_complete():
            raise ValueError("FINISH applied before the rollout is complete")
    else:  # pragma: no cover - guarded by the schema enum
        raise ValueError(f"unknown action kind {kind!r}")
    return context
