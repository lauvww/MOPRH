"""Enumerate the legal actions of one rollout state.

Every legality predicate comes from :mod:`cleaning.decision.constraint_manager`
(the single business rule implementation).  This module only *enumerates* what
those predicates allow and assigns each action its stable choice id.  It never
duplicates an ownership, coverage or direction rule.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from ..constraint_manager import (
    finish_is_legal,
    legal_geometry_actions,
    legal_next_unit_actions,
    legal_organization_actions,
    legal_primitive_actions,
)
from .action_schema import (
    Action,
    ActionKind,
    ActionSpace,
    FinishSelection,
    GeometrySelection,
    NextUnitSelection,
    OrganizationSelection,
    PrimitiveSelection,
)

_KIND_ORDER = (
    ActionKind.SELECT_ORGANIZATION,
    ActionKind.SELECT_PRIMITIVE,
    ActionKind.SELECT_GEOMETRY,
    ActionKind.SELECT_NEXT_UNIT,
    ActionKind.FINISH,
)


def _organization_choice_id(organization: str, payload: Dict[str, Any]) -> str:
    if organization == "whole":
        return f"whole:{payload['target_id']}"
    if organization == "decomposition":
        return f"decomposition:{payload['target_id']}:{payload['decomposition_id']}"
    return f"merge:{payload['merge_id']}"


def _geometry_choice_id(component_id: str, primitive: str, parameters: Dict[str, Any]) -> str:
    import json

    canonical = json.dumps(parameters, sort_keys=True, separators=(",", ":"), default=str)
    return f"geometry:{component_id}:{primitive}:{canonical}"


def build_actions(context) -> List[Action]:
    """Every legal action at ``context`` in stable kind/target/choice order."""

    payloads: List[Any] = []
    for organization, payload in legal_organization_actions(context):
        target_id = str(payload.get("target_id", "")) or str(payload.get("merge_id", ""))
        payloads.append(
            OrganizationSelection(
                target_id=target_id,
                choice_id=_organization_choice_id(organization, payload),
                value=organization,
                organization=organization,
                source_target_ids=tuple(
                    payload.get("source_target_ids", ())
                    or ((payload["target_id"],) if payload.get("target_id") else ())
                ),
                decomposition_id=str(payload.get("decomposition_id", "")),
                merge_id=str(payload.get("merge_id", "")),
            )
        )
    for component_id, primitive in legal_primitive_actions(context):
        payloads.append(
            PrimitiveSelection(
                target_id=str(component_id),
                choice_id=f"primitive:{component_id}:{primitive}",
                value=primitive,
                component_id=str(component_id),
                primitive=str(primitive),
            )
        )
    for component_id, primitive, parameters in legal_geometry_actions(context):
        payloads.append(
            GeometrySelection(
                target_id=str(component_id),
                choice_id=_geometry_choice_id(component_id, primitive, parameters),
                value=str(primitive),
                component_id=str(component_id),
                primitive=str(primitive),
                parameters=dict(parameters),
            )
        )
    for slot_id, variant_id in legal_next_unit_actions(context):
        slot = context.slots[slot_id]
        node = slot.variants[variant_id]
        payloads.append(
            NextUnitSelection(
                target_id=str(node.target_id),
                choice_id=f"unit:{slot_id}:{variant_id}",
                value=str(variant_id),
                slot_id=str(slot_id),
                plan_id=str(slot.plan_id),
                geometry_unit_id=str(slot.geometry_unit_id),
                variant_id=str(variant_id),
                unit_id=str(node.unit_id),
            )
        )
    if finish_is_legal(context):
        payloads.append(FinishSelection(choice_id="finish", value="complete"))
    kind_rank = {kind: index for index, kind in enumerate(_KIND_ORDER)}
    ordered = sorted(
        payloads,
        key=lambda payload: (
            kind_rank[payload.kind],
            str(getattr(payload, "target_id", "")),
            str(payload.choice_id),
        ),
    )
    return [Action(index=index, payload=payload) for index, payload in enumerate(ordered)]


def build_action_space(context) -> ActionSpace:
    return ActionSpace(actions=tuple(build_actions(context)))
