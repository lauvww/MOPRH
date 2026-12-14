"""Five-kind action vocabulary of the single joint motion policy.

The same policy decides, in one rollout:

1. ``SELECT_ORGANIZATION`` -- claim an unowned target whole, one of its
   decompositions, or an adjacent target group as one merged organisation;
2. ``SELECT_PRIMITIVE`` -- choose area / contour / branch for the draft's
   current component (different parts can use different primitives);
3. ``SELECT_GEOMETRY`` -- choose one complete discrete parameter record for the
   component's chosen primitive;
4. ``SELECT_NEXT_UNIT`` -- choose one generated, unexecuted slot together with
   its forward/reverse direction variant (one action token);
5. ``FINISH`` -- end when every target is owned and every mandatory slot ran.

Once every draft component has primitive + parameters selected, the program is
instantiated and committed automatically; that commit is not a random action.
A legal action that is the only candidate is executed with log-probability 0
and zero entropy (the policy's choice is deterministic there).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class ActionKind(str, Enum):
    SELECT_ORGANIZATION = "select_organization"
    SELECT_PRIMITIVE = "select_primitive"
    SELECT_GEOMETRY = "select_geometry"
    SELECT_NEXT_UNIT = "select_next_unit"
    FINISH = "finish"


ACTION_KIND_ORDER: Tuple[str, ...] = tuple(kind.value for kind in ActionKind)
ACTION_KIND_INDEX: Dict[str, int] = {
    name: index for index, name in enumerate(ACTION_KIND_ORDER)
}
NUM_ACTION_KINDS = len(ACTION_KIND_ORDER)


def action_kind_index(kind: ActionKind | str) -> int:
    value = kind.value if isinstance(kind, ActionKind) else str(kind)
    try:
        return ACTION_KIND_INDEX[value]
    except KeyError as exc:  # pragma: no cover - guarded by the enum
        raise ValueError(f"unknown action kind {value!r}") from exc


@dataclass(frozen=True)
class ActionPayload:
    """A kind plus the stable identifiers that name the choice."""

    kind: ActionKind
    #: Stable target/scope identifier the choice applies to.
    target_id: str = ""
    #: Stable identifier of a choice within its kind (never a list index).
    choice_id: str = ""
    value: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind.value,
            "target_id": str(self.target_id),
            "choice_id": str(self.choice_id),
            "value": str(self.value),
        }


@dataclass(frozen=True)
class OrganizationSelection(ActionPayload):
    """``SELECT_ORGANIZATION``: whole target, one decomposition, or merge."""

    kind: ActionKind = ActionKind.SELECT_ORGANIZATION
    organization: str = "whole"
    source_target_ids: Tuple[str, ...] = ()
    decomposition_id: str = ""
    merge_id: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            **super().as_dict(),
            "organization": str(self.organization),
            "source_target_ids": list(self.source_target_ids),
            "decomposition_id": str(self.decomposition_id),
            "merge_id": str(self.merge_id),
        }


@dataclass(frozen=True)
class PrimitiveSelection(ActionPayload):
    """``SELECT_PRIMITIVE``: area / contour / branch for one draft component."""

    kind: ActionKind = ActionKind.SELECT_PRIMITIVE
    component_id: str = ""
    primitive: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            **super().as_dict(),
            "component_id": str(self.component_id),
            "primitive": str(self.primitive),
        }


@dataclass(frozen=True)
class GeometrySelection(ActionPayload):
    """``SELECT_GEOMETRY``: one complete discrete parameter record."""

    kind: ActionKind = ActionKind.SELECT_GEOMETRY
    component_id: str = ""
    primitive: str = ""
    parameters: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            **super().as_dict(),
            "component_id": str(self.component_id),
            "primitive": str(self.primitive),
            "parameters": dict(self.parameters),
        }


@dataclass(frozen=True)
class NextUnitSelection(ActionPayload):
    """``SELECT_NEXT_UNIT``: one generated slot with its direction variant."""

    kind: ActionKind = ActionKind.SELECT_NEXT_UNIT
    slot_id: str = ""
    plan_id: str = ""
    geometry_unit_id: str = ""
    variant_id: str = ""
    unit_id: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            **super().as_dict(),
            "slot_id": str(self.slot_id),
            "plan_id": str(self.plan_id),
            "geometry_unit_id": str(self.geometry_unit_id),
            "variant_id": str(self.variant_id),
            "unit_id": str(self.unit_id),
        }


@dataclass(frozen=True)
class FinishSelection(ActionPayload):
    """``FINISH``: legal only when every target is owned and every slot ran."""

    kind: ActionKind = ActionKind.FINISH

    def as_dict(self) -> Dict[str, Any]:
        return super().as_dict()


_PAYLOAD_FOR_KIND = {
    ActionKind.SELECT_ORGANIZATION: OrganizationSelection,
    ActionKind.SELECT_PRIMITIVE: PrimitiveSelection,
    ActionKind.SELECT_GEOMETRY: GeometrySelection,
    ActionKind.SELECT_NEXT_UNIT: NextUnitSelection,
    ActionKind.FINISH: FinishSelection,
}


def payload_class(kind: ActionKind):
    return _PAYLOAD_FOR_KIND[ActionKind(kind)]


@dataclass(frozen=True)
class Action:
    """One instantiated action: a stable id plus its serialisable payload."""

    index: int
    payload: ActionPayload

    @property
    def kind(self) -> ActionKind:
        return self.payload.kind

    @property
    def target_id(self) -> str:
        return self.payload.target_id

    @property
    def choice_id(self) -> str:
        return self.payload.choice_id

    def as_dict(self) -> Dict[str, Any]:
        return {"index": int(self.index), **self.payload.as_dict()}


@dataclass(frozen=True)
class ActionSpace:
    """The legal actions of one rollout state, in deterministic order."""

    actions: Tuple[Action, ...]

    def __len__(self) -> int:
        return len(self.actions)

    def __iter__(self):
        return iter(self.actions)

    def by_kind(self) -> Dict[str, Tuple[Action, ...]]:
        grouped: Dict[str, List[Action]] = {}
        for action in self.actions:
            grouped.setdefault(action.kind.value, []).append(action)
        return {kind: tuple(items) for kind, items in grouped.items()}

    def kind_counts(self) -> Dict[str, int]:
        return {kind: len(items) for kind, items in self.by_kind().items()}

    def of_kind(self, kind: ActionKind | str) -> Tuple[Action, ...]:
        value = kind.value if isinstance(kind, ActionKind) else str(kind)
        return self.by_kind().get(value, ())

    def as_dict(self) -> Dict[str, Any]:
        return {
            "size": len(self.actions),
            "by_kind": self.kind_counts(),
            "actions": [action.as_dict() for action in self.actions],
        }
