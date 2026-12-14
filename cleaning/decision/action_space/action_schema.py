"""Discrete action vocabulary of the joint decision.

An action is a *choice among declared options*, never a coordinate. Every record
below carries either an index into an enumerated option list or a small enum
value; none of them carries a continuous angle, a free point or a free-form
polygon. That is what keeps the action space enumerable -- and therefore
maskable, auditable and comparable between decoders.

The vocabulary has two layers, and the layering is deliberate:

* **structure actions** (``SELECT_PLAN``, ``SELECT_NEXT_UNIT``) are exactly the
  actions the existing joint decoder already takes: they commit a plan and mark
  one geometry slot done. They are the nodes of ``DecisionProblem``, and their
  legality is ``constraint_manager.allowed_mask`` verbatim.
* **geometry actions** (``SELECT_ORIENTATION``, ``SELECT_START_SIDE``,
  ``SELECT_DECOMPOSITION``, ``SELECT_MERGE_GROUP``, ``SELECT_DIRECTION``) choose
  *which instantiated geometry* a plan is. They are resolved before the
  structural rollout, because a plan's units are a function of its geometry: the
  decision "sweep along the long axis" changes the very nodes the structural
  rollout would then order.

``FINISH_PLAN`` and ``SELECT_PRIMITIVE`` are declared for completeness of the
vocabulary: ``FINISH_PLAN`` is implicit (a plan is complete when all its slots
are visited, ``constraint_manager.is_complete``), and ``SELECT_PRIMITIVE`` is the
family choice that the geometry enumeration already performs when it lists area,
contour and branch options. Both are present so an audit can name every kind of
choice, and both report zero *instantiated* actions for the reason stated.

Legality has exactly one implementation. ``action_mask`` delegates to
``constraint_manager.allowed_mask`` and ``is_complete``; it does not re-derive
plan/slot/route rules. What it adds is the projection from "legal node" to
"legal action", which is a relabelling, not a second rule set.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple


class ActionKind(str, Enum):
    """Every kind of choice the joint decision can make."""

    SELECT_PLAN = "select_plan"
    SELECT_PRIMITIVE = "select_primitive"
    SELECT_ORIENTATION = "select_orientation"
    SELECT_START_SIDE = "select_start_side"
    SELECT_DECOMPOSITION = "select_decomposition"
    SELECT_MERGE_GROUP = "select_merge_group"
    SELECT_NEXT_UNIT = "select_next_unit"
    SELECT_DIRECTION = "select_direction"
    FINISH_PLAN = "finish_plan"


#: Stable index order. Embeddings and one-hot feature columns index by this, so
#: the order is provenance: appending is fine, reordering is not.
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
    """Base payload: a kind plus the indices/values that identify the choice."""

    kind: ActionKind
    #: Target the choice applies to (empty for global actions).
    target_id: str = ""
    #: Index into the target's enumerated option list, when the choice is one.
    option_index: int = -1
    #: Enum value of the choice, when the choice is a small closed set.
    value: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind.value,
            "target_id": str(self.target_id),
            "option_index": int(self.option_index),
            "value": str(self.value),
        }


@dataclass(frozen=True)
class PlanSelection(ActionPayload):
    """``SELECT_PLAN``: commit one plan of one group."""

    kind: ActionKind = ActionKind.SELECT_PLAN
    group_id: str = ""
    plan_id: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {**super().as_dict(), "group_id": str(self.group_id), "plan_id": str(self.plan_id)}


@dataclass(frozen=True)
class PrimitiveSelection(ActionPayload):
    """``SELECT_PRIMITIVE``: choose a primitive family for a target."""

    kind: ActionKind = ActionKind.SELECT_PRIMITIVE
    family: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {**super().as_dict(), "family": str(self.family)}


@dataclass(frozen=True)
class OrientationSelection(ActionPayload):
    """``SELECT_ORIENTATION``: choose one discrete sweep axis."""

    kind: ActionKind = ActionKind.SELECT_ORIENTATION

    def as_dict(self) -> Dict[str, Any]:
        return super().as_dict()


@dataclass(frozen=True)
class StartSideSelection(ActionPayload):
    """``SELECT_START_SIDE``: choose which side the sweep starts on."""

    kind: ActionKind = ActionKind.SELECT_START_SIDE

    def as_dict(self) -> Dict[str, Any]:
        return super().as_dict()


@dataclass(frozen=True)
class DecompositionSelection(ActionPayload):
    """``SELECT_DECOMPOSITION``: choose a region organisation."""

    kind: ActionKind = ActionKind.SELECT_DECOMPOSITION

    def as_dict(self) -> Dict[str, Any]:
        return super().as_dict()


@dataclass(frozen=True)
class MergeGroupSelection(ActionPayload):
    """``SELECT_MERGE_GROUP``: choose to sweep several targets as one."""

    kind: ActionKind = ActionKind.SELECT_MERGE_GROUP
    merge_group: Tuple[str, ...] = ()

    def as_dict(self) -> Dict[str, Any]:
        return {**super().as_dict(), "merge_group": list(self.merge_group)}


@dataclass(frozen=True)
class NextUnitSelection(ActionPayload):
    """``SELECT_NEXT_UNIT``: the structural action of the joint decoder."""

    kind: ActionKind = ActionKind.SELECT_NEXT_UNIT
    node_index: int = -1
    unit_id: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            **super().as_dict(),
            "node_index": int(self.node_index),
            "unit_id": str(self.unit_id),
        }


@dataclass(frozen=True)
class DirectionSelection(ActionPayload):
    """``SELECT_DIRECTION``: forward or reverse for one geometry slot."""

    kind: ActionKind = ActionKind.SELECT_DIRECTION
    geometry_unit_id: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {**super().as_dict(), "geometry_unit_id": str(self.geometry_unit_id)}


@dataclass(frozen=True)
class FinishPlan(ActionPayload):
    """``FINISH_PLAN``: no explicit action; completion is a predicate."""

    kind: ActionKind = ActionKind.FINISH_PLAN

    def as_dict(self) -> Dict[str, Any]:
        return super().as_dict()


_PAYLOAD_FOR_KIND = {
    ActionKind.SELECT_PLAN: PlanSelection,
    ActionKind.SELECT_PRIMITIVE: PrimitiveSelection,
    ActionKind.SELECT_ORIENTATION: OrientationSelection,
    ActionKind.SELECT_START_SIDE: StartSideSelection,
    ActionKind.SELECT_DECOMPOSITION: DecompositionSelection,
    ActionKind.SELECT_MERGE_GROUP: MergeGroupSelection,
    ActionKind.SELECT_NEXT_UNIT: NextUnitSelection,
    ActionKind.SELECT_DIRECTION: DirectionSelection,
    ActionKind.FINISH_PLAN: FinishPlan,
}


def payload_class(kind: ActionKind):
    return _PAYLOAD_FOR_KIND[ActionKind(kind)]


@dataclass(frozen=True)
class Action:
    """One instantiated action: an identity plus its serialisable payload."""

    index: int
    payload: ActionPayload

    @property
    def kind(self) -> ActionKind:
        return self.payload.kind

    @property
    def target_id(self) -> str:
        return self.payload.target_id

    def as_dict(self) -> Dict[str, Any]:
        return {"index": int(self.index), **self.payload.as_dict()}


@dataclass(frozen=True)
class ActionSpace:
    """The legal actions of one problem at one point, grouped by kind."""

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
        return {
            kind: len(items) for kind, items in self.by_kind().items()
        }

    def of_kind(self, kind: ActionKind | str) -> Tuple[Action, ...]:
        value = kind.value if isinstance(kind, ActionKind) else str(kind)
        return self.by_kind().get(value, ())

    def indices_of_kind(self, kind: ActionKind | str) -> Tuple[int, ...]:
        return tuple(action.index for action in self.of_kind(kind))

    def find(self, kind: ActionKind, **attributes) -> Tuple[Action, ...]:
        matches = []
        for action in self.of_kind(kind):
            if all(getattr(action.payload, name, None) == value for name, value in attributes.items()):
                matches.append(action)
        return tuple(matches)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "size": len(self.actions),
            "by_kind": self.kind_counts(),
            "actions": [action.as_dict() for action in self.actions],
        }
