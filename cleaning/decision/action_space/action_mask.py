"""Action mask as a pure projection of the constraint manager's predicates.

There is exactly one legality implementation, in ``constraint_manager``.  This
module projects it onto a boolean vector over an ``ActionSpace``; it contains no
rule of its own.  ``verify_action_mask`` re-derives the predicate and raises if
the two disagree, so a decoder and a validator can never judge the same state
differently.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from ..constraint_manager import (
    finish_is_legal,
    geometry_is_legal,
    organization_is_legal,
    primitive_is_legal,
    slot_variant_is_legal,
)
from .action_schema import (
    ACTION_KIND_ORDER,
    Action,
    ActionKind,
    ActionSpace,
    NUM_ACTION_KINDS,
    action_kind_index,
)


class ActionMaskError(RuntimeError):
    """The action mask and the constraint manager disagree."""


@dataclass(frozen=True)
class ActionMask:
    mask: np.ndarray
    kinds: Tuple[int, ...]

    def __len__(self) -> int:
        return int(self.mask.size)

    def allowed_indices(self) -> Tuple[int, ...]:
        return tuple(int(index) for index in np.flatnonzero(self.mask))

    def count_by_kind(self) -> Dict[str, int]:
        counts: Dict[str, int] = {name: 0 for name in ACTION_KIND_ORDER}
        for index in np.flatnonzero(self.mask):
            counts[ACTION_KIND_ORDER[self.kinds[int(index)]]] += 1
        return counts

    def as_dict(self) -> Dict[str, object]:
        return {
            "size": len(self),
            "allowed": len(self.allowed_indices()),
            "by_kind": self.count_by_kind(),
        }


def action_mask(space: ActionSpace, *, allowed=None) -> ActionMask:
    size = len(space)
    if allowed is None:
        vector = np.ones((size,), dtype=bool)
    else:
        vector = np.asarray(allowed, dtype=bool)
        if vector.shape != (size,):
            raise ActionMaskError(
                f"an action mask must have shape ({size},), got {vector.shape}"
            )
    kinds = tuple(action_kind_index(action.kind) for action in space)
    return ActionMask(mask=vector, kinds=kinds)


def context_action_mask(context, space: ActionSpace) -> ActionMask:
    """Project the constraint-manager predicates onto ``space``."""

    vector = np.zeros((len(space),), dtype=bool)
    draft = context.draft
    pending = None if draft is None else draft.pending()
    for action in space:
        payload = action.payload
        kind = action.kind
        if kind == ActionKind.SELECT_ORGANIZATION:
            vector[action.index] = organization_is_legal(
                context,
                payload.organization,
                target_id=payload.target_id,
                decomposition_id=payload.decomposition_id,
                merge_id=payload.merge_id,
            )
        elif kind == ActionKind.SELECT_PRIMITIVE:
            vector[action.index] = bool(
                pending is not None
                and pending.component_id == payload.component_id
                and primitive_is_legal(context, pending, payload.primitive)
            )
        elif kind == ActionKind.SELECT_GEOMETRY:
            vector[action.index] = bool(
                pending is not None
                and pending.component_id == payload.component_id
                and geometry_is_legal(context, pending, payload.parameters)
            )
        elif kind == ActionKind.SELECT_NEXT_UNIT:
            slot = context.slots.get(payload.slot_id)
            vector[action.index] = bool(
                slot is not None and slot_variant_is_legal(context, slot, payload.variant_id)
            )
        elif kind == ActionKind.FINISH:
            vector[action.index] = finish_is_legal(context)
    return action_mask(space, allowed=vector)


def verify_action_mask(context, space: ActionSpace, mask: ActionMask) -> None:
    """Recompute the mask from the predicates and raise on disagreement."""

    recomputed = context_action_mask(context, space)
    if not np.array_equal(recomputed.mask, mask.mask):
        raise ActionMaskError(
            "the action mask and constraint_manager predicates disagree: "
            f"mask={np.flatnonzero(mask.mask).tolist()} "
            f"recomputed={np.flatnonzero(recomputed.mask).tolist()}"
        )
