"""Action masks: the two projections of one legality judgement.

``constraint_manager.allowed_mask`` answers "which *node* may be taken next".
An action space needs "which *action* may be taken next". Those are the same
predicate seen at two granularities, so this module contains no rule of its own:
it maps legal nodes to legal actions and asserts the mapping is faithful.

Faithfulness is checked, not assumed. :func:`verify_structural_mask` recomputes
the node mask from the action mask and compares the two arrays; a disagreement
is raised with both masks, because a decoder that trusts one and a validator
that trusts the other would produce a decision no one can adjudicate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..constraint_manager import (
    JointState,
    PlanStructure,
    allowed_mask,
    is_complete,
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
    """The action mask and the structural mask disagree."""


@dataclass(frozen=True)
class ActionMask:
    """A boolean vector over one action space, plus its per-kind view."""

    mask: np.ndarray
    kinds: Tuple[int, ...]

    def __len__(self) -> int:
        return int(self.mask.size)

    def allowed_indices(self) -> Tuple[int, ...]:
        return tuple(int(index) for index in np.flatnonzero(self.mask))

    def blocked_indices(self) -> Tuple[int, ...]:
        return tuple(int(index) for index in np.flatnonzero(np.logical_not(self.mask)))

    def kind_mask(self) -> np.ndarray:
        """``(NUM_ACTION_KINDS,)``: whether each kind has any legal action."""

        result = np.zeros((NUM_ACTION_KINDS,), dtype=bool)
        for index in np.flatnonzero(self.mask):
            result[self.kinds[int(index)]] = True
        return result

    def count_by_kind(self) -> Dict[str, int]:
        counts: Dict[str, int] = {name: 0 for name in ACTION_KIND_ORDER}
        for index in np.flatnonzero(self.mask):
            counts[ACTION_KIND_ORDER[self.kinds[int(index)]]] += 1
        return counts

    def as_dict(self) -> Dict[str, object]:
        return {
            "size": len(self),
            "allowed": len(self.allowed_indices()),
            "blocked": len(self.blocked_indices()),
            "by_kind": self.count_by_kind(),
        }


def action_mask(space: ActionSpace, *, allowed: Optional[np.ndarray] = None) -> ActionMask:
    """Boolean mask over ``space``; absent an explicit vector, everything is legal.

    The mask is over *the assembled space*, so a caller that wants to forbid a
    geometry option must not omit it from the space -- it must mark it blocked.
    Keeping blocked actions in the space is what lets a decoder record "considered
    and rejected" instead of silently pretending the option never existed.
    """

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


def structural_mask(
    problem,
    structure: PlanStructure,
    state: JointState,
    space: ActionSpace,
) -> ActionMask:
    """Project ``allowed_mask`` onto the structural actions of ``space``."""

    node_mask = allowed_mask(structure, problem, state)
    vector = np.zeros((len(space),), dtype=bool)
    for action in space:
        payload = action.payload
        if action.kind in (ActionKind.SELECT_NEXT_UNIT, ActionKind.SELECT_PLAN):
            index = int(getattr(payload, "node_index", -1))
            if index < 0:
                index = int(payload.option_index)
            vector[action.index] = bool(node_mask[index]) if 0 <= index < node_mask.size else False
        elif action.kind == ActionKind.FINISH_PLAN:
            vector[action.index] = bool(is_complete(structure, state))
        # Geometry actions stay ``False`` here on purpose. They are gated by the
        # generator's feasibility measurement, not by the structural predicate, so
        # the two masks partition the space instead of overlapping. Overlapping
        # masks would let a decoder count the same action twice.
    return action_mask(space, allowed=vector)


def verify_structural_mask(
    problem,
    structure: PlanStructure,
    state: JointState,
    space: ActionSpace,
    mask: ActionMask,
) -> np.ndarray:
    """Recompute the node mask from ``mask`` and assert it matches ``allowed_mask``.

    Returns the recomputed node vector so a caller can assert on it directly.
    """

    node_mask = allowed_mask(structure, problem, state)
    recomputed = np.zeros_like(node_mask)
    for action in space:
        if action.kind not in (ActionKind.SELECT_NEXT_UNIT, ActionKind.SELECT_PLAN):
            continue
        if not mask.mask[action.index]:
            continue
        index = int(getattr(action.payload, "node_index", -1))
        if index < 0:
            index = int(action.payload.option_index)
        recomputed[index] = True
    if not np.array_equal(recomputed, node_mask):
        raise ActionMaskError(
            "the action mask and constraint_manager.allowed_mask disagree: "
            f"legal but unactionable={np.flatnonzero(np.logical_and(node_mask, np.logical_not(recomputed)))[:8].tolist()}, "
            f"actionable but illegal={np.flatnonzero(np.logical_xor(node_mask, recomputed))[:8].tolist()}"
        )
    return recomputed


def geometry_mask(space: ActionSpace, kept_targets: Optional[Dict[str, bool]] = None) -> ActionMask:
    """Mask over the geometry actions only, optionally limited to a target set."""

    vector = np.zeros((len(space),), dtype=bool)
    for action in space:
        if action.kind in (ActionKind.SELECT_NEXT_UNIT, ActionKind.SELECT_PLAN):
            continue
        if action.kind == ActionKind.FINISH_PLAN:
            continue
        if kept_targets is not None and action.target_id:
            if not kept_targets.get(action.target_id, False):
                continue
        vector[action.index] = True
    return action_mask(space, allowed=vector)
