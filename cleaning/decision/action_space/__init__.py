"""The action space of the joint motion policy: five discrete action kinds.

Layout:

* ``action_schema`` -- the vocabulary (``ActionKind``, payloads, ``ActionSpace``);
* ``action_generator`` -- legal actions enumerated from the per-rollout context;
* ``action_mask`` -- boolean projection of the *same* constraint-manager
  predicates, with a faithfulness check;
* ``action_executor`` -- the single state transition (geometry service call,
  unit registration, coverage / pose / cost update);
* ``state_encoder`` -- the state query and per-action local relation features.

The package contains no decision rule of its own.  Where it needs to know
whether something is legal it calls ``constraint_manager``; where it needs a
geometry it calls ``cleaning.primitives.parametric.program``.
"""

from __future__ import annotations

from .action_executor import apply_action, decision_node_from_unit
from .action_generator import build_action_space, build_actions
from .action_mask import (
    ActionMask,
    ActionMaskError,
    action_mask,
    context_action_mask,
    verify_action_mask,
)
from .action_schema import (
    ACTION_KIND_INDEX,
    ACTION_KIND_ORDER,
    NUM_ACTION_KINDS,
    Action,
    ActionKind,
    ActionPayload,
    ActionSpace,
    FinishSelection,
    GeometrySelection,
    NextUnitSelection,
    OrganizationSelection,
    PrimitiveSelection,
    action_kind_index,
    payload_class,
)
from .state_encoder import (
    LOCAL_ACTION_DIM,
    LOCAL_MOTION_EMBED_DIM,
    LOCAL_RELATION_DIM,
    STATE_QUERY_DIM,
    build_action_features,
    encode_state_query,
    local_feature_dimensions,
)

__all__ = [
    "ACTION_KIND_INDEX",
    "ACTION_KIND_ORDER",
    "Action",
    "ActionKind",
    "ActionMask",
    "ActionMaskError",
    "ActionPayload",
    "ActionSpace",
    "FinishSelection",
    "GeometrySelection",
    "LOCAL_ACTION_DIM",
    "LOCAL_MOTION_EMBED_DIM",
    "LOCAL_RELATION_DIM",
    "NextUnitSelection",
    "NUM_ACTION_KINDS",
    "OrganizationSelection",
    "PrimitiveSelection",
    "STATE_QUERY_DIM",
    "action_kind_index",
    "action_mask",
    "apply_action",
    "build_action_features",
    "build_action_space",
    "build_actions",
    "context_action_mask",
    "decision_node_from_unit",
    "encode_state_query",
    "local_feature_dimensions",
    "payload_class",
    "verify_action_mask",
]
