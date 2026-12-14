"""The action space of the joint decision: discrete choices, one legality rule.

Layout:

* ``action_schema``    -- the vocabulary (``ActionKind``, payloads, ``ActionSpace``);
* ``action_generator`` -- legal actions from ``DecisionProblem`` + ``PlanStructure``
  + ``JointState``, plus the per-target geometry choices;
* ``action_mask``      -- boolean projections of the *same* legality judgement
  that ``constraint_manager`` owns, with a faithfulness check between them;
* ``geometry_options`` -- the per-target discrete geometry options, each one
  instantiated and measured, plus the refusals with their reasons;
* ``state_encoder``    -- ``JointState`` + committed geometry -> feature blocks.

The package deliberately contains no decision rule of its own. Where it needs to
know whether something is legal it calls ``constraint_manager``; where it needs a
geometry it calls ``cleaning.primitives.parametric``. Its job is to *enumerate*
what those two allow.
"""

from __future__ import annotations

from .action_generator import (
    GeometryChoice,
    GeometryOptions,
    build_action_space,
    geometry_actions,
    structural_actions,
)
from .action_mask import (
    ActionMask,
    ActionMaskError,
    action_mask,
    geometry_mask,
    structural_mask,
    verify_structural_mask,
)
from .action_schema import (
    ACTION_KIND_INDEX,
    ACTION_KIND_ORDER,
    NUM_ACTION_KINDS,
    Action,
    ActionKind,
    ActionPayload,
    ActionSpace,
    DecompositionSelection,
    DirectionSelection,
    FinishPlan,
    MergeGroupSelection,
    NextUnitSelection,
    OrientationSelection,
    PlanSelection,
    PrimitiveSelection,
    StartSideSelection,
    action_kind_index,
    payload_class,
)
from .geometry_options import (
    TargetGeometry,
    build_geometry_options,
    geometry_option_parameter,
    total_option_count,
)
from .state_encoder import (
    GEOMETRY_DYNAMIC_DIM,
    GEOMETRY_DYNAMIC_NAMES,
    GEOMETRY_FEATURE_DIM,
    GEOMETRY_STATIC_DIM,
    GEOMETRY_STATIC_NAMES,
    GeometryStateBlock,
    StateEncodingError,
    action_kind_vector,
    assemble_geometry_features,
    build_dynamic_block,
    build_geometry_block,
    remaining_requirement_fraction,
)

__all__ = [
    "ACTION_KIND_INDEX",
    "ACTION_KIND_ORDER",
    "NUM_ACTION_KINDS",
    "Action",
    "ActionKind",
    "ActionMask",
    "ActionMaskError",
    "ActionPayload",
    "ActionSpace",
    "DecompositionSelection",
    "DirectionSelection",
    "FinishPlan",
    "GEOMETRY_DYNAMIC_DIM",
    "GEOMETRY_DYNAMIC_NAMES",
    "GEOMETRY_FEATURE_DIM",
    "GEOMETRY_STATIC_DIM",
    "GEOMETRY_STATIC_NAMES",
    "GeometryChoice",
    "GeometryOptions",
    "GeometryStateBlock",
    "StateEncodingError",
    "MergeGroupSelection",
    "NextUnitSelection",
    "OrientationSelection",
    "PlanSelection",
    "PrimitiveSelection",
    "StartSideSelection",
    "TargetGeometry",
    "action_kind_index",
    "action_kind_vector",
    "action_mask",
    "assemble_geometry_features",
    "build_action_space",
    "build_dynamic_block",
    "build_geometry_block",
    "build_geometry_options",
    "geometry_actions",
    "geometry_mask",
    "geometry_option_parameter",
    "payload_class",
    "remaining_requirement_fraction",
    "structural_actions",
    "structural_mask",
    "total_option_count",
    "verify_structural_mask",
]
