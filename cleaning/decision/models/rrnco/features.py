"""Node and pair features for the joint policy, built from declared data only.

Every number here is a declared fact (descriptors, poses, masks, plan/slot
membership). Nothing is re-rasterized and no coordinate is invented: the
encoder receives real millimetre positions derived from each unit's entry/exit
poses, exactly as the contract states them.

Feature list (``FEATURE_NAMES`` is the provenance record; order is fixed):

* ``branch``/``contour``/``area`` -- primitive family one-hot (3);
* ``reverse`` -- the unit runs its pass backwards (1);
* ``geometry_valid`` -- the unit's own geometry is executable (1);
* ``plan_selectable`` -- its plan may be selected at all (1);
* ``role_required``/``role_alternative``/``role_optional`` -- execution role (3);
* ``target_coverage_fraction`` -- the coverage its own declaration claims (1);
* ``internal_cost`` -- its executed sweep time, scaled by the instance maximum (1);
* ``sweep_length`` -- declared sweep length, scaled by the instance maximum (1);
* ``local_turns`` -- declared in-pass turn count, ``log1p`` scaled (1);
* ``slot_variants`` -- how many direction variants compete for this slot (1);
* ``slot_is_forward`` -- this unit is the slot's forward variant (1);
* ``plan_slots`` -- geometry slots the owning plan must execute (1);
* ``plan_units`` -- motion units the owning plan contains (1);
* ``plan_is_lone`` -- the plan is its group's only option, hence mandatory (1);
* ``group_plans`` -- how many plans compete in the group (1);
* ``outgoing_minus_incoming`` -- signed relative difference between this unit's
  mean outgoing and mean incoming hop cost, in ``[-1, 1]`` (1). This is the
  node-level reading of the *directed* cost matrix: a unit that is cheap to
  leave but expensive to reach is not the same node as its mirror image;
* ``initial_cost`` -- its opening cost, scaled by the instance maximum (1);
* ``plan_internal_cost`` -- the owning plan's *complete* internal cost, taken as
  the sum of its slots' cheapest variants and scaled by the dearest plan in the
  instance (1). This is what makes plan choice cost-aware: the logit of a
  plan's first action otherwise only sees that one unit's cost, never the whole
  plan it commits to.

Total: 22 columns. Cost is also a feature here *and* the decoder's explicit
logit bias; the feature keeps the encoder aware of a unit's own expense, while
the bias makes the timing model's influence directly observable step by step.

Parametric extension
--------------------

The 22 columns above describe a *node*. They cannot describe the geometry the
decision has chosen for a target, nor the situation (how much work is left, how
expensive the route has become). Those facts live in a second block that is
**appended after** the 22 columns, in this order:

* the action-type one-hot (``NUM_ACTION_KINDS`` columns, indices from
  ``ACTION_KIND_ORDER``);
* the static geometry block (``GEOMETRY_STATIC_NAMES``: axis index fraction,
  start side, travel direction, strip order, decomposition mode, merged flag,
  option count, chosen coverage fraction, family one-hot);
* the dynamic block (``GEOMETRY_DYNAMIC_NAMES``: remaining required slot
  fraction, committed group fraction, accumulated cost quantile, step fraction).

The first 22 columns keep their positions, names and meanings exactly. That is
the condition that lets an adapter trained before the extension load unchanged:
the extension is fed to a *separate* projection branch (see
``network.MotionFeatureAdapter.geometry_projection``), so nothing about the
legacy 22-column path moves. ``FEATURE_DIM`` therefore stays 22 and is the
legacy projection's input width; ``ALL_FEATURE_DIM`` is what the appended matrix
has. Renaming or reordering either tuple breaks a trained adapter, so both are
treated as provenance records.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from ...action_space.action_schema import (
    ACTION_KIND_ORDER,
    NUM_ACTION_KINDS,
    action_kind_index,
)
from ...action_space.state_encoder import (
    GEOMETRY_DYNAMIC_DIM,
    GEOMETRY_DYNAMIC_NAMES,
    GEOMETRY_STATIC_DIM,
    GEOMETRY_STATIC_NAMES,
    StateEncodingError,
    action_kind_vector,
    assemble_geometry_features,
    build_dynamic_block,
    build_geometry_block,
)

FEATURE_NAMES = (
    "branch",
    "contour",
    "area",
    "reverse",
    "geometry_valid",
    "plan_selectable",
    "role_required",
    "role_alternative",
    "role_optional",
    "target_coverage_fraction",
    "internal_cost",
    "sweep_length",
    "local_turns",
    "slot_variants",
    "slot_is_forward",
    "plan_slots",
    "plan_units",
    "plan_is_lone",
    "group_plans",
    "outgoing_minus_incoming",
    "initial_cost",
    "plan_internal_cost",
)
FEATURE_DIM = len(FEATURE_NAMES)
#: Number of *node* columns; this is the legacy adapter's input width and never
#: changes when the parametric block is extended.
NODE_FEATURE_DIM = len(FEATURE_NAMES)

#: Full column list: the 22 node columns, then the action-type one-hot, then the
#: geometry state block. ``ALL_FEATURE_DIM`` is the appended matrix's width; the
#: geometry branch consumes its tail (``GEOMETRY_FEATURE_DIM`` columns).
ALL_FEATURE_NAMES: tuple = (
    FEATURE_NAMES
    + tuple(f"action_kind_{name}" for name in ACTION_KIND_ORDER)
    + GEOMETRY_STATIC_NAMES
    + GEOMETRY_DYNAMIC_NAMES
)
ALL_FEATURE_DIM = len(ALL_FEATURE_NAMES)
#: Columns the geometry branch receives, i.e. everything after the node columns
#: (the action-type one-hot plus the static and dynamic geometry blocks).
GEOMETRY_BRANCH_DIM = ALL_FEATURE_DIM - NODE_FEATURE_DIM
#: Columns of the action-type one-hot inside the appended block.
ACTION_KIND_FEATURE_DIM = NUM_ACTION_KINDS

_FAMILIES = ("branch", "contour", "area")
_ROLES = ("required", "alternative", "optional")


@dataclass(frozen=True)
class NodeFeatures:
    """The feature matrix plus the raw values that explain it."""

    matrix: torch.Tensor
    names: tuple = FEATURE_NAMES


def _family(node) -> str:
    value = str(node.primitive_type)
    if value in ("branch_sweep", "branch"):
        return "branch"
    if value in ("contour_follow", "contour"):
        return "contour"
    if value in ("area_sweep", "area"):
        return "area"
    return value


def _scale(values: List[float]) -> List[float]:
    peak = max(values) if values else 0.0
    if peak <= 0:
        return [0.0 for _ in values]
    return [float(value) / peak for value in values]


def build_node_features(problem, structure=None) -> NodeFeatures:
    """Assemble the ``(node, FEATURE_DIM)`` matrix for one problem."""

    nodes = problem.nodes
    count = len(nodes)
    matrix = np.zeros((count, FEATURE_DIM), dtype=np.float32)
    if count == 0:
        return NodeFeatures(matrix=torch.zeros((0, FEATURE_DIM)))

    plan_nodes: Dict[str, int] = {}
    plan_slots: Dict[str, int] = {}
    for node in nodes:
        plan_nodes[node.plan_id] = plan_nodes.get(node.plan_id, 0) + 1
    for node in nodes:
        plan_slots.setdefault(node.plan_id, set()).add(node.geometry_unit_id)
    slot_variants: Dict[tuple, int] = {}
    for node in nodes:
        key = (node.plan_id, node.geometry_unit_id)
        slot_variants[key] = slot_variants.get(key, 0) + 1
    group_size = {
        plan_id: len(group.plan_ids)
        for group in problem.plan_groups
        for plan_id in group.plan_ids
    }

    internal = [float(node.internal_cost_s) for node in nodes]
    sweep = [float(node.sweep_length_px) for node in nodes]
    transition = np.asarray(problem.transition_cost_s, dtype=np.float64)
    if transition.size:
        outgoing = transition.sum(axis=1)
        incoming = transition.sum(axis=0)
        asymmetry = (outgoing - incoming) / np.maximum(outgoing + incoming, 1e-9)
    else:
        asymmetry = np.zeros(count)
    initial = (
        np.zeros(count)
        if problem.initial_cost_s is None
        else np.asarray(problem.initial_cost_s, dtype=np.float64)
    )
    # A plan's committed internal cost: every slot contributes its cheapest
    # executable variant. This is the quantity the route pays for the plan, so
    # it is the honest plan-level cost signal for the first action's logit.
    slot_minimum: Dict[tuple, float] = {}
    for node in nodes:
        key = (node.plan_id, node.geometry_unit_id)
        value = float(node.internal_cost_s)
        if key not in slot_minimum or value < slot_minimum[key]:
            slot_minimum[key] = value
    plan_cost: Dict[str, float] = {}
    for node in nodes:
        plan_cost.setdefault(node.plan_id, 0.0)
    for (plan_id, _slot), value in slot_minimum.items():
        plan_cost[plan_id] += value
    plan_cost_scale = _scale([plan_cost.get(plan_id, 0.0) for plan_id in plan_cost])
    plan_cost_normalized = {
        plan_id: value for plan_id, value in zip(plan_cost, plan_cost_scale)
    }

    for index, node in enumerate(nodes):
        family = _family(node)
        for offset, name in enumerate(_FAMILIES):
            matrix[index, offset] = 1.0 if family == name else 0.0
        matrix[index, 3] = 1.0 if node.motion_direction == "reverse" else 0.0
        matrix[index, 4] = 1.0 if node.geometry_valid else 0.0
        matrix[index, 5] = 1.0 if node.plan_selectable else 0.0
        for offset, role in enumerate(_ROLES):
            matrix[index, 6 + offset] = 1.0 if node.execution_role == role else 0.0
        matrix[index, 9] = float(node.target_coverage_fraction)
        matrix[index, 10] = internal[index]
        matrix[index, 11] = sweep[index]
        matrix[index, 12] = math.log1p(max(0, int(node.local_turn_count)))
        variants = slot_variants.get((node.plan_id, node.geometry_unit_id), 1)
        matrix[index, 13] = float(variants) / 2.0
        matrix[index, 14] = 1.0 if node.variant_id == "forward" else 0.0
        matrix[index, 15] = float(len(plan_slots.get(node.plan_id, ()))) / 4.0
        matrix[index, 16] = float(plan_nodes.get(node.plan_id, 0)) / 8.0
        plans_in_group = group_size.get(node.plan_id, 1)
        matrix[index, 17] = 1.0 if plans_in_group == 1 else 0.0
        matrix[index, 18] = float(plans_in_group) / 4.0
        matrix[index, 19] = float(max(-1.0, min(1.0, asymmetry[index])))
        matrix[index, 20] = float(initial[index])
        matrix[index, 21] = plan_cost_normalized.get(node.plan_id, 0.0)

    matrix[:, 10] = np.asarray(_scale(internal), dtype=np.float32)
    matrix[:, 11] = np.asarray(_scale(sweep), dtype=np.float32)
    matrix[:, 20] = np.asarray(_scale(list(initial)), dtype=np.float32)
    return NodeFeatures(matrix=torch.from_numpy(matrix))


def node_positions_mm(problem) -> torch.Tensor:
    """Node centres in millimetres, read from the real entry/exit poses.

    A unit's position is the midpoint of where the tool enters and leaves it.
    Poses are declared in image pixels, so ``mm_per_px`` from the task's tool
    profile is the only conversion. Units without poses, or a problem whose
    profile lacks the scale, are explicit errors: fabricating a layout (a
    circle, a numbering artefact) would feed the encoder a feature the geometry
    never had.
    """

    profile = dict(problem.metadata.get("tool_profile", {}))
    mm_per_px = profile.get("deployment_mm_per_px")
    if mm_per_px is None:
        raise ValueError(
            "problem metadata carries no tool_profile.deployment_mm_per_px; the "
            "encoder needs real millimetre coordinates and will not invent a scale"
        )
    scale = float(mm_per_px)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"deployment_mm_per_px must be positive and finite, got {scale}")
    positions = np.zeros((len(problem.nodes), 2), dtype=np.float32)
    for index, node in enumerate(problem.nodes):
        if node.entry_pose is None or node.exit_pose is None:
            raise ValueError(
                f"unit {node.unit_id} has no entry/exit pose; the encoder cannot "
                "place a node without geometry"
            )
        positions[index, 0] = 0.5 * (node.entry_pose.x + node.exit_pose.x) * scale
        positions[index, 1] = 0.5 * (node.entry_pose.y + node.exit_pose.y) * scale
    return torch.from_numpy(positions)


def standardize_positions(positions: torch.Tensor) -> torch.Tensor:
    """Centre and scale coordinates; a fixed transform with no parameters."""

    if positions.numel() == 0:
        return positions
    centre = positions.mean(dim=0, keepdim=True)
    scale = positions.std(dim=0, unbiased=False).max().clamp_min(1e-6)
    return (positions - centre) / scale


def normalized_transition(problem) -> torch.Tensor:
    """Min-max normalised *directed* transition matrix (never symmetrised)."""

    costs = np.asarray(problem.transition_cost_s, dtype=np.float64)
    if costs.size == 0:
        return torch.zeros((0, 0))
    low = float(costs.min())
    high = float(costs.max())
    span = max(high - low, 1e-6)
    return torch.from_numpy(((costs - low) / span).astype(np.float32))


def normalized_initial(problem) -> torch.Tensor:
    """Normalised opening cost, on the transition matrix's own scale."""

    if problem.initial_cost_s is None:
        return torch.zeros((len(problem.nodes),))
    values = np.asarray(problem.initial_cost_s, dtype=np.float64)
    costs = np.asarray(problem.transition_cost_s, dtype=np.float64)
    low = float(costs.min()) if costs.size else 0.0
    high = float(costs.max()) if costs.size else 1.0
    span = max(high - low, 1e-6)
    return torch.from_numpy(((values - low) / span).astype(np.float32))


def step_cost_tables(problem) -> tuple:
    """Raw cost of each (current, next) action: internal + initial or hop.

    Returned as ``(matrix, initial, reference)``. ``reference`` is the median
    positive step cost, used to make the decoder's cost bias scale-free: a unit
    an order of magnitude more expensive than the typical one gets a bias an
    order of magnitude larger, instead of a mild nudge.
    """

    count = len(problem.nodes)
    internal = np.asarray([float(node.internal_cost_s) for node in problem.nodes])
    transition = np.asarray(problem.transition_cost_s, dtype=np.float64)
    matrix = transition + internal[None, :]
    initial = internal.copy()
    if problem.initial_cost_s is not None:
        initial = initial + np.asarray(problem.initial_cost_s, dtype=np.float64)
    positive = matrix[matrix > 0]
    reference = float(np.median(positive)) if positive.size else 1.0
    reference = max(reference, 1e-6)
    return (
        torch.from_numpy(matrix.astype(np.float32)),
        torch.from_numpy(initial.astype(np.float32)),
        reference,
    )


def optional_feature_matrix(problem, structure=None) -> torch.Tensor:
    """Convenience accessor used by callers that only need the matrix."""

    return build_node_features(problem, structure).matrix


@dataclass(frozen=True)
class ParametricNodeFeatures:
    """The appended matrix plus the two blocks it was assembled from."""

    matrix: torch.Tensor
    node_matrix: torch.Tensor
    geometry_matrix: torch.Tensor
    action_kind: torch.Tensor
    names: tuple = ALL_FEATURE_NAMES

    @property
    def node_dim(self) -> int:
        return int(self.node_matrix.size(1))

    @property
    def geometry_dim(self) -> int:
        return int(self.geometry_matrix.size(1))


def build_parametric_node_features(
    problem,
    structure,
    state,
    *,
    options=None,
    choices=None,
    area_by_target=None,
    reference_cost_s: float = 0.0,
) -> ParametricNodeFeatures:
    """Assemble the full ``(node, ALL_FEATURE_DIM)`` matrix for one step.

    The first ``FEATURE_DIM`` columns are ``build_node_features`` unchanged --
    byte for byte the same numbers the legacy adapter was trained on. The rest is
    the action-type one-hot and the geometry state block. When ``options`` is
    ``None`` the geometry block is all zeros and the action-type one-hot is
    filled from ``structure``/``state`` alone, so a caller that only wants the
    appended shape (or a checkpoint compatibility check) needs no geometry.
    """

    node = build_node_features(problem, structure)
    count = int(node.matrix.size(0))
    if count == 0:
        empty = torch.zeros((0, ALL_FEATURE_DIM))
        return ParametricNodeFeatures(
            matrix=empty,
            node_matrix=empty[:, :NODE_FEATURE_DIM],
            geometry_matrix=empty[:, NODE_FEATURE_DIM:],
            action_kind=torch.zeros((0,), dtype=torch.long),
        )
    kinds = action_kind_vector(structure, state) if structure is not None else np.zeros(
        (count,), dtype=np.int64
    )
    one_hot = np.zeros((count, NUM_ACTION_KINDS), dtype=np.float32)
    one_hot[np.arange(count), kinds] = 1.0
    if options is None:
        static = np.zeros(
            (count, GEOMETRY_STATIC_DIM + GEOMETRY_DYNAMIC_DIM), dtype=np.float32
        )
    else:
        block = build_geometry_block(
            problem,
            options,
            choices=choices,
            area_by_target=(
                area_by_target() if callable(area_by_target) else area_by_target
            ),
        )
        dynamic = build_dynamic_block(
            structure, state, reference_cost_s=float(reference_cost_s)
        )
        static = assemble_geometry_features(block, dynamic)
    geometry = np.concatenate([one_hot, static], axis=1).astype(np.float32)
    if geometry.shape[1] != GEOMETRY_BRANCH_DIM:  # pragma: no cover - shape guard
        raise StateEncodingError(
            f"geometry block must have {GEOMETRY_BRANCH_DIM} columns, got {geometry.shape[1]}"
        )
    matrix = torch.from_numpy(
        np.concatenate([node.matrix.numpy(), geometry], axis=1).astype(np.float32)
    )
    return ParametricNodeFeatures(
        matrix=matrix,
        node_matrix=node.matrix,
        geometry_matrix=torch.from_numpy(geometry),
        action_kind=torch.from_numpy(kinds),
    )
