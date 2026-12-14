"""Static global graph tensors and per-step action inputs for the joint policy.

The static global context is the declaration's original candidate graph:

* node coordinates = real millimetre midpoints of original candidate unit poses;
* a static directed relation matrix built from real geometric distance plus the
  declared directed relations (never the old candidate cost matrix, which is
  not the transition matrix of newly generated geometry);
* per-node static facts (primitive family, target area share, coverage claim,
  sweep length, turns).

Per-step action inputs come from the per-rollout ``PlanningContext``: local
action features, local relation edges, and the target scope each action maps to
(for a merge action: all source targets).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ...action_space.action_schema import NUM_ACTION_KINDS, action_kind_index
from ...action_space.state_encoder import (
    LOCAL_ACTION_DIM,
    LOCAL_RELATION_DIM,
    STATE_QUERY_DIM,
    build_action_features,
    encode_state_query,
)

STATIC_NODE_DIM = 8


@dataclass(frozen=True)
class StaticGraphTensors:
    coords: torch.Tensor
    relation_matrix: torch.Tensor
    node_features: torch.Tensor
    node_target_indices: Tuple[int, ...]
    target_ids: Tuple[str, ...]


@dataclass
class StepActionInputs:
    action_features: torch.Tensor
    edge_index: torch.Tensor
    edge_features: torch.Tensor
    action_kinds: torch.Tensor
    action_target_indices: Tuple[Tuple[int, ...], ...]
    step_costs_px: torch.Tensor
    actions: Tuple[Any, ...]


def _directed_relation_matrix(
    positions_mm: np.ndarray, edges: Sequence[Tuple[int, int]]
) -> np.ndarray:
    count = int(positions_mm.shape[0])
    if count == 0:
        return np.zeros((0, 0), dtype=np.float32)
    delta = positions_mm[:, None, :] - positions_mm[None, :, :]
    distance = np.sqrt(np.sum(delta * delta, axis=-1))
    if distance.max() > 0:
        distance = distance / float(distance.max())
    edge_set = {(int(a), int(b)) for a, b in edges}
    matrix = distance.astype(np.float32)
    for i in range(count):
        for j in range(count):
            if i == j:
                continue
            if (i, j) in edge_set:
                matrix[i, j] = matrix[i, j] * 0.5
    return matrix


def build_static_graph(problem) -> StaticGraphTensors:
    graph = getattr(problem, "skill_graph", None)
    if graph is None:
        raise ValueError("the decision problem carries no static skill graph")
    target_ids = tuple(str(item) for item in graph.target_ids)
    target_index = {target_id: index for index, target_id in enumerate(target_ids)}
    positions = np.asarray(graph.node_positions_mm, dtype=np.float32)
    node_features = np.asarray(getattr(graph, "node_features", None), dtype=np.float32)
    if node_features.size == 0:
        node_features = np.zeros((positions.shape[0], STATIC_NODE_DIM), dtype=np.float32)
    matrix = _directed_relation_matrix(positions, graph.edges)
    return StaticGraphTensors(
        coords=torch.from_numpy(positions),
        relation_matrix=torch.from_numpy(matrix),
        node_features=torch.from_numpy(node_features),
        node_target_indices=tuple(target_index[str(t)] for t in graph.node_target_ids),
        target_ids=target_ids,
    )


def step_action_inputs(
    context, actions: Sequence[Any], *, device: torch.device
) -> StepActionInputs:
    action_features, edges, edge_features = build_action_features(context, actions)
    kinds = [action_kind_index(action.kind) for action in actions]
    target_ids = tuple(str(item) for item in context.domain.target_ids())
    target_index = {target_id: index for index, target_id in enumerate(target_ids)}

    per_action_targets: List[Tuple[int, ...]] = []
    step_costs: List[float] = []
    for action in actions:
        payload = action.payload
        kind = action.kind.value
        targets: Tuple[str, ...] = ()
        cost = 0.0
        if kind == "select_next_unit":
            slot = context.slots.get(payload.slot_id)
            if slot is not None:
                targets = tuple(slot.target_ids)
                node = slot.variants.get(payload.variant_id)
                if node is not None:
                    cost = float(node.internal_cost_s)
                    if context.current_node is None:
                        from ...transition_model import initial_transition_event_cost

                        cost += float(
                            initial_transition_event_cost(
                                context.initial_pose, node.entry_pose, context.cost_model
                            )
                        )
                    else:
                        from ....contracts.pose import continues_motion_pass
                        from ...transition_model import transition_event_cost

                        continuous = continues_motion_pass(
                            context.current_node.fragment_key,
                            node.fragment_key,
                            context.current_node.exit_pose,
                            node.entry_pose,
                        )
                        cost += float(
                            transition_event_cost(
                                context.current_node.exit_pose,
                                node.entry_pose,
                                context.cost_model,
                                continuous=continuous,
                            )
                        )
        elif kind == "select_organization":
            organization = str(payload.organization)
            if organization == "merge":
                merge = next(
                    (
                        item
                        for item in context.domain.merges
                        if item.merge_id == payload.merge_id
                    ),
                    None,
                )
                if merge is not None:
                    targets = tuple(merge.target_ids)
            else:
                targets = (str(payload.target_id),)
        elif kind in ("select_primitive", "select_geometry"):
            draft = context.draft
            if draft is not None:
                component = next(
                    (item for item in draft.components if item.component_id == payload.component_id),
                    None,
                )
                if component is not None:
                    targets = tuple(component.target_ids)
        elif kind == "finish":
            targets = ()
        per_action_targets.append(
            tuple(target_index[item] for item in targets if item in target_index)
        )
        step_costs.append(cost)
    return StepActionInputs(
        action_features=torch.from_numpy(action_features).to(device),
        edge_index=torch.from_numpy(edges).to(device),
        edge_features=torch.from_numpy(edge_features).to(device),
        action_kinds=torch.tensor(kinds, dtype=torch.long, device=device),
        action_target_indices=tuple(per_action_targets),
        step_costs_px=torch.tensor(step_costs, dtype=torch.float32, device=device),
        actions=tuple(actions),
    )


def state_query_tensor(
    context, *, reference_cost_s: float, device: torch.device
) -> torch.Tensor:
    vector = encode_state_query(context, reference_cost_s=reference_cost_s)
    return torch.from_numpy(vector).to(device)
