"""Local relational motion encoder (adapter-owned, 128-dim, two message layers).

Encodes the local geometry of candidate actions and the local relations between
them:

* per-action input = action-kind embedding + projected local geometry facts;
* edges connect actions that share a program / component / slot / target,
  adjacent pass fragments, or are spatial neighbours through a real directed
  transition; message passing keeps edge direction (src -> dst), never averaging
  the two directions;
* two relational layers produce the 128-dim local action representations.

The module is registered as ``adapter.local_motion_encoder`` and is trained by
the same optimizer as every other adapter parameter.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...action_space.state_encoder import (
    LOCAL_ACTION_DIM,
    LOCAL_MOTION_EMBED_DIM,
    LOCAL_RELATION_DIM,
)
from ...action_space.action_schema import NUM_ACTION_KINDS


class RelationMessageLayer(nn.Module):
    """One directed message-passing layer over the local action graph."""

    def __init__(self, dim: int, relation_dim: int) -> None:
        super().__init__()
        self.message = nn.Sequential(
            nn.Linear(dim * 2 + relation_dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
        )
        self.update = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(
        self,
        node: torch.Tensor,
        edge_index: torch.Tensor,
        edge_features: torch.Tensor,
    ) -> torch.Tensor:
        count = node.size(0)
        if edge_index.numel() == 0 or count == 0:
            return self.norm(node + self.update(torch.cat([node, torch.zeros_like(node)], dim=-1)))
        source = edge_index[0].long()
        target = edge_index[1].long()
        pair = torch.cat([node[source], node[target], edge_features], dim=-1)
        messages = self.message(pair)
        aggregated = torch.zeros_like(node)
        aggregated.index_add_(0, target, messages)
        degree = torch.zeros((count,), dtype=node.dtype, device=node.device)
        degree.index_add_(0, target, torch.ones_like(target, dtype=node.dtype))
        aggregated = aggregated / degree.clamp_min(1.0).unsqueeze(-1)
        return self.norm(node + self.update(torch.cat([node, aggregated], dim=-1)))


class LocalMotionEncoder(nn.Module):
    """Two-layer relational encoder of local action geometry, 128-dim."""

    def __init__(
        self,
        dim: int = LOCAL_MOTION_EMBED_DIM,
        action_dim: int = LOCAL_ACTION_DIM,
        relation_dim: int = LOCAL_RELATION_DIM,
        kind_count: int = NUM_ACTION_KINDS,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.action_embedding = nn.Embedding(int(kind_count), int(dim))
        self.action_projection = nn.Sequential(
            nn.Linear(int(action_dim), int(dim)),
            nn.ReLU(),
            nn.Linear(int(dim), int(dim)),
        )
        self.layers = nn.ModuleList(
            [RelationMessageLayer(int(dim), int(relation_dim)) for _ in range(2)]
        )

    def forward(
        self,
        action_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_features: torch.Tensor,
        action_kinds: torch.Tensor,
    ) -> torch.Tensor:
        if action_features.size(0) == 0:
            return action_features.new_zeros((0, self.dim))
        state = self.action_embedding(action_kinds.long()) + self.action_projection(
            action_features
        )
        for layer in self.layers:
            state = layer(state, edge_index, edge_features)
        return state
