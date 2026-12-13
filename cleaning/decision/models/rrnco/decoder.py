"""Decoder side of the reimplemented RRNCO pointer policy.

Only the checkpoint's decoder sub-tree lives here, so state-dict keys line up
name for name: ``decoder.alpha``, ``decoder.context_embedding.*``,
``decoder.pointer.*``, ``decoder.project_node_embeddings`` and
``decoder.project_fixed_context``. Nothing here is new: every parameter in this
module is loaded from the pinned checkpoint.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PointerFFN(nn.Module):
    """Two-layer MLP named ``lins.{0,1}`` to match the checkpoint."""

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.lins = nn.ModuleList(
            [
                nn.Linear(embed_dim, embed_dim * 4),
                nn.Linear(embed_dim * 4, embed_dim),
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lins[1](F.relu(self.lins[0](x)))


class PointerAttention(nn.Module):
    """Multi-head glimpse plus a dot-product pointer over the node embeddings."""

    def __init__(self, embed_dim: int, heads: int) -> None:
        super().__init__()
        if embed_dim % heads:
            raise ValueError(f"embed_dim {embed_dim} is not divisible by heads {heads}")
        self.heads = int(heads)
        self.project_out = nn.Linear(embed_dim, embed_dim, bias=False)
        self.ffn = PointerFFN(embed_dim)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, embed = x.shape
        return x.view(batch, length, self.heads, embed // self.heads).permute(0, 2, 1, 3)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        logit_key: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        attn_mask = mask.unsqueeze(1).unsqueeze(2)
        heads = F.scaled_dot_product_attention(
            self._split(query), self._split(key), self._split(value), attn_mask=attn_mask
        )
        heads = heads.permute(0, 2, 1, 3).reshape(query.shape[0], query.shape[1], -1)
        glimpse = self.ffn(heads + query) + (heads + query)
        logits = torch.bmm(glimpse, logit_key.transpose(-2, -1)).squeeze(-2)
        return logits / math.sqrt(glimpse.size(-1))


class ContextEmbedding(nn.Module):
    """Step context: a learned placeholder at step 0, then first+current node."""

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.W_placeholder = nn.Parameter(torch.zeros(2 * embed_dim))
        self.project_context = nn.Linear(2 * embed_dim, embed_dim, bias=False)

    def forward(
        self,
        embeddings: torch.Tensor,
        first_node: torch.Tensor,
        current_node: torch.Tensor,
        step: int,
    ) -> torch.Tensor:
        if step < 1:
            context = self.W_placeholder.unsqueeze(0).expand(embeddings.size(0), -1)
        else:
            picked = torch.stack([first_node, current_node], dim=-1)
            context = embeddings.gather(
                1, picked.unsqueeze(-1).expand(-1, -1, embeddings.size(-1))
            ).reshape(embeddings.size(0), -1)
        return self.project_context(context)


class OrderingDecoder(nn.Module):
    """The checkpoint's ``decoder`` sub-tree, name for name."""

    def __init__(self, embed_dim: int, heads: int) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1))
        self.context_embedding = ContextEmbedding(embed_dim)
        self.pointer = PointerAttention(embed_dim, heads)
        self.project_node_embeddings = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        # Present in the checkpoint (a graph-level projection in the reference
        # architecture). Kept so the state dict is complete and strict.
        self.project_fixed_context = nn.Linear(embed_dim, embed_dim, bias=False)

    def project_nodes(self, embeddings: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """Split node embeddings into glimpse key/value and logit key."""

        return self.project_node_embeddings(embeddings).chunk(3, dim=-1)
