"""A learned target-ordering policy, reimplemented from its trained weights.

The policy was trained in a separate research project that is scheduled for
retirement; only the checkpoint survives. This module therefore contains a
self-contained PyTorch implementation assembled from ``torch.nn`` primitives
and the weight tensors. It imports nothing from the training project, and the
checkpoint is treated strictly as data.

Why a reimplementation instead of a wrapper: a retired codebase may not remain
a runtime dependency, and a vendored copy would rot. What is pinned here is the
*architecture*, fixed by the tensor shapes and names in the checkpoint; what is
consumed is the *weights*, which is what the research actually produced.

Reproducibility: the reference samples neighbour indices with
``torch.multinomial`` on a global RNG, which is not reproducible. Here a local
``torch.Generator`` seeded per call is used instead -- the sampling distribution
and tensor shapes are unchanged, but identical inputs now give identical tours.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .policy_weights import CheckpointError, load_state_dict


# ---------------------------------------------------------------------------
# Numeric blocks, named to match the checkpoint exactly
# ---------------------------------------------------------------------------


class _InstanceNorm(nn.Module):
    """Instance normalisation over the node axis (affine, no running stats)."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, unbiased=False, keepdim=True)
        return self.weight * (x - mean) / torch.sqrt(var + self.eps) + self.bias


class _Normalizer(nn.Module):
    """Wrapper so state-dict keys read ``...normalizer.weight``."""

    def __init__(self, dim: int):
        super().__init__()
        self.normalizer = _InstanceNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.normalizer(x)


class _FeedForward(nn.Module):
    def __init__(self, embed_dim: int, hidden: int):
        super().__init__()
        self.W1 = nn.Linear(embed_dim, hidden)
        self.W2 = nn.Linear(hidden, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.W2(F.relu(self.W1(x)))


class _TransformerFFN(nn.Module):
    def __init__(self, embed_dim: int, hidden: int):
        super().__init__()
        self.ops = nn.ModuleDict(
            {
                "norm1": _Normalizer(embed_dim),
                "ffn": _FeedForward(embed_dim, hidden),
                "norm2": _Normalizer(embed_dim),
            }
        )

    def forward(self, x: torch.Tensor, x_old: torch.Tensor) -> torch.Tensor:
        x = self.ops["norm1"](x_old + x)
        return self.ops["norm2"](x + self.ops["ffn"](x))


class _AngleDistanceFusion(nn.Module):
    """Instance-conditioned bias fusion over pairwise distance and heading."""

    def __init__(self, embed_dim: int):
        super().__init__()
        self.dist_emb = nn.Sequential(
            nn.Linear(1, embed_dim), nn.ReLU(), nn.Linear(embed_dim, embed_dim)
        )
        self.angle_emb = nn.Sequential(
            nn.Linear(1, embed_dim), nn.ReLU(), nn.Linear(embed_dim, embed_dim)
        )
        self.gate = nn.Sequential(nn.Linear(embed_dim * 2, 1), nn.Sigmoid())
        self.out_lin = nn.Linear(embed_dim, 1)

    def forward(self, coords: torch.Tensor, cost_mat: torch.Tensor) -> torch.Tensor:
        delta = coords.unsqueeze(2) - coords.unsqueeze(1)
        angles = torch.atan2(delta[..., 1], delta[..., 0])
        dist_emb = self.dist_emb(cost_mat.unsqueeze(-1))
        angle_emb = self.angle_emb(angles.unsqueeze(-1))
        gate = self.gate(torch.cat([dist_emb, angle_emb], dim=-1))
        fused = gate * dist_emb + (1.0 - gate) * angle_emb
        return self.out_lin(fused).squeeze(-1)


class _AttentionFree(nn.Module):
    """Attention-free operator with an additive adaptive bias."""

    def __init__(self, dim: int):
        super().__init__()
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.project = nn.Linear(dim, dim)

    def forward(
        self,
        x: torch.Tensor,
        y: Optional[torch.Tensor] = None,
        adapt_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if y is None:
            y = x
        q = torch.sigmoid(self.to_q(x))
        k = torch.softmax(self.to_k(y), dim=1)
        v = self.to_v(y)
        bias = torch.softmax(adapt_bias, dim=-1)
        numerator = torch.exp(bias) @ (torch.exp(k) * v)
        denominator = torch.exp(bias) @ torch.exp(k)
        return self.project(q * (numerator / denominator))


class _EncodingBlock(nn.Module):
    def __init__(self, embed_dim: int, hidden: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1))
        self.attn_free = _AttentionFree(embed_dim)
        self.multi_head_combine = nn.Linear(embed_dim, embed_dim)
        self.angle_distance_fusion = _AngleDistanceFusion(embed_dim)
        self.feed_forward = _TransformerFFN(embed_dim, hidden)
        self.norm1 = _Normalizer(embed_dim)
        self.norm2 = _Normalizer(embed_dim)
        self.norm3 = _Normalizer(embed_dim)

    def forward(
        self,
        row_emb: torch.Tensor,
        col_emb: torch.Tensor,
        cost_mat: torch.Tensor,
        coords: torch.Tensor,
    ) -> torch.Tensor:
        row_emb = self.norm1(row_emb)
        col_emb = self.norm2(col_emb)
        bias = self.angle_distance_fusion(coords, cost_mat) * self.alpha
        out = self.attn_free(row_emb, y=col_emb, adapt_bias=bias)
        out = self.norm3(self.multi_head_combine(out))
        return self.feed_forward(out, row_emb)


class _EncodingLayer(nn.Module):
    def __init__(self, embed_dim: int, hidden: int):
        super().__init__()
        self.row_encoding_block = _EncodingBlock(embed_dim, hidden)
        self.col_encoding_block = _EncodingBlock(embed_dim, hidden)

    def forward(
        self,
        row_emb: torch.Tensor,
        col_emb: torch.Tensor,
        cost_mat: torch.Tensor,
        coords: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        row_out = self.row_encoding_block(row_emb, col_emb, cost_mat, coords)
        col_out = self.col_encoding_block(
            col_emb, row_emb, cost_mat.transpose(1, 2), coords
        )
        return row_out, col_out


class _ContextualGating(nn.Module):
    def __init__(self, embed_dim: int):
        super().__init__()
        self.gating_fc = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim * 2),
            nn.ReLU(),
            nn.Linear(embed_dim * 2, 1),
        )

    def forward(
        self, coord_feat: torch.Tensor, dist_feat: torch.Tensor
    ) -> torch.Tensor:
        gate = torch.sigmoid(
            self.gating_fc(torch.cat([coord_feat, dist_feat], dim=-1))
        )
        return gate * coord_feat + (1.0 - gate) * dist_feat


class _InitEmbedding(nn.Module):
    """Node embeddings from coordinates plus sampled pairwise distances.

    The reference samples a fixed ``sample_size`` neighbours per node, which
    presumes at least that many nodes. Small instances (a basin with a handful
    of targets) are common here, so the sampler degrades to "all other nodes"
    when the graph is smaller than the sample size; the distance columns are
    then repeated to keep the linear layer's input width unchanged.
    """

    def __init__(self, embed_dim: int, sample_size: int = 25):
        super().__init__()
        self.sample_size = sample_size
        self.init_embed = nn.Linear(2, embed_dim)
        self.row_embed = nn.Linear(sample_size, embed_dim)
        self.col_embed = nn.Linear(sample_size, embed_dim)
        self.gating_network_row = _ContextualGating(embed_dim)
        self.gating_network_col = _ContextualGating(embed_dim)

    def _neighbour_indices(
        self, distance: torch.Tensor, generator: torch.Generator
    ) -> torch.Tensor:
        batch, nodes, _ = distance.shape
        index = torch.arange(nodes, device=distance.device)
        probe = distance.clone()
        probe[:, index, index] = 1e6
        inverse = 1.0 / (probe + 1e-6)
        probs = (inverse / inverse.sum(dim=-1, keepdim=True)).reshape(
            batch * nodes, -1
        )
        if self.sample_size <= nodes:
            sampled = torch.multinomial(
                probs, self.sample_size, replacement=False, generator=generator
            )
        else:
            # Fewer nodes than the trained sample width: take every neighbour
            # and pad by repeating the sampled columns.
            sampled = probs.multinomial(
                nodes, replacement=False, generator=generator
            )
            pad = self.sample_size - nodes
            sampled = torch.cat([sampled, sampled[:, :1].repeat(1, pad)], dim=1)
        return sampled.reshape(batch, nodes, self.sample_size)

    def forward(
        self,
        locs: torch.Tensor,
        distance: torch.Tensor,
        generator: torch.Generator,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        node_embeddings = self.init_embed(locs)
        indices = self._neighbour_indices(distance, generator)
        row_emb = self.row_embed(distance.gather(2, indices).sort(dim=-1).values)
        col_emb = self.col_embed(
            distance.transpose(1, 2).gather(2, indices).sort(dim=-1).values
        )
        return (
            self.gating_network_row(node_embeddings, row_emb),
            self.gating_network_col(node_embeddings, col_emb),
        )


class _EncoderNet(nn.Module):
    def __init__(self, embed_dim: int, hidden: int, layers: int):
        super().__init__()
        self.layers = nn.ModuleList(
            [_EncodingLayer(embed_dim, hidden) for _ in range(layers)]
        )

    def forward(
        self,
        row_emb: torch.Tensor,
        col_emb: torch.Tensor,
        cost_mat: torch.Tensor,
        coords: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        for layer in self.layers:
            row_emb, col_emb = layer(row_emb, col_emb, cost_mat, coords)
        return row_emb, col_emb


class _Encoder(nn.Module):
    def __init__(
        self, embed_dim: int, hidden: int, layers: int, sample_size: int = 25
    ):
        super().__init__()
        self.init_embedding = _InitEmbedding(embed_dim, sample_size)
        self.net = _EncoderNet(embed_dim, hidden, layers)

    def forward(
        self,
        locs: torch.Tensor,
        distance: torch.Tensor,
        generator: torch.Generator,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        row_emb, col_emb = self.init_embedding(locs, distance, generator)
        return self.net(row_emb, col_emb, distance, locs)


class _PointerFFN(nn.Module):
    """Two-layer MLP named ``lins.{0,1}`` to match the checkpoint."""

    def __init__(self, embed_dim: int):
        super().__init__()
        self.lins = nn.ModuleList(
            [
                nn.Linear(embed_dim, embed_dim * 4),
                nn.Linear(embed_dim * 4, embed_dim),
            ]
        )
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lins[1](self.act(self.lins[0](x)))


class _PointerAttention(nn.Module):
    def __init__(self, embed_dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.project_out = nn.Linear(embed_dim, embed_dim, bias=False)
        self.ffn = _PointerFFN(embed_dim)

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, embed = x.shape
        return x.view(batch, length, self.heads, embed // self.heads).permute(
            0, 2, 1, 3
        )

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
            self._heads(query),
            self._heads(key),
            self._heads(value),
            attn_mask=attn_mask,
        )
        heads = heads.permute(0, 2, 1, 3).reshape(
            query.shape[0], query.shape[1], -1
        )
        glimpse = self.ffn(heads + query) + (heads + query)
        logits = torch.bmm(glimpse, logit_key.transpose(-2, -1)).squeeze(-2)
        return logits / math.sqrt(glimpse.size(-1))


class _ContextEmbedding(nn.Module):
    """Query context: placeholder on step 0, then first+current node."""

    def __init__(self, embed_dim: int):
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
            # The placeholder is a full step-context vector and goes through
            # the same projection as the gathered node embeddings.
            context = self.W_placeholder.unsqueeze(0).expand(
                embeddings.size(0), -1
            )
        else:
            picked = torch.stack([first_node, current_node], dim=-1)
            context = embeddings.gather(
                1, picked.unsqueeze(-1).expand(-1, -1, embeddings.size(-1))
            ).reshape(embeddings.size(0), -1)
        return self.project_context(context)


class _Decoder(nn.Module):
    def __init__(self, embed_dim: int, heads: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1))
        self.context_embedding = _ContextEmbedding(embed_dim)
        self.pointer = _PointerAttention(embed_dim, heads)
        self.project_node_embeddings = nn.Linear(
            embed_dim, 3 * embed_dim, bias=False
        )
        self.project_fixed_context = nn.Linear(embed_dim, embed_dim, bias=False)


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OrderingPolicyConfig:
    """Architecture constants, inferred from the checkpoint's tensor shapes.

    ``heads`` cannot be recovered from tensor shapes (attention is computed
    from unprojected embeddings), so it comes from the training configuration
    and is validated against ``embed_dim``.
    """

    embed_dim: int = 128
    hidden: int = 512
    layers: int = 6
    heads: int = 8
    sample_size: int = 25
    tanh_clipping: float = 10.0

    @classmethod
    def from_state_dict(
        cls, tensors: Dict[str, torch.Tensor]
    ) -> "OrderingPolicyConfig":
        try:
            embed = int(
                tensors["policy.encoder.init_embedding.init_embed.weight"].shape[0]
            )
            sample = int(
                tensors["policy.encoder.init_embedding.row_embed.weight"].shape[1]
            )
            first_layer = "policy.encoder.net.layers.0."
            hidden = int(
                tensors[first_layer + "row_encoding_block.feed_forward.ops.ffn.W1.weight"].shape[0]
            )
            layer_ids = {
                name.split(".")[4]
                for name in tensors
                if name.startswith("policy.encoder.net.layers.")
            }
        except KeyError as exc:
            raise CheckpointError(
                f"checkpoint is missing an expected encoder tensor: {exc}"
            ) from exc
        return cls(
            embed_dim=embed,
            hidden=hidden,
            layers=len(layer_ids),
            sample_size=sample,
        )


class OrderingPolicy(nn.Module):
    """Trained constructive policy for asymmetric ordering problems."""

    def __init__(self, config: OrderingPolicyConfig):
        super().__init__()
        if config.embed_dim % config.heads:
            raise ValueError(
                f"embed_dim {config.embed_dim} is not divisible by heads "
                f"{config.heads}"
            )
        self.config = config
        self.encoder = _Encoder(
            config.embed_dim, config.hidden, config.layers, config.sample_size
        )
        self.decoder = _Decoder(config.embed_dim, config.heads)

    @classmethod
    def from_checkpoint(
        cls, checkpoint_path: Path | str, **config_overrides
    ) -> "OrderingPolicy":
        tensors = load_state_dict(checkpoint_path)
        config = OrderingPolicyConfig.from_state_dict(tensors)
        if config_overrides:
            config = OrderingPolicyConfig(
                **{**config.__dict__, **config_overrides}
            )
        model = cls(config)
        model._load_policy_weights(tensors)
        model.eval()
        return model

    def _load_policy_weights(self, tensors: Dict[str, torch.Tensor]) -> None:
        stripped = {
            name[len("policy.") :]: value
            for name, value in tensors.items()
            if name.startswith("policy.")
        }
        if not stripped:
            raise CheckpointError("checkpoint contains no 'policy.*' tensors")
        result = self.load_state_dict(stripped, strict=False)
        if result.unexpected_keys:
            raise CheckpointError(
                "policy weights contain tensors this architecture does not use: "
                + ", ".join(sorted(result.unexpected_keys)[:8])
            )
        if result.missing_keys:
            raise CheckpointError(
                "policy weights do not cover this architecture; missing: "
                + ", ".join(sorted(result.missing_keys)[:8])
            )

    @torch.no_grad()
    def tour(
        self,
        cost_matrix: Sequence[Sequence[float]] | torch.Tensor,
        *,
        seed: int = 0,
        start: int = 0,
    ) -> List[int]:
        """Return a complete visit order over the nodes of ``cost_matrix``."""

        distance = torch.as_tensor(cost_matrix, dtype=torch.float32)
        if distance.dim() != 2 or distance.size(0) != distance.size(1):
            raise ValueError("cost_matrix must be square")
        nodes = int(distance.size(0))
        if nodes == 0:
            return []
        if nodes == 1:
            return [0]
        if not 0 <= int(start) < nodes:
            raise ValueError(f"start {start} is outside the {nodes} nodes")

        batch = distance.unsqueeze(0)
        low = batch.amin(dim=(-2, -1), keepdim=True)
        high = batch.amax(dim=(-2, -1), keepdim=True)
        normed = (batch - low) / (high - low + 1e-6)

        generator = torch.Generator()
        generator.manual_seed(int(seed))
        return self._decode(normed, nodes, generator, int(start))

    def _decode(
        self,
        distance: torch.Tensor,
        nodes: int,
        generator: torch.Generator,
        start: int,
    ) -> List[int]:
        # Coordinates only drive the heading-angle feature. For an abstract cost
        # matrix a circle layout is used: it is well-defined, deterministic, and
        # independent of the node numbering's spatial meaning.
        angles = torch.arange(nodes, dtype=torch.float32) * (
            2 * math.pi / nodes
        )
        locs = torch.stack(
            [torch.cos(angles), torch.sin(angles)], dim=-1
        ).unsqueeze(0)

        row_emb, col_emb = self.encoder(locs, distance, generator)
        glimpse_key, glimpse_val, logit_key = self.decoder.project_node_embeddings(
            col_emb
        ).chunk(3, dim=-1)

        # ``start`` is a genuine first node, not merely the attention context:
        # the tour is emitted as [start, ...] and the remaining steps choose
        # among the unvisited nodes.
        current = start
        visited = torch.zeros((1, nodes), dtype=torch.bool)
        visited[0, start] = True
        order: List[int] = [start]
        for step in range(nodes - 1):
            context = self.decoder.context_embedding(
                row_emb,
                torch.tensor([start]),
                torch.tensor([current]),
                step,
            ).unsqueeze(1)
            mask = ~visited
            logits = self.decoder.pointer(
                context, glimpse_key, glimpse_val, logit_key, mask
            )
            bias = self.decoder.alpha * distance[0, current].unsqueeze(0)
            logits = torch.log(torch.exp(logits - bias) + 1e-6)
            if self.config.tanh_clipping > 0:
                logits = torch.tanh(logits) * self.config.tanh_clipping
            logits = logits.masked_fill(~mask, float("-inf"))
            chosen = int(torch.argmax(logits, dim=-1).item())
            order.append(chosen)
            visited[0, chosen] = True
            current = chosen
        return order


def solve_order(
    cost_matrix: Sequence[Sequence[float]],
    checkpoint_path: Path | str,
    *,
    seed: int = 0,
) -> List[int]:
    """Load the policy and return one visit order over ``cost_matrix``."""

    return OrderingPolicy.from_checkpoint(checkpoint_path).tour(
        cost_matrix, seed=seed
    )
