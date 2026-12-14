"""The AttnFreeNet encoder, reimplemented inside MORPH from ``torch.nn`` primitives.

Module and attribute names are chosen so that the state-dict keys of
``RrncoPolicy`` (see :mod:`network`) match the pinned checkpoint exactly; the
weight tensors are read as data and never accompanied by training code.

What the encoder consumes is a *real* instance, not a placeholder graph:

* ``coords`` -- node positions in millimetres, derived from the units' entry and
  exit poses. A circle layout would reintroduce a fictitious feature the
  geometry never had, so the caller must supply real coordinates.
* ``cost`` -- the directed transition-cost matrix, already min-max normalised.
  Because it is asymmetric, the row block uses ``cost`` and the column block
  uses ``cost.T``; neither direction is silently symmetrised.

The block structure below follows the checkpoint's tensor names, not a paper.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class InstanceNorm(nn.Module):
    """Normalisation over the node axis, affine, no running statistics."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, unbiased=False, keepdim=True)
        return self.weight * (x - mean) / torch.sqrt(var + self.eps) + self.bias


class Normalizer(nn.Module):
    """Wrapper so checkpoint keys read ``...normalizer.weight``."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.normalizer = InstanceNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.normalizer(x)


class FeedForward(nn.Module):
    def __init__(self, embed_dim: int, hidden: int) -> None:
        super().__init__()
        self.W1 = nn.Linear(embed_dim, hidden)
        self.W2 = nn.Linear(hidden, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.W2(F.relu(self.W1(x)))


class TransformerFFN(nn.Module):
    def __init__(self, embed_dim: int, hidden: int) -> None:
        super().__init__()
        self.ops = nn.ModuleDict(
            {
                "norm1": Normalizer(embed_dim),
                "ffn": FeedForward(embed_dim, hidden),
                "norm2": Normalizer(embed_dim),
            }
        )

    def forward(self, x: torch.Tensor, x_old: torch.Tensor) -> torch.Tensor:
        x = self.ops["norm1"](x_old + x)
        return self.ops["norm2"](x + self.ops["ffn"](x))


class AngleDistanceFusion(nn.Module):
    """Instance-conditioned gate between the cost channel and the heading channel."""

    def __init__(self, embed_dim: int) -> None:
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


class AttentionFree(nn.Module):
    """Attention-free operator with an additive, instance-conditioned bias."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.project = nn.Linear(dim, dim)

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor | None = None,
        adapt_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if y is None:
            y = x
        if adapt_bias is None:
            raise ValueError("AttentionFree requires an additive adaptive bias")
        q = torch.sigmoid(self.to_q(x))
        k = torch.softmax(self.to_k(y), dim=1)
        v = self.to_v(y)
        bias = torch.softmax(adapt_bias, dim=-1)
        numerator = torch.exp(bias) @ (torch.exp(k) * v)
        denominator = torch.exp(bias) @ torch.exp(k)
        return self.project(q * (numerator / denominator))


class EncodingBlock(nn.Module):
    def __init__(self, embed_dim: int, hidden: int) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1))
        self.attn_free = AttentionFree(embed_dim)
        self.multi_head_combine = nn.Linear(embed_dim, embed_dim)
        self.angle_distance_fusion = AngleDistanceFusion(embed_dim)
        self.feed_forward = TransformerFFN(embed_dim, hidden)
        self.norm1 = Normalizer(embed_dim)
        self.norm2 = Normalizer(embed_dim)
        self.norm3 = Normalizer(embed_dim)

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


class EncodingLayer(nn.Module):
    def __init__(self, embed_dim: int, hidden: int) -> None:
        super().__init__()
        self.row_encoding_block = EncodingBlock(embed_dim, hidden)
        self.col_encoding_block = EncodingBlock(embed_dim, hidden)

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


class ContextualGating(nn.Module):
    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.gating_fc = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim * 2),
            nn.ReLU(),
            nn.Linear(embed_dim * 2, 1),
        )

    def forward(self, coord_feat: torch.Tensor, dist_feat: torch.Tensor) -> torch.Tensor:
        gate = torch.sigmoid(self.gating_fc(torch.cat([coord_feat, dist_feat], dim=-1)))
        return gate * coord_feat + (1.0 - gate) * dist_feat


class InitEmbedding(nn.Module):
    """Node embeddings from coordinates plus a sample of pairwise distances.

    The checkpoint was trained with ``sample_size`` sampled neighbours per node.
    A basin often has fewer nodes than that, so the sampler degrades to "all
    other nodes" and repeats columns to keep the linear layer's width unchanged.
    A local ``torch.Generator`` makes the sampling reproducible, which the
    reference implementation's global RNG did not.
    """

    def __init__(self, embed_dim: int, sample_size: int = 25) -> None:
        super().__init__()
        self.sample_size = int(sample_size)
        self.init_embed = nn.Linear(2, embed_dim)
        self.row_embed = nn.Linear(self.sample_size, embed_dim)
        self.col_embed = nn.Linear(self.sample_size, embed_dim)
        self.gating_network_row = ContextualGating(embed_dim)
        self.gating_network_col = ContextualGating(embed_dim)

    def _neighbour_indices(self, distance: torch.Tensor, generator: torch.Generator):
        batch, nodes, _ = distance.shape
        index = torch.arange(nodes, device=distance.device)
        probe = distance.clone()
        probe[:, index, index] = 1e6
        inverse = 1.0 / (probe + 1e-6)
        probs = (inverse / inverse.sum(dim=-1, keepdim=True)).reshape(batch * nodes, -1)
        # The sample is drawn on the CPU copy so the frozen encoder receives the
        # *same* neighbourhood regardless of the compute device: CUDA's RNG and
        # CPU's RNG do not produce the same stream from the same seed, and the
        # encoder's input must not depend on where the weights happen to live.
        probs_cpu = probs.detach().to("cpu")
        if generator.device.type != "cpu":
            raise ValueError("the neighbour sampler requires a CPU generator")
        if self.sample_size <= nodes:
            sampled = torch.multinomial(
                probs_cpu, self.sample_size, replacement=False, generator=generator
            )
        else:
            sampled = torch.multinomial(probs_cpu, nodes, replacement=False, generator=generator)
            pad = self.sample_size - nodes
            sampled = torch.cat([sampled, sampled[:, :1].repeat(1, pad)], dim=1)
        return sampled.to(distance.device).reshape(batch, nodes, self.sample_size)

    def forward(
        self,
        coords: torch.Tensor,
        distance: torch.Tensor,
        generator: torch.Generator,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        node_embeddings = self.init_embed(coords)
        indices = self._neighbour_indices(distance, generator)
        row_emb = self.row_embed(distance.gather(2, indices).sort(dim=-1).values)
        col_emb = self.col_embed(
            distance.transpose(1, 2).gather(2, indices).sort(dim=-1).values
        )
        return (
            self.gating_network_row(node_embeddings, row_emb),
            self.gating_network_col(node_embeddings, col_emb),
        )


class EncoderNet(nn.Module):
    def __init__(self, embed_dim: int, hidden: int, layers: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [EncodingLayer(embed_dim, hidden) for _ in range(layers)]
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


class OrderingEncoder(nn.Module):
    """The checkpoint's ``encoder`` sub-tree, name for name."""

    def __init__(
        self, embed_dim: int, hidden: int, layers: int, sample_size: int = 25
    ) -> None:
        super().__init__()
        self.init_embedding = InitEmbedding(embed_dim, sample_size)
        self.net = EncoderNet(embed_dim, hidden, layers)

    def forward(
        self,
        coords: torch.Tensor,
        distance: torch.Tensor,
        generator: torch.Generator,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        row_emb, col_emb = self.init_embedding(coords, distance, generator)
        return self.net(row_emb, col_emb, distance, coords)
