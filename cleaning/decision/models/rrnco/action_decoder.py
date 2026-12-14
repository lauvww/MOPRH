"""Action decoder: action tokens, gated global/local fusion, state query.

This module owns the policy's per-step decision computation while reusing the
frozen decoder's node projection and pointer attention exactly once:

* **action tokens** -- each candidate action's embedding comes from
  ``adapter.action_embedding`` + ``adapter.local_motion_encoder``;
* **gated fusion** -- each action fuses its target's global representation(s)
  with its local relation representation through a trainable sigmoid gate
  (merge actions pool every source target);
* **state query** -- the adapter produces a query residual from the dynamic
  state facts (real pose, recent unit, unowned targets, pending slots/coverage,
  draft, accumulated cost), combined with the frozen context projection;
* the frozen pointer scores the fused actions against that state-conditioned
  query, and ``adapter.score_projection`` + ``adapter.cost_weight`` add content
  and cost terms.  Illegal actions are masked to ``-inf`` before sampling.

All new parameters stay under ``adapter.*``; the frozen ``decoder`` is never
registered a second time.
"""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...action_space.state_encoder import STATE_QUERY_DIM
from .features import StepActionInputs, state_query_tensor


class GatedGlobalLocalFusion(nn.Module):
    """Trainable sigmoid gate between global target and local action reps."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
            nn.Sigmoid(),
        )
        self.project = nn.Linear(dim, dim)

    def forward(self, global_state: torch.Tensor, local_state: torch.Tensor) -> torch.Tensor:
        gate = self.gate(torch.cat([global_state, local_state], dim=-1))
        fused = gate * global_state + (1.0 - gate) * local_state
        return self.project(fused)


class ActionDecoder:
    """Coordinates the frozen decoder tree with adapter-owned decision modules."""

    def __init__(self, frozen_decoder, adapter, architecture) -> None:
        self.decoder = frozen_decoder
        self.adapter = adapter
        self.architecture = architecture

    def fuse_global_local(
        self, encoded, inputs: StepActionInputs, local: torch.Tensor
    ) -> torch.Tensor:
        dim = encoded.target_global.size(-1)
        rows = []
        for index, target_indices in enumerate(inputs.action_target_indices):
            if target_indices:
                global_state = encoded.target_global[
                    torch.tensor(target_indices, dtype=torch.long, device=encoded.device)
                ].mean(dim=0)
            else:
                global_state = torch.zeros(
                    (dim,), device=encoded.device, dtype=local.dtype
                )
            rows.append(self.adapter.gated_fusion(global_state, local[index]))
        return torch.stack(rows, dim=0)

    def state_query(self, encoded, context) -> torch.Tensor:
        query = state_query_tensor(
            context, reference_cost_s=encoded.reference_cost_s, device=encoded.device
        )
        residual = self.adapter.state_query_projection(query)
        if context.current_node is None:
            base = self.decoder.context_embedding.project_context(
                self.decoder.context_embedding.W_placeholder.to(residual.dtype).unsqueeze(0)
            ).squeeze(0)
        else:
            mean_state = encoded.node_embeddings.mean(dim=0)
            pair = torch.cat([mean_state, residual], dim=-1)
            base = self.decoder.context_embedding.project_context(
                pair.unsqueeze(0)
            ).squeeze(0)
        return base + residual

    def logits(
        self, encoded, context, inputs: StepActionInputs, mask, local: torch.Tensor
    ) -> torch.Tensor:
        device = encoded.device
        fused = self.fuse_global_local(encoded, inputs, local)
        query = self.state_query(encoded, context)
        alpha = self.decoder.alpha.to(local.dtype)

        # Re-use the frozen decoder's node projection (once) on fused actions.
        glimpse_key, glimpse_val, logit_key = self.decoder.project_nodes(
            fused.unsqueeze(0)
        )
        attention_mask = mask.unsqueeze(0)
        raw = self.decoder.pointer(
            query.view(1, 1, -1),
            glimpse_key,
            glimpse_val,
            logit_key,
            attention_mask,
        ).squeeze(0).squeeze(0)
        shifted = torch.clamp(raw - alpha * 0.0, max=20.0)
        logits = torch.log(torch.exp(shifted) + 1e-6)
        if self.architecture.tanh_clipping > 0:
            logits = torch.tanh(logits) * self.architecture.tanh_clipping
        logits = logits + self.adapter.score_projection(fused).squeeze(-1)
        reference = max(float(encoded.reference_cost_s), 1e-6)
        logits = logits + self.adapter.cost_bias(inputs.step_costs_px / reference)
        return torch.where(mask, logits, torch.full_like(logits, float("-inf")))
