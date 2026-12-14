"""Joint motion policy: frozen RRNCO encoder/decoder + trained adapter.

Parameter groups:

* **pretrained** (frozen, data-read only) -- ``encoder.*`` and ``decoder.*`` from
  the pinned checkpoint ``checkpoints/ATSP/epoch_199.ckpt`` (3,379,495 params);
* **adapter** -- every trainable module:
  ``adapter.static_node_projection``, ``adapter.local_motion_encoder``,
  ``adapter.gated_fusion``, ``adapter.local_motion_encoder``,
  ``adapter.state_query_projection``, ``adapter.score_projection``,
  ``adapter.cost_weight``.  All are updated by one optimizer.

One rollout step:

1. static global context is encoded **once** per instance/optimizer update by the
   frozen encoder from the original candidate graph (millimetre coordinates and
   directed geometric relation); per-target global representations are pooled
   once and shared across the K rollouts of that update;
2. for the current context's legal actions: local action features and local
   relation edges feed ``adapter.local_motion_encoder`` (128-dim, two layers);
3. each action fuses its target global representation(s) with its local
   representation via a trainable sigmoid gate (merge actions pool all source
   targets);
4. fused actions enter the frozen decoder's node projection and pointer
   attention through a state-conditioned query: the adapter produces a query
   residual from the dynamic state query (real pose, recent unit, remaining
   work/coverage, draft, accumulated cost) and combines it with the frozen
   context embedding, then the frozen pointer scores fused actions against that
   query.  State therefore changes *relative* action probabilities, never one
   scalar added to all logits;
5. masked illegal actions are ``-inf`` before sampling.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ...constraint_manager import (
    component_parameter_records,
    finish_is_legal,
    legal_geometry_actions,
    legal_next_unit_actions,
    legal_organization_actions,
    legal_primitive_actions,
)
from ...action_space.action_schema import ActionKind, NUM_ACTION_KINDS
from ...action_space.state_encoder import (
    LOCAL_ACTION_DIM,
    LOCAL_MOTION_EMBED_DIM,
    LOCAL_RELATION_DIM,
    STATE_QUERY_DIM,
)
from ...planning_context import PlanningContext
from ...action_space.action_generator import build_action_space
from ...action_space.action_mask import context_action_mask
from ...action_space.action_executor import apply_action
from ....primitives.parametric.program import GeometryProbeCache
from .decoder import OrderingDecoder
from .encoder import OrderingEncoder
from .features import (
    STATIC_NODE_DIM,
    StaticGraphTensors,
    StepActionInputs,
    build_static_graph,
    state_query_tensor,
    step_action_inputs,
)
from .action_decoder import ActionDecoder, GatedGlobalLocalFusion
from .local_motion_encoder import LocalMotionEncoder


@dataclass(frozen=True)
class RrncoArchitecture:
    """Architecture constants declared by the checkpoint manifest."""

    embed_dim: int = 128
    encoder_layers: int = 6
    hidden: int = 512
    heads: int = 8
    sample_size: int = 25
    tanh_clipping: float = 10.0

    @classmethod
    def from_manifest(cls, manifest: Dict[str, object]) -> "RrncoArchitecture":
        architecture = dict(manifest.get("architecture", {}))
        keys = ("embed_dim", "encoder_layers", "hidden", "heads", "sample_size")
        missing = [key for key in keys if key not in architecture]
        if missing:
            raise ValueError(f"checkpoint manifest lacks architecture keys: {missing}")
        return cls(**{key: int(architecture[key]) for key in keys})

    def validate(self) -> None:
        if self.embed_dim % self.heads:
            raise ValueError(
                f"embed_dim {self.embed_dim} is not divisible by heads {self.heads}"
            )


class MotionAdapter(nn.Module):
    """All trainable parameters of the joint policy, registered under adapter.*."""

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.static_node_projection = nn.Sequential(
            nn.Linear(STATIC_NODE_DIM, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.local_motion_encoder = LocalMotionEncoder(
            dim=embed_dim,
            action_dim=LOCAL_ACTION_DIM,
            relation_dim=LOCAL_RELATION_DIM,
            kind_count=NUM_ACTION_KINDS,
        )
        self.gated_fusion = GatedGlobalLocalFusion(embed_dim)
        self.state_query_projection = nn.Sequential(
            nn.Linear(STATE_QUERY_DIM, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.score_projection = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 1),
        )
        self.cost_weight = nn.Parameter(torch.tensor(2.0))
        self._deterministic_init()

    def _deterministic_init(self, seed: int = 20260526) -> None:
        generator = torch.Generator()
        generator.manual_seed(int(seed))
        linear_layers = [
            self.static_node_projection[0],
            self.static_node_projection[2],
            self.state_query_projection[0],
            self.state_query_projection[2],
            self.score_projection[0],
            self.score_projection[2],
            self.local_motion_encoder.action_projection[0],
            self.local_motion_encoder.action_projection[2],
        ]
        for layer in self.local_motion_encoder.layers:
            linear_layers.extend(
                [
                    layer.message[0],
                    layer.message[2],
                    layer.update[0],
                    layer.update[2],
                ]
            )
        linear_layers.extend(
            [
                self.gated_fusion.gate[0],
                self.gated_fusion.gate[2],
                self.gated_fusion.project,
            ]
        )
        for module in linear_layers:
            fan_in = int(module.weight.size(1))
            bound = 1.0 / max(1.0, float(fan_in)) ** 0.5
            with torch.no_grad():
                module.weight.uniform_(-bound, bound, generator=generator)
                if module.bias is not None:
                    module.bias.zero_()
        with torch.no_grad():
            self.local_motion_encoder.action_embedding.weight.uniform_(
                -1.0, 1.0, generator=generator
            )

    def cost_bias(self, normalized_action_cost: torch.Tensor) -> torch.Tensor:
        return -F.softplus(self.cost_weight) * normalized_action_cost


@dataclass
class EncodedInstance:
    """Static global context encoded once and shared by one update's rollouts."""

    node_embeddings: torch.Tensor
    glimpse_key: torch.Tensor
    glimpse_val: torch.Tensor
    logit_key: torch.Tensor
    target_global: torch.Tensor
    target_ids: Tuple[str, ...]
    positions_mm: torch.Tensor
    reference_cost_s: float

    @property
    def device(self) -> torch.device:
        return self.node_embeddings.device

    @property
    def node_count(self) -> int:
        return int(self.node_embeddings.size(0))


class RrncoJointPolicy(nn.Module):
    """Frozen RRNCO network re-used as the single joint motion policy."""

    def __init__(
        self,
        architecture: RrncoArchitecture,
        *,
        freeze_pretrained: bool = True,
    ) -> None:
        super().__init__()
        architecture.validate()
        self.config = architecture
        self.encoder = OrderingEncoder(
            architecture.embed_dim,
            architecture.hidden,
            architecture.encoder_layers,
            architecture.sample_size,
        )
        self.decoder = OrderingDecoder(architecture.embed_dim, architecture.heads)
        self.adapter = MotionAdapter(architecture.embed_dim)
        self.action_decoder = ActionDecoder(self.decoder, self.adapter, architecture)
        if freeze_pretrained:
            for parameter in self.pretrained_parameters():
                parameter.requires_grad_(False)

    # -- parameter provenance -------------------------------------------------

    def pretrained_parameters(self) -> List[nn.Parameter]:
        return list(self.encoder.parameters()) + list(self.decoder.parameters())

    def adapter_parameters(self) -> List[nn.Parameter]:
        return list(self.adapter.parameters())

    def adapter_parameter_count(self) -> int:
        return int(sum(parameter.numel() for parameter in self.adapter_parameters()))

    def pretrained_parameter_count(self) -> int:
        return int(sum(parameter.numel() for parameter in self.pretrained_parameters()))

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def action_generator(self, seed: int) -> torch.Generator:
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        return generator

    @staticmethod
    def _encoder_generator(seed: int) -> torch.Generator:
        generator = torch.Generator()
        generator.manual_seed(int(seed))
        return generator

    # -- static global context ------------------------------------------------

    def encode_static(
        self,
        problem,
        *,
        seed: int = 0,
        grad: bool = False,
    ) -> EncodedInstance:
        """Encode the static declaration graph once; share within one update."""

        graph = build_static_graph(problem)
        device = self.device
        coords = graph.coords.to(device)
        relation = graph.relation_matrix.to(device)
        features = graph.node_features.to(device)
        if coords.size(0) == 0:
            # A legal empty task (zero targets) carries no candidate node. The
            # encoder cannot embed an empty graph, so a sentinel zero node is
            # used only to keep the tensor shapes valid; rollout checks the
            # context directly and completes without any policy step.
            coords = torch.zeros((1, 2), dtype=coords.dtype, device=device)
            relation = torch.zeros((1, 1), dtype=relation.dtype, device=device)
            features = torch.zeros((1, features.size(1)), dtype=features.dtype, device=device)

        def encode():
            row, col = self.encoder.init_embedding(
                coords.unsqueeze(0), relation.unsqueeze(0), self._encoder_generator(seed)
            )
            projected = self.adapter.static_node_projection(features).unsqueeze(0)
            row = row + projected
            col = col + projected
            row, col = self.encoder.net(
                row, col, relation.unsqueeze(0), coords.unsqueeze(0)
            )
            return row, col

        if grad:
            row, col = encode()
        else:
            with torch.no_grad():
                row, col = encode()
        glimpse_key, glimpse_val, logit_key = self.decoder.project_nodes(col)
        node_embeddings = col.squeeze(0)
        if graph.target_ids:
            target_global = _pool_target_representations(
                node_embeddings,
                graph.node_target_indices,
                graph.target_ids,
                problem,
                device,
            )
        else:
            target_global = node_embeddings.new_zeros((0, node_embeddings.size(-1)))
        return EncodedInstance(
            node_embeddings=node_embeddings,
            glimpse_key=glimpse_key,
            glimpse_val=glimpse_val,
            logit_key=logit_key,
            target_global=target_global,
            target_ids=graph.target_ids,
            positions_mm=coords,
            reference_cost_s=_reference_step_cost(problem),
        )

    def new_context(
        self,
        problem,
        *,
        seed: int = 0,
        probe: Optional[GeometryProbeCache] = None,
    ) -> PlanningContext:
        from ...cost_model import ExecutionCostModel
        from ....primitives.parametric import ToolProfile

        domain = getattr(problem, "planning_domain", None)
        if domain is None:
            raise ValueError("the decision problem carries no planning_domain")
        profile = dict(problem.metadata.get("tool_profile", {}))
        tool_profile = ToolProfile.from_dict(
            {
                "radius_px": float(profile.get("effective_coverage_diameter_px", 0.0)) / 2.0,
                "spacing_px": float(profile.get("route_spacing_px", 0.0)),
                "turn_threshold_deg": float(profile.get("turn_threshold_deg", 30.0)),
            }
        )
        cost_model = problem.cost_model
        if cost_model is None:
            raise ValueError("the decision problem carries no cost model")
        if probe is None:
            from ....primitives.parametric.program import shared_probe_cache

            probe = shared_probe_cache(domain, tool_profile)
        return PlanningContext(
            domain=domain,
            problem=problem,
            cost_model=cost_model,
            tool_profile=tool_profile,
            initial_pose=problem.initial_pose,
            seed=int(seed),
            probe=probe,
        )

    # -- one policy step ------------------------------------------------------

    def step_logits(
        self,
        encoded: EncodedInstance,
        context: PlanningContext,
    ) -> Tuple[torch.Tensor, List[Any]]:
        """Logits over the context's legal actions, and the action list."""

        device = encoded.device
        space = build_action_space(context)
        mask = context_action_mask(context, space).mask
        actions = list(space.actions)
        if not actions:
            raise ValueError("no legal action remains; the rollout cannot continue")
        inputs = step_action_inputs(context, actions, device=device)
        local = self.adapter.local_motion_encoder(
            inputs.action_features,
            inputs.edge_index,
            inputs.edge_features,
            inputs.action_kinds,
        )
        mask_tensor = torch.as_tensor(mask, dtype=torch.bool, device=device)
        logits = self.action_decoder.logits(
            encoded, context, inputs, mask_tensor, local
        )
        return logits, actions

    def _state_query(self, encoded: EncodedInstance, context: PlanningContext) -> torch.Tensor:
        return self.action_decoder.state_query(encoded, context)

    # -- rollout --------------------------------------------------------------

    def rollout(
        self,
        problem,
        encoded: EncodedInstance,
        *,
        sample: bool = False,
        temperature: float = 1.0,
        generator: Optional[torch.Generator] = None,
        seed: int = 0,
        probe: Optional[GeometryProbeCache] = None,
        context: Optional[PlanningContext] = None,
        return_trace: bool = False,
        collect_stats: bool = False,
    ):
        """Run one complete joint rollout from organisation to execution order.

        The same rollout serves training (``sample=True``, gradients kept), greedy
        inference (``sample=False``) and validation; only sampling and gradient
        retention differ.
        """

        context = context if context is not None else self.new_context(
            problem, seed=seed, probe=probe
        )
        log_probability = torch.zeros((), device=encoded.device)
        entropy = torch.zeros((), device=encoded.device)
        entropy_sum = torch.zeros((), device=encoded.device)
        decision_steps = 0
        action_records: List[Dict[str, Any]] = []
        sampled_counts: Dict[str, int] = {}
        greedy_counts: Dict[str, int] = {}
        logp_by_kind: Dict[str, float] = {}
        steps = 0
        if not (float(temperature) > 0.0):
            raise ValueError(f"sampling temperature must be positive, got {temperature!r}")
        while not context.is_complete():
            logits, actions = self.step_logits(encoded, context)
            logits = logits / float(temperature)
            log_probs = F.log_softmax(logits, dim=-1)
            probs = log_probs.exp()
            legal_count = int(torch.as_tensor(np_isfinite_mask(logits)).sum().item())
            if legal_count == 0:
                raise ValueError("no legal action remains; the rollout cannot continue")
            if legal_count == 1:
                chosen = int(torch.argmax(logits).item())
                chosen_logp = torch.zeros((), device=encoded.device)
                step_entropy = torch.zeros((), device=encoded.device)
            else:
                step_entropy = -(probs * log_probs.clamp_min(-1e30)).sum()
                entropy_sum = entropy_sum + step_entropy
                decision_steps += 1
                if sample:
                    if generator is None:
                        raise ValueError("sample=True requires a generator on the policy's device")
                    chosen = int(
                        torch.multinomial(probs, 1, generator=generator).item()
                    )
                else:
                    chosen = int(torch.argmax(logits).item())
                chosen_logp = log_probs[chosen]
                entropy = entropy + step_entropy
                kind_name = actions[chosen].kind.value
                logp_by_kind[kind_name] = logp_by_kind.get(kind_name, 0.0) + float(
                    chosen_logp.detach()
                )
            log_probability = log_probability + chosen_logp
            chosen_action = actions[chosen]
            key = chosen_action.kind.value
            if sample:
                sampled_counts[key] = sampled_counts.get(key, 0) + 1
            else:
                greedy_counts[key] = greedy_counts.get(key, 0) + 1
            action_records.append(chosen_action.as_dict())
            apply_action(context, chosen_action)
            steps += 1
            if steps > 50000:  # pragma: no cover - structural guard
                raise ValueError(
                    "the rollout ran longer than the action bound; the mask does not "
                    "consume state"
                )
        if context.pending_slots() or context.draft is not None or not context.all_targets_owned():
            raise ValueError("rollout ended before all targets were owned and all mandatory slots ran")
        # A completed rollout records its single deterministic FINISH action
        # (log-probability 0, zero entropy, not a random decision step).
        finish_action = build_finish_action()
        action_records.append(finish_action.as_dict())
        if sample:
            finish_key = finish_action.kind.value
            sampled_counts[finish_key] = sampled_counts.get(finish_key, 0) + 1
        else:
            finish_key = finish_action.kind.value
            greedy_counts[finish_key] = greedy_counts.get(finish_key, 0) + 1
        logp_by_kind.setdefault(finish_action.kind.value, 0.0)
        apply_action(context, finish_action)
        result = {
            "context": context,
            "log_probability": log_probability,
            "entropy": entropy,
            "mean_entropy": (
                entropy_sum / decision_steps if decision_steps else torch.zeros((), device=encoded.device)
            ),
            "actions": action_records,
            "decision_steps": decision_steps,
        }
        if collect_stats:
            result["action_counts"] = sampled_counts if sample else greedy_counts
            result["logp_by_kind"] = logp_by_kind
        return result


def np_isfinite_mask(logits: torch.Tensor) -> np.ndarray:
    return logits.detach().isfinite().cpu().numpy()


def _pool_target_representations(
    node_embeddings: torch.Tensor,
    node_target_indices: Sequence[int],
    target_ids: Sequence[str],
    problem,
    device: torch.device,
) -> torch.Tensor:
    """Pool original-candidate node representations per original target.

    Uses a simple masked mean over the declared candidate nodes of each target;
    targets with no posed candidate nodes fall back to the mean of all nodes so
    every target has a finite global representation.
    """

    dim = node_embeddings.size(-1)
    target_count = len(target_ids)
    rows: List[torch.Tensor] = []
    index_tensor = torch.tensor(
        list(node_target_indices), dtype=torch.long, device=device
    ) if node_target_indices else torch.zeros((0,), dtype=torch.long, device=device)
    overall_mean = node_embeddings.mean(dim=0)
    for target_index in range(target_count):
        mask = index_tensor == target_index
        if bool(mask.any()):
            rows.append(node_embeddings[mask].mean(dim=0))
        else:
            rows.append(overall_mean)
    return torch.stack(rows, dim=0)


def _reference_step_cost(problem) -> float:
    values = [float(node.internal_cost_s) for node in getattr(problem, "nodes", ())]
    transitions = getattr(problem, "transition_cost_s", None)
    if transitions is not None and getattr(transitions, "size", 0):
        positive = transitions[transitions > 0]
        if positive.size:
            values.extend(float(value) for value in positive.reshape(-1)[:4096])
    if not values:
        return 1.0
    values.sort()
    return max(float(values[len(values) // 2]), 1e-6)


def build_finish_action():
    from ...action_space.action_schema import Action, FinishSelection

    return Action(
        index=0,
        payload=FinishSelection(choice_id="finish", value="complete"),
    )
