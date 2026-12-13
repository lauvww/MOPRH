"""Joint policy: frozen AttnFreeNet encoder + pointer decoder + trained adapters.

Three parameter groups, kept separate on purpose:

* **pretrained** -- everything under ``encoder``/``decoder``, loaded strictly
  from ``checkpoints/ATSP/epoch_199.ckpt``. That checkpoint was trained for
  plain directed ordering and holds no execution-time weights, so nothing here
  claims it learned time.
* **adapter** -- ``adapter.feature_projection``, ``adapter.feature_bias`` and
  ``adapter.cost_weight``. New parameters with their own provenance and the only
  ones training may update.
* **frozen** -- pretrained tensors have ``requires_grad=False``. The adapter
  still receives gradients *through* them: the graph runs from the feature
  projection through the six encoder layers into the decoder, so freezing the
  weights does not sever credit assignment.

One autoregressive loop decides plans, direction variants and order together:
state is a :class:`JointState`, ``allowed_mask`` decides legality, and choosing
any unit of a plan commits that plan and marks its slot done. Plan choice and
mandatory-slot expansion are one transition, not three chained classifiers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...constraint_manager import (
    JointState,
    PlanStructure,
    advance,
    allowed_mask,
    initial_state,
    is_complete,
)
from .decoder import OrderingDecoder
from .encoder import OrderingEncoder
from .features import (
    FEATURE_DIM,
    build_node_features,
    node_positions_mm,
    normalized_initial,
    normalized_transition,
    standardize_positions,
    step_cost_tables,
)


@dataclass(frozen=True)
class RrncoArchitecture:
    """Architecture constants; the manifest declares them, not a guess."""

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


class MotionFeatureAdapter(nn.Module):
    """The only trained part: Unit features plus an explicit action-time bias.

    ``feature_projection`` injects feature content into the encoder's node
    embeddings before the frozen layers, so the encoder body itself consumes the
    declared facts. ``feature_bias`` adds a content term to the decoder logits.
    ``cost_weight`` is a softplus-parameterised positive scalar turning
    normalised action time into a logit penalty.
    """

    def __init__(self, embed_dim: int, feature_dim: int = FEATURE_DIM) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.feature_projection = nn.Sequential(
            nn.Linear(feature_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.feature_bias = nn.Sequential(
            nn.Linear(feature_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 1),
        )
        self.cost_weight = nn.Parameter(torch.tensor(2.0))
        self._deterministic_init()

    def _deterministic_init(self, seed: int = 20260526) -> None:
        """Initialise the adapter from a local generator.

        The adapter is the trained part, so its *starting* weights must not
        depend on whatever global RNG state happened to exist. Without this,
        two processes decoding the same problem would use two different
        untrained adapters and legitimately disagree, which would make every
        reported number unreproducible.
        """

        generator = torch.Generator()
        generator.manual_seed(int(seed))
        for module in (self.feature_projection[0], self.feature_projection[2], self.feature_bias[0], self.feature_bias[2]):
            fan_in = int(module.weight.size(1))
            bound = 1.0 / max(1.0, float(fan_in)) ** 0.5
            with torch.no_grad():
                module.weight.uniform_(-bound, bound, generator=generator)
                if module.bias is not None:
                    module.bias.zero_()

    def encode(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            self.feature_projection(features),
            self.feature_bias(features).squeeze(-1),
        )

    def cost_bias(self, normalized_action_cost: torch.Tensor) -> torch.Tensor:
        """``-softplus(w) * normalised_action_time``: dearer time, lower logit."""

        return -F.softplus(self.cost_weight) * normalized_action_cost


@dataclass
class EncodedInstance:
    """Everything one instance needs at decode time."""

    row: torch.Tensor
    glimpse_key: torch.Tensor
    glimpse_val: torch.Tensor
    logit_key: torch.Tensor
    transition_normalized: torch.Tensor
    initial_normalized: torch.Tensor
    step_cost: torch.Tensor
    initial_cost: torch.Tensor
    reference: float
    features: torch.Tensor
    #: Additive per-node logit term from the adapter's feature branch. It is
    #: kept out of ``logit_key`` so it stays exactly additive in the logits.
    node_bias: torch.Tensor

    @property
    def node_count(self) -> int:
        return int(self.row.size(1))


class RrncoJointPolicy(nn.Module):
    """Frozen RRNCO ordering network re-used as the joint decision policy."""

    def __init__(
        self, architecture: RrncoArchitecture, *, freeze_pretrained: bool = True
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
        self.adapter = MotionFeatureAdapter(architecture.embed_dim, FEATURE_DIM)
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

    # -- instance tensorisation ----------------------------------------------

    def prepare(
        self,
        problem,
        structure: PlanStructure,
        *,
        seed: int = 0,
        grad: bool = False,
    ) -> EncodedInstance:
        """Encode one instance once. A local generator makes it reproducible."""

        features = build_node_features(problem, structure).matrix
        positions = standardize_positions(node_positions_mm(problem))
        transition = normalized_transition(problem)
        initial = normalized_initial(problem)
        step_cost, initial_cost, reference = step_cost_tables(problem)
        generator = torch.Generator()
        generator.manual_seed(int(seed))

        def encode():
            # The reference encoder is built for a plain coordinate+distance
            # instance. The declared Unit features are added to both node
            # embeddings *before* the frozen layers, so the encoder body (not
            # only the decoder head) actually consumes them.
            row, col = self.encoder.init_embedding(
                positions.unsqueeze(0), transition.unsqueeze(0), generator
            )
            projected, node_bias = self.adapter.encode(features)
            row = row + projected.unsqueeze(0)
            col = col + projected.unsqueeze(0)
            row, col = self.encoder.net(
                row, col, transition.unsqueeze(0), positions.unsqueeze(0)
            )
            return (row, col, node_bias)

        if grad:
            row, col, node_bias = encode()
        else:
            with torch.no_grad():
                row, col, node_bias = encode()
        glimpse_key, glimpse_val, logit_key = self.decoder.project_nodes(col)
        return EncodedInstance(
            row=row,
            glimpse_key=glimpse_key,
            glimpse_val=glimpse_val,
            logit_key=logit_key,
            transition_normalized=transition,
            initial_normalized=initial,
            step_cost=step_cost,
            initial_cost=initial_cost,
            reference=float(reference),
            features=features,
            node_bias=node_bias,
        )

    # -- one decoder step -----------------------------------------------------

    def step_logits(
        self,
        encoded: EncodedInstance,
        problem,
        structure: PlanStructure,
        state: JointState,
        *,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """Masked logits over nodes, shape ``(node_count,)``.

        The order of operations is deliberate:

        1. the frozen pointer produces node logits from the step context;
        2. the reference decoder's step-cost subtraction and tanh clipping are
           applied, so the pretrained part behaves as it was trained;
        3. the adapter's cost bias is added *after* clipping, so declared time
           differences are never squashed by the tanh;
        4. illegal actions become ``-inf`` -- unreachable, not merely unlikely.
        """

        mask_np = allowed_mask(structure, problem, state)
        mask = torch.from_numpy(mask_np)
        if not bool(mask.any()):
            raise ValueError("no legal action remains; the rollout cannot continue")
        step = len(state.order)
        if step == 0:
            first = current = 0
        else:
            first = int(state.order[0])
            current = int(state.current)
        context = self.decoder.context_embedding(
            encoded.row,
            torch.tensor([first]),
            torch.tensor([current]),
            int(step),
        ).unsqueeze(1)
        raw = self.decoder.pointer(
            context,
            encoded.glimpse_key,
            encoded.glimpse_val,
            encoded.logit_key,
            mask.unsqueeze(0),
        ).squeeze(0)
        step_reference = (
            encoded.initial_normalized if step == 0
            else encoded.transition_normalized[current]
        )
        # The reference decoder subtracts the step cost before clipping. Its
        # ``log(exp(x) + 1e-6)`` form overflows for large raw logits and turns
        # the tanh gradient into NaN. Clamping the exponent at 20 is exactly
        # equivalent after ``tanh`` (which saturates well before that), so the
        # frozen part keeps its trained shape without the numerical hazard.
        shifted = torch.clamp(raw - self.decoder.alpha * step_reference, max=20.0)
        logits = torch.log(torch.exp(shifted) + 1e-6)
        if self.config.tanh_clipping > 0:
            logits = torch.tanh(logits) * self.config.tanh_clipping
        action_cost = (
            encoded.initial_cost if step == 0 else encoded.step_cost[current]
        )
        logits = logits + encoded.node_bias
        logits = logits + self.adapter.cost_bias(action_cost / encoded.reference)
        logits = torch.where(mask, logits, torch.full_like(logits, float("-inf")))
        return logits / float(temperature)

    # -- rollout --------------------------------------------------------------

    def rollout(
        self,
        problem,
        structure: PlanStructure,
        encoded: EncodedInstance,
        *,
        sample: bool = False,
        temperature: float = 1.0,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[JointState, torch.Tensor, List[int]]:
        """Decode one complete decision.

        Returns ``(state, log_probability, chosen_actions)``. ``sample`` chooses
        stochastically (training), otherwise greedily (inference). The loop ends
        when every chosen plan's slots have run; a dead end is an explicit error,
        never a silently truncated route.
        """

        state = initial_state(structure)
        log_probability = torch.zeros(())
        actions: List[int] = []
        while not is_complete(structure, state):
            logits = self.step_logits(
                encoded, problem, structure, state, temperature=temperature
            )
            log_probs = F.log_softmax(logits, dim=-1)
            if sample:
                chosen = int(
                    torch.multinomial(
                        log_probs.exp(),
                        1,
                        generator=generator,
                    ).item()
                )
            else:
                chosen = int(torch.argmax(logits).item())
            if state.current is not None and not problem.transition_feasible[
                state.current, chosen
            ]:
                raise ValueError(
                    f"selected an infeasible hop {state.current} -> {chosen}; the "
                    "action mask and the problem disagree"
                )
            log_probability = log_probability + log_probs[chosen]
            state = advance(
                structure, problem, state, chosen, log_probability=float(log_probs[chosen])
            )
            actions.append(chosen)
        return state, log_probability, actions
