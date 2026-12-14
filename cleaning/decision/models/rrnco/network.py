"""Joint policy: frozen AttnFreeNet encoder + pointer decoder + trained adapters.

Three parameter groups, kept separate on purpose:

* **pretrained** -- everything under ``encoder``/``decoder``, loaded strictly
  from ``checkpoints/ATSP/epoch_199.ckpt``. That checkpoint was trained for
  plain directed ordering and holds no execution-time weights, so nothing here
  claims it learned time.
* **adapter** -- ``adapter.feature_projection``, ``adapter.feature_bias`` and
  ``adapter.cost_weight`` plus the parametric extension
  (``adapter.action_type_embedding``, ``adapter.geometry_parameter_encoder``,
  ``adapter.state_projection``). New parameters with their own provenance and
  the only ones training may update.
* **frozen** -- pretrained tensors have ``requires_grad=False``. The adapter
  still receives gradients *through* them: the graph runs from the feature
  projection through the six encoder layers into the decoder, so freezing the
  weights does not sever credit assignment.

One autoregressive loop decides plans, direction variants and order together:
state is a :class:`JointState`, ``allowed_mask`` decides legality, and choosing
any unit of a plan commits that plan and marks its slot done. Plan choice and
mandatory-slot expansion are one transition, not three chained classifiers.

Parametric geometry extension (compatibility rule)
--------------------------------------------------

The parametric work adds a *second* feature path rather than widening the first
one:

* ``feature_projection`` still takes exactly the 22 node columns
  (``NODE_FEATURE_DIM``). Its weight shapes, its name and its meaning are
  untouched, so **an adapter checkpoint trained before the extension loads with
  zero migration** -- and because every new parameter is initialised to zero
  output, a legacy adapter produces *numerically identical logits* in the new
  model. That is asserted in the test suite, not promised here.
* ``action_type_embedding`` consumes the action-type one-hot block.
* ``geometry_parameter_encoder`` consumes the static geometry block (axis,
  start side, travel direction, strip order, decomposition, merge, family,
  option count, chosen coverage).
* ``state_projection`` consumes the four dynamic scalars (remaining work,
  committed groups, cost quantile, step fraction) and adds one scalar to every
  logit, because those facts change every step while the frozen encoder runs
  once.

Each declared feature column is therefore consumed by exactly one branch, so no
column is silently ignored and no branch needs a migration path.

Device handling is explicit, because the declared data arrives as numpy/masks
while the network may live on a GPU. ``prepare`` places every tensor it builds
on the policy's own device, ``step_logits`` builds its mask and index tensors
there, and ``rollout`` keeps its generator and accumulator on that device.
Nothing about the arithmetic changes: the same operations run in the same order.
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
from ...action_space.action_schema import NUM_ACTION_KINDS
from ...action_space.state_encoder import (
    GEOMETRY_DYNAMIC_DIM,
    GEOMETRY_STATIC_DIM,
    build_dynamic_block,
)
from .decoder import OrderingDecoder
from .encoder import OrderingEncoder
from .features import (
    ACTION_KIND_FEATURE_DIM,
    NODE_FEATURE_DIM,
    build_node_features,
    build_parametric_node_features,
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
    """The only trained part: node features, geometry features, action-time bias.

    Four branches, one per declared fact group, and none of them shares a weight
    with another:

    * ``feature_projection`` (22 -> embed -> embed) injects the *node* columns;
    * ``feature_bias`` (22 -> embed -> 1) adds a per-node content term to the
      decoder logits;
    * ``cost_weight`` turns normalised action time into a logit penalty;
    * ``action_type_embedding`` + ``geometry_parameter_encoder`` +
      ``state_projection`` consume the parametric block appended after the 22
      node columns.

    The geometry branches are initialised to *zero output* (their last linear
    layers start at zero weight and zero bias). That is not a cosmetic choice: it
    makes a checkpoint trained before the extension reproduce its old logits
    exactly, because the added terms are identically zero until training moves
    them. ``tests/decision/test_models.py`` asserts that equality numerically.
    """

    def __init__(
        self,
        embed_dim: int,
        feature_dim: int = NODE_FEATURE_DIM,
        *,
        geometry_hidden: int = 64,
        state_hidden: int = 32,
    ) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.geometry_static_dim = GEOMETRY_STATIC_DIM
        self.geometry_dynamic_dim = GEOMETRY_DYNAMIC_DIM
        self.action_kind_count = NUM_ACTION_KINDS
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

        # -- parametric geometry extension (separate branches, zero output) ---
        self.action_type_embedding = nn.Embedding(NUM_ACTION_KINDS, embed_dim)
        self.geometry_parameter_encoder = nn.Sequential(
            nn.Linear(GEOMETRY_STATIC_DIM, geometry_hidden),
            nn.ReLU(),
            nn.Linear(geometry_hidden, embed_dim),
        )
        # The static branch's *output* projection, zeroed at init. Both the action
        # embedding and the parameter encoder are *inputs* to it, so zeroing this
        # one layer makes the whole branch an exact no-op -- which is the property
        # that lets a pre-extension adapter reproduce its old logits.
        self.geometry_out = nn.Linear(embed_dim, embed_dim)
        self.state_projection = nn.Sequential(
            nn.Linear(GEOMETRY_DYNAMIC_DIM, state_hidden),
            nn.ReLU(),
            nn.Linear(state_hidden, 1),
        )
        self._deterministic_init()

    def _deterministic_init(self, seed: int = 20260526) -> None:
        """Initialise the adapter from a local generator.

        The adapter is the trained part, so its *starting* weights must not
        depend on whatever global RNG state happened to exist. Without this,
        two processes decoding the same problem would use two different
        untrained adapters and legitimately disagree, which would make every
        reported number unreproducible.

        The geometry branches then have their output layer zeroed, in this same
        deterministic pass, so "new branches start as a no-op" is a property of
        the initialisation rather than of a caller remembering to do it.
        """

        generator = torch.Generator()
        generator.manual_seed(int(seed))
        linear_layers = [self.feature_projection[0], self.feature_projection[2]]
        linear_layers += [self.feature_bias[0], self.feature_bias[2]]
        linear_layers += [
            self.geometry_parameter_encoder[0],
            self.geometry_parameter_encoder[2],
            self.state_projection[0],
            self.state_projection[2],
            self.geometry_out,
        ]
        for module in linear_layers:
            fan_in = int(module.weight.size(1))
            bound = 1.0 / max(1.0, float(fan_in)) ** 0.5
            with torch.no_grad():
                module.weight.uniform_(-bound, bound, generator=generator)
                if module.bias is not None:
                    module.bias.zero_()
        with torch.no_grad():
            self.action_type_embedding.weight.uniform_(
                -1.0, 1.0, generator=generator
            )
            # Zero the *outputs*: the extension starts as an exact no-op, which
            # is what keeps a pre-extension adapter numerically identical.
            self.geometry_out.weight.zero_()
            self.geometry_out.bias.zero_()
            self.state_projection[2].weight.zero_()
            self.state_projection[2].bias.zero_()

    def encode(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Legacy node-feature path: (projection, per-node bias)."""

        return (
            self.feature_projection(features),
            self.feature_bias(features).squeeze(-1),
        )

    def encode_geometry(
        self,
        action_kind: torch.Tensor,
        geometry_static: torch.Tensor,
        geometry_dynamic: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Parametric path: (per-node embedding, one logit scalar)."""

        return (
            self.encode_geometry_static(action_kind, geometry_static),
            self.encode_geometry_state(geometry_dynamic),
        )

    def encode_geometry_static(
        self, action_kind: torch.Tensor, geometry_static: torch.Tensor
    ) -> torch.Tensor:
        """Per-node embedding from the action type and the chosen geometry.

        These facts are constant for one encoding, so they are added to the node
        embeddings once, before the frozen encoder layers.
        """

        embedded = self.action_type_embedding(action_kind.long())
        combined = embedded + self.geometry_parameter_encoder(geometry_static)
        return self.geometry_out(combined)

    def encode_geometry_state(self, geometry_dynamic: torch.Tensor) -> torch.Tensor:
        """One scalar from the dynamic state block (remaining work, cost so far).

        These facts change every step while the frozen encoder runs once, so
        they enter as a single additive logit term, recomputed per step.
        """

        return self.state_projection(geometry_dynamic.unsqueeze(0)).squeeze()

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
    #: The node columns only (22 by default). The legacy projection consumes
    #: exactly this tensor, which is why an old adapter keeps working.
    node_features: Optional[torch.Tensor] = None
    #: ``(nodes,)`` action-kind indices of the parametric block.
    action_kind: Optional[torch.Tensor] = None
    #: ``(nodes, GEOMETRY_STATIC_DIM)`` static geometry features.
    geometry_static: Optional[torch.Tensor] = None
    #: Whether the parametric branches contributed anything at all. ``False``
    #: reproduces the pre-extension network exactly: the geometry embedding and
    #: the state bias are not added.
    parametric: bool = False

    @property
    def node_count(self) -> int:
        return int(self.row.size(1))


class RrncoJointPolicy(nn.Module):
    """Frozen RRNCO ordering network re-used as the joint decision policy."""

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
        self.adapter = MotionFeatureAdapter(architecture.embed_dim, NODE_FEATURE_DIM)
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

    @property
    def device(self) -> torch.device:
        """The device the pretrained weights live on; every input follows it."""

        return next(self.parameters()).device

    def _generator(self, seed: int) -> torch.Generator:
        """A local, reproducible generator for *action* sampling.

        It lives on the policy's device because ``torch.multinomial`` refuses a
        generator on a different device than its probability tensor. The
        encoder's neighbourhood sample is drawn separately (see
        :meth:`OrderingEncoder._neighbour_indices`), on the CPU, so the frozen
        encoder sees the same input on every device.
        """

        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        return generator

    def action_generator(self, seed: int) -> torch.Generator:
        """Public accessor for the sampling generator (same device as logits)."""

        return self._generator(seed)

    @staticmethod
    def _encoder_generator(seed: int) -> torch.Generator:
        """The CPU generator the frozen encoder's neighbour sampler consumes."""

        generator = torch.Generator()
        generator.manual_seed(int(seed))
        return generator

    def prepare(
        self,
        problem,
        structure: PlanStructure,
        *,
        seed: int = 0,
        grad: bool = False,
        parametric=None,
    ) -> EncodedInstance:
        """Encode one instance once. A local generator makes it reproducible.

        ``parametric`` is an optional
        :class:`cleaning.decision.action_space.state_encoder` bundle: when it is
        ``None`` the instance is encoded exactly as before the extension (node
        features only, parametric branches silent). When it is supplied, the
        geometry branches *add* to the node embeddings and to the logits.
        """

        device = self.device
        node_features = build_node_features(problem, structure).matrix
        positions = standardize_positions(node_positions_mm(problem)).to(device)
        transition = normalized_transition(problem).to(device)
        initial = normalized_initial(problem).to(device)
        step_cost, initial_cost, reference = step_cost_tables(problem)
        step_cost = step_cost.to(device)
        initial_cost = initial_cost.to(device)
        generator = self._encoder_generator(seed)

        geometry_static = None
        action_kind = None
        geometry_embedding = None
        if parametric is not None:
            parametric_features = build_parametric_node_features(
                problem,
                structure,
                parametric.state,
                options=parametric.options,
                choices=parametric.choices,
                area_by_target=parametric.area_by_target,
                reference_cost_s=float(reference),
            )
            node_features = parametric_features.node_matrix
            geometry_block = parametric_features.geometry_matrix.to(device)
            action_kind = parametric_features.action_kind.to(device)
            geometry_static = geometry_block[
                :, ACTION_KIND_FEATURE_DIM : ACTION_KIND_FEATURE_DIM + GEOMETRY_STATIC_DIM
            ]
            with torch.set_grad_enabled(bool(grad)):
                geometry_embedding = self.adapter.encode_geometry_static(
                    action_kind, geometry_static
                )
        features = node_features.to(device)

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
            if geometry_embedding is not None:
                row = row + geometry_embedding.unsqueeze(0)
                col = col + geometry_embedding.unsqueeze(0)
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
            node_features=node_features.to(device),
            action_kind=action_kind,
            geometry_static=geometry_static,
            parametric=parametric is not None,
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
        device = encoded.row.device
        mask = torch.from_numpy(mask_np).to(device)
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
            torch.tensor([first], device=device),
            torch.tensor([current], device=device),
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
        if encoded.parametric:
            logits = logits + self._state_bias(encoded, structure, state)
        logits = torch.where(mask, logits, torch.full_like(logits, float("-inf")))
        return logits / float(temperature)

    def _state_bias(
        self,
        encoded: EncodedInstance,
        structure: PlanStructure,
        state: JointState,
    ) -> torch.Tensor:
        """The dynamic geometry term of *this* step, as a scalar logit shift.

        Recomputed every step because it is a function of the state, and applied
        as one scalar to every node because that is exactly what the facts
        describe: remaining work and cost-so-far shift the whole distribution's
        temperature for a step, not one node's preference.
        """

        dynamic = build_dynamic_block(
            structure, state, reference_cost_s=float(encoded.reference)
        )
        tensor = torch.from_numpy(dynamic).to(encoded.row.device)
        return self.adapter.encode_geometry_state(tensor)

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

        state, log_probability, actions, _entropy = self.rollout_with_trace(
            problem,
            structure,
            encoded,
            sample=sample,
            temperature=temperature,
            generator=generator,
        )
        return state, log_probability, actions

    def rollout_with_trace(
        self,
        problem,
        structure: PlanStructure,
        encoded: EncodedInstance,
        *,
        sample: bool = False,
        temperature: float = 1.0,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[JointState, torch.Tensor, List[int], torch.Tensor]:
        """The rollout loop plus the summed per-step policy entropy.

        :meth:`rollout` and the trainer both use this one loop, so the actions a
        training run samples are produced by exactly the code the inference path
        runs. The entropy term is returned separately because it is an
        exploration signal, never part of the sampled decision's log-probability.
        """

        state = initial_state(structure)
        log_probability = torch.zeros((), device=encoded.row.device)
        entropy = torch.zeros((), device=encoded.row.device)
        actions: List[int] = []
        while not is_complete(structure, state):
            logits = self.step_logits(
                encoded, problem, structure, state, temperature=temperature
            )
            log_probs = F.log_softmax(logits, dim=-1)
            probs = log_probs.exp()
            step_entropy = -(probs * log_probs.clamp_min(-1e30)).sum()
            entropy = entropy + step_entropy
            if sample:
                if generator is None:
                    raise ValueError("sample=True requires a generator on the policy's device")
                # ``torch.Generator.device`` reports a bare "cuda", not "cuda:0",
                # so compare device *types* and rely on the default index being
                # the same one the parameters were moved to.
                if generator.device.type != log_probs.device.type:
                    raise ValueError(
                        f"generator is on {generator.device} but the policy outputs on "
                        f"{log_probs.device}; multinomial requires them to match"
                    )
                chosen = int(
                    torch.multinomial(
                        probs,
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
            if len(actions) > structure.node_count:
                raise ValueError(
                    "the rollout ran longer than the node count; the action mask is not "
                    "consuming slots"
                )
        return state, log_probability, actions, entropy
