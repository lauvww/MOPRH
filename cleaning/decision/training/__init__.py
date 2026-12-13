"""Label-free policy improvement of the RRNCO adapter.

The training story in four sentences:

1. The encoder and decoder are the pinned ``checkpoints/ATSP/epoch_199.ckpt``
   weights, frozen. Only ``adapter.*`` (22,530 parameters) trains.
2. For each problem the policy encodes once and draws ``K`` complete joint
   decisions -- plans, direction variants and order together -- under the same
   masks the validator uses.
3. Each sample is priced by the independent evaluator; the reward is its
   execution time relative to ``JointCostBaseline`` on the *same* problem. No
   expert route is imitated and no value network is trained.
4. Advantages are standardised inside the rollout group and detached, so the
   update only ever moves probability mass toward the samples that were cheaper
   than their siblings, and the pretrained tensors are proven unmoved every epoch.

The modules are deliberately narrow:

* :mod:`.dataset` -- the cached CandidateTaskSet corpus and its manifest;
* :mod:`.group_split` -- group-aware 70/15/15 split (the directory split leaks);
* :mod:`.rollout_sampler` -- encode once, sample ``K`` decisions, judge each;
* :mod:`.reward` -- cost reference, relative reward, group advantages, the loss;
* :mod:`.policy_gradient` -- adapter-only optimiser, freeze guard, one update;
* :mod:`.validation` -- greedy decode and the per-instance metrics;
* :mod:`.checkpoint` -- adapter-only checkpoints with provenance;
* :mod:`.metrics` -- CSV/JSON run records;
* :mod:`.trainer` -- the loop, early stopping and the artefacts.

The module also keeps the original single-step interface that the decision tests
import (``TrainingSettings``, ``policy_gradient_step``, ``adapter_gradients``,
``decision_from_state``, ``rollout_reward``, ``build_adapter_optimizer``). That
step is the small, unit-testable core of the same objective; the real loop lives
in :mod:`.trainer`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import torch

from ..constraint_manager import (
    NoFeasibleDecisionError,
    PlanStructure,
    build_plan_structure,
    is_complete,
)
from ..evaluator import evaluate_decision
from ..models.rrnco.network import EncodedInstance, RrncoJointPolicy
from ..validator import validate_decision
from .checkpoint import (
    CheckpointCompatibilityError,
    adapter_hash,
    load_adapter_checkpoint,
    save_adapter_checkpoint,
)
from .dataset import CorpusError, TaskSetCorpus, resolve_corpus
from .group_split import SplitError, build_split, load_split, write_split
from .metrics import append_history_row, read_history, write_history, write_summary
from .policy_gradient import (
    ADAPTER_PARAMETER_COUNT,
    AdamWSettings,
    AdapterShapeError,
    FrozenGuard,
    FrozenParameterError,
    StepMetrics,
    adapter_optimizer,
)
from .reward import (
    GroupAdvantages,
    ReferenceCostCache,
    RewardError,
    entropy_coefficient,
    group_advantages,
    relative_reward,
    sampling_temperature,
)
from .rollout_sampler import (
    RolloutGroup,
    RolloutSample,
    StructureCache,
    decision_from_state,
    greedy_decision,
    sample_group,
)
from .validation import InstanceEvaluation, evaluate_instance, summarise
from .trainer import (
    TrainingConfig,
    TrainingDisabledError,
    TrainingResult,
    Trainer,
    load_training_config,
    run_training,
)


@dataclass(frozen=True)
class TrainingSettings:
    """Knobs of the single-step interface. Conservative; nothing tunes on tests."""

    rollouts: int = 4
    learning_rate: float = 1e-3
    pretrained_learning_rate: float = 0.0
    baseline: str = "none"
    temperature: float = 1.0

    def __post_init__(self) -> None:
        if self.rollouts < 2:
            raise ValueError("a reward baseline needs at least two rollouts")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.pretrained_learning_rate < 0:
            raise ValueError("pretrained_learning_rate must be non-negative")
        if self.pretrained_learning_rate > 0:
            raise ValueError(
                "pretrained_learning_rate must stay 0: only adapter.* may train"
            )
        if self.baseline not in ("leave_one_out", "none"):
            raise ValueError(f"unknown baseline {self.baseline!r}")


def rollout_reward(problem, structure: PlanStructure, state) -> float:
    """Negative full execution time; illegality is an explicit error, not a penalty."""

    result = decision_from_state(problem, structure, state)
    validate_decision(problem, result)
    if not result.legal:
        raise NoFeasibleDecisionError(
            "a sampled rollout was illegal: " + "; ".join(result.failure_reasons)
        )
    return -float(evaluate_decision(problem, result)["total_s"])


def adapter_gradients(policy: RrncoJointPolicy) -> Dict[str, float]:
    """Gradient norm per parameter; pretrained norms must stay zero."""

    norms: Dict[str, float] = {}
    for name, parameter in policy.named_parameters():
        if parameter.grad is None:
            norms[name] = 0.0
            continue
        norms[name] = float(parameter.grad.detach().norm())
    return norms


def build_adapter_optimizer(
    policy: RrncoJointPolicy, settings: TrainingSettings
) -> torch.optim.Optimizer:
    """Adam over ``adapter.*`` only; the pretrained tensors stay frozen.

    ``pretrained_learning_rate`` is validated to be zero, so a stray
    ``requires_grad`` flip cannot slip pretrained tensors into the optimiser.
    """

    return adapter_optimizer(
        policy,
        AdamWSettings(
            learning_rate=settings.learning_rate,
            gradient_clip_norm=1.0,
        ),
    )


def policy_gradient_step(
    policy: RrncoJointPolicy,
    problem,
    *,
    settings: Optional[TrainingSettings] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    seed: int = 0,
) -> Dict[str, object]:
    """One REINFORCE update on the full task cost. Returns metrics, writes nothing.

    ``rollouts`` sampled decisions give the rewards; ``baseline="leave_one_out"``
    uses the mean of the *other* rewards and ``"none"`` uses the raw reward. When
    an optimizer is passed it is stepped; otherwise the gradients are left on the
    parameters for the caller (a test) to inspect.

    This is the unit-level version of the trainer's update. It samples and prices
    the same way, but keeps its own random generator so a test can call it twice
    and compare.
    """

    settings = TrainingSettings() if settings is None else settings
    structure = build_plan_structure(problem)
    encoded: EncodedInstance = policy.prepare(problem, structure, seed=seed, grad=True)
    generator = policy.action_generator(seed)

    states: List = []
    log_probabilities: List[torch.Tensor] = []
    entropies: List[torch.Tensor] = []
    rewards: List[float] = []
    for _ in range(settings.rollouts):
        state, log_probability, _actions, entropy = policy.rollout_with_trace(
            problem,
            structure,
            encoded,
            sample=True,
            temperature=settings.temperature,
            generator=generator,
        )
        if not is_complete(structure, state):
            raise NoFeasibleDecisionError("a sampled rollout did not complete")
        states.append(state)
        log_probabilities.append(log_probability)
        entropies.append(entropy)
        rewards.append(rollout_reward(problem, structure, state))

    device = log_probabilities[0].device
    reward_tensor = torch.tensor(rewards, dtype=log_probabilities[0].dtype, device=device)
    if settings.baseline == "leave_one_out":
        total = reward_tensor.sum()
        advantages = (reward_tensor * (settings.rollouts - 1) - (total - reward_tensor)) / max(
            1, settings.rollouts - 1
        )
    else:
        advantages = reward_tensor

    loss = -(torch.stack(log_probabilities) * advantages.detach()).mean()
    if optimizer is not None:
        optimizer.zero_grad()
    loss.backward()
    if optimizer is not None:
        torch.nn.utils.clip_grad_norm_(policy.adapter_parameters(), 1.0)
        optimizer.step()

    norms = adapter_gradients(policy)
    adapter_norms = {name: value for name, value in norms.items() if name.startswith("adapter.")}
    pretrained_norms = {name: value for name, value in norms.items() if not name.startswith("adapter.")}
    return {
        "loss": float(loss.detach()),
        "rewards": [float(value) for value in rewards],
        "costs": [float(-value) for value in rewards],
        "advantages": [float(value) for value in advantages],
        "entropy_mean": float(torch.stack(entropies).mean().detach()),
        "adapter_gradient_norm": float(sum(adapter_norms.values())),
        "adapter_gradient_nonzero": int(sum(1 for value in adapter_norms.values() if value > 0.0)),
        "pretrained_gradient_norm": float(sum(pretrained_norms.values())),
        "rollouts": settings.rollouts,
        "baseline": settings.baseline,
        "trainable_parameters": int(sum(p.numel() for p in policy.adapter_parameters())),
        "frozen_parameters": int(sum(p.numel() for p in policy.pretrained_parameters())),
    }


__all__ = [
    "ADAPTER_PARAMETER_COUNT",
    "AdamWSettings",
    "AdapterShapeError",
    "CheckpointCompatibilityError",
    "CorpusError",
    "FrozenGuard",
    "FrozenParameterError",
    "GroupAdvantages",
    "InstanceEvaluation",
    "ReferenceCostCache",
    "RewardError",
    "RolloutGroup",
    "RolloutSample",
    "SplitError",
    "StepMetrics",
    "StructureCache",
    "TaskSetCorpus",
    "Trainer",
    "TrainingConfig",
    "TrainingDisabledError",
    "TrainingResult",
    "TrainingSettings",
    "adapter_gradients",
    "adapter_hash",
    "adapter_optimizer",
    "append_history_row",
    "build_adapter_optimizer",
    "build_split",
    "decision_from_state",
    "entropy_coefficient",
    "evaluate_instance",
    "greedy_decision",
    "group_advantages",
    "load_adapter_checkpoint",
    "load_split",
    "policy_gradient_step",
    "read_history",
    "relative_reward",
    "resolve_corpus",
    "rollout_reward",
    "run_training",
    "sample_group",
    "sampling_temperature",
    "save_adapter_checkpoint",
    "summarise",
    "write_history",
    "write_split",
    "write_summary",
]
