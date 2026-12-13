"""Policy improvement without expert labels: one step of REINFORCE on task cost.

The target objective is not a proxy: it is the full execution time that
``evaluate_decision`` recomputes for the decoded route (internal + directed
transfer + start). A rollout therefore needs no demonstration, only the
``DecisionProblem`` it already consumed.

Guards, because this repository must never train or ship weights:

* :func:`policy_gradient_step` is the only place gradients are computed. It
  never writes a file, never constructs an optimizer over pretrained tensors and
  never mutates the checkpoint.
* :func:`run_training` is the "batch training" entry point and it *always*
  raises :class:`TrainingDisabledError`. It documents the intended interface for
  a future training session outside this repository; keeping it callable and
  loudly refusing is what makes "no training happened here" checkable.
* :func:`adapter_gradients` is the provable surface: only ``adapter.*``
  parameters may receive a non-zero gradient, which the test suite asserts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import torch

from .constraint_manager import (
    NoFeasibleDecisionError,
    PlanStructure,
    build_plan_structure,
    is_complete,
)
from .contracts.decision_result import DecisionResult
from .evaluator import evaluate_decision
from .models.rrnco.network import EncodedInstance, RrncoJointPolicy
from .validator import validate_decision


class TrainingDisabledError(RuntimeError):
    """Raised by :func:`run_training`; this repository does not train models."""


@dataclass(frozen=True)
class TrainingSettings:
    """Optimisation knobs. Conservative defaults; nothing here tunes on tests."""

    rollouts: int = 4
    learning_rate: float = 1e-3
    pretrained_learning_rate: float = 0.0
    baseline: str = "leave_one_out"
    temperature: float = 1.0

    def __post_init__(self) -> None:
        if self.rollouts < 2:
            raise ValueError("a leave-one-out baseline needs at least two rollouts")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.pretrained_learning_rate < 0:
            raise ValueError("pretrained_learning_rate must be non-negative")
        if self.baseline not in ("leave_one_out", "none"):
            raise ValueError(f"unknown baseline {self.baseline!r}")


def decision_from_state(problem, structure: PlanStructure, state) -> DecisionResult:
    """The exact ``DecisionResult`` a decoded state represents."""

    order = [problem.nodes[index].unit_id for index in state.order]
    return DecisionResult(
        task_id=problem.task_id,
        selected_plan_ids=[structure.plan_ids[index] for index in state.chosen],
        selected_unit_ids=list(order),
        selected_variant_ids={
            problem.nodes[index].unit_id: problem.nodes[index].variant_id
            for index in state.order
        },
        execution_order=list(order),
    )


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
    """Gradient norm per adapter parameter; pretrained norms must stay zero."""

    norms: Dict[str, float] = {}
    for name, parameter in policy.named_parameters():
        if parameter.grad is None:
            norms[name] = 0.0
            continue
        norms[name] = float(parameter.grad.detach().norm())
    return norms


def policy_gradient_step(
    policy: RrncoJointPolicy,
    problem,
    *,
    settings: Optional[TrainingSettings] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    seed: int = 0,
) -> Dict[str, object]:
    """One REINFORCE update on the full task cost. Returns metrics, writes nothing.

    ``rollouts`` sampled decisions give the rewards; the leave-one-out mean of
    the *other* rewards is the baseline, so no value network and no expert label
    is needed. When an optimizer is passed it is stepped; otherwise the
    gradients are left on the parameters for the caller (a test) to inspect.
    """

    settings = TrainingSettings() if settings is None else settings
    structure = build_plan_structure(problem)
    encoded: EncodedInstance = policy.prepare(problem, structure, seed=seed, grad=True)
    generator = torch.Generator()
    generator.manual_seed(int(seed))

    states: List = []
    log_probabilities: List[torch.Tensor] = []
    rewards: List[float] = []
    for _ in range(settings.rollouts):
        state, log_probability, _actions = policy.rollout(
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
        rewards.append(rollout_reward(problem, structure, state))

    reward_tensor = torch.tensor(rewards, dtype=torch.float32)
    if settings.baseline == "leave_one_out":
        total = reward_tensor.sum()
        advantages = (reward_tensor * (settings.rollouts - 1) - (total - reward_tensor)) / max(
            1, settings.rollouts - 1
        )
    else:
        advantages = reward_tensor

    loss = -(torch.stack(log_probabilities) * advantages).mean()
    if optimizer is not None:
        optimizer.zero_grad()
    loss.backward()
    if optimizer is not None:
        optimizer.step()

    norms = adapter_gradients(policy)
    adapter_norms = {name: value for name, value in norms.items() if name.startswith("adapter.")}
    pretrained_norms = {name: value for name, value in norms.items() if not name.startswith("adapter.")}
    return {
        "loss": float(loss.detach()),
        "rewards": [float(value) for value in rewards],
        "costs": [float(-value) for value in rewards],
        "advantages": [float(value) for value in advantages],
        "adapter_gradient_norm": float(sum(adapter_norms.values())),
        "adapter_gradient_nonzero": int(sum(1 for value in adapter_norms.values() if value > 0.0)),
        "pretrained_gradient_norm": float(sum(pretrained_norms.values())),
        "rollouts": settings.rollouts,
        "baseline": settings.baseline,
        "trainable_parameters": int(sum(p.numel() for p in policy.adapter_parameters())),
        "frozen_parameters": int(sum(p.numel() for p in policy.pretrained_parameters())),
    }


def build_adapter_optimizer(
    policy: RrncoJointPolicy, settings: TrainingSettings
) -> torch.optim.Optimizer:
    """Only adapter parameters; pretrained tensors are frozen unless a low lr is set.

    ``pretrained_learning_rate=0`` (the default) means the pretrained tensors are
    not in the optimizer at all, so a stray ``requires_grad`` flip cannot make
    them drift.
    """

    groups = [
        {
            "params": [p for p in policy.adapter_parameters() if p.requires_grad],
            "lr": settings.learning_rate,
        }
    ]
    if settings.pretrained_learning_rate > 0:
        for parameter in policy.pretrained_parameters():
            parameter.requires_grad_(True)
        groups.append(
            {
                "params": list(policy.pretrained_parameters()),
                "lr": settings.pretrained_learning_rate,
            }
        )
    return torch.optim.Adam(groups)


def run_training(*args, **kwargs):
    """Refuse: this repository validates the interface, it does not train.

    The intended future entry point is::

        trainer = build_adapter_optimizer(policy, TrainingSettings())
        for problem in corpus:
            policy_gradient_step(policy, problem, optimizer=trainer)

    That loop belongs in a training environment with its own data policy and
    checkpoint hygiene. Running it here would ship unvalidated weights next to a
    pinned checkpoint, so the entry point is closed on purpose.
    """

    raise TrainingDisabledError(
        "run_training is disabled in the PRISM repository: this stage validates the "
        "label-free policy-improvement interface with a single gradient step "
        "(cleaning.decision.training.policy_gradient_step) and never trains or "
        "writes a checkpoint."
    )
