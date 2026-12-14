"""One policy-gradient update over a group of joint rollouts, adapter-only.

* the optimizer collects ``adapter.*`` parameters only -- the parameter count
  is derived from the live module, never hard-coded;
* frozen correctness is verified by **one real update**: the trainer snapshots
  pretrained weights once when it starts and compares once after the first
  optimizer step (not every epoch, not per step);
* every pretrained gradient must be absent/zero after backward;
* advantages are detached floats; only sampled log-probabilities and entropies
  carry gradient; gradients are clipped before ``optimizer.step()``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence

import torch

from ..models.rrnco.network import RrncoJointPolicy
from .reward import build_loss


class FrozenParameterError(RuntimeError):
    """A pretrained tensor moved, or received a gradient, while training."""


class AdapterShapeError(RuntimeError):
    """The optimised parameter set is not exactly the adapter."""


@dataclass(frozen=True)
class AdamWSettings:
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    betas: tuple = (0.9, 0.999)
    eps: float = 1e-8
    gradient_clip_norm: float = 1.0

    def __post_init__(self) -> None:
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be non-negative")
        if self.gradient_clip_norm <= 0:
            raise ValueError("gradient_clip_norm must be positive")


@dataclass
class StepMetrics:
    loss: float = float("nan")
    policy_loss: float = float("nan")
    entropy_mean: float = float("nan")
    entropy_coefficient: float = 0.0
    gradient_norm: float = 0.0
    gradient_norm_before_clip: float = 0.0
    adapter_parameter_change: float = 0.0
    adapter_parameter_relative_change: float = 0.0
    pretrained_gradient_norm: float = 0.0
    pretrained_max_delta: float = 0.0
    trained_parameters: int = 0
    advantages: List[float] = field(default_factory=list)
    skipped: bool = False
    skip_reason: str = ""


def adapter_optimizer(
    policy: RrncoJointPolicy, settings: AdamWSettings, *, optimizer: str = "adamw"
) -> torch.optim.Optimizer:
    """Adam/AdamW over ``adapter.*`` only; count derives from the live module."""

    trainable = [
        parameter
        for name, parameter in policy.named_parameters()
        if name.startswith("adapter.") and parameter.requires_grad
    ]
    if not trainable:
        raise AdapterShapeError("no adapter parameter requires a gradient")
    expected = int(policy.adapter_parameter_count())
    count = int(sum(parameter.numel() for parameter in trainable))
    if count != expected:
        raise AdapterShapeError(
            f"the optimiser would train {count} parameters, but the live adapter has "
            f"{expected}; refusing to start"
        )
    frozen = [
        name
        for name, parameter in policy.named_parameters()
        if not name.startswith("adapter.") and parameter.requires_grad
    ]
    if frozen:
        raise AdapterShapeError(
            f"{len(frozen)} pretrained parameter(s) have requires_grad=True; the "
            "adapter-only contract requires them frozen"
        )
    kind = str(optimizer).lower()
    if kind == "adam":
        return torch.optim.Adam(
            trainable,
            lr=float(settings.learning_rate),
            betas=tuple(settings.betas),
            eps=float(settings.eps),
            weight_decay=float(settings.weight_decay),
        )
    if kind == "adamw":
        return torch.optim.AdamW(
            trainable,
            lr=float(settings.learning_rate),
            betas=tuple(settings.betas),
            eps=float(settings.eps),
            weight_decay=float(settings.weight_decay),
        )
    raise ValueError(f"unsupported optimizer {optimizer!r}")


class FrozenGuard:
    """Snapshot pretrained tensors once and prove they never move."""

    def __init__(self, policy: RrncoJointPolicy) -> None:
        self._names: List[str] = []
        self._snapshot: List[torch.Tensor] = []
        for name, parameter in policy.named_parameters():
            if name.startswith("adapter."):
                continue
            self._names.append(name)
            self._snapshot.append(parameter.detach().clone())
        if not self._names:
            raise AdapterShapeError("the policy exposes no pretrained parameter to guard")

    @property
    def parameter_count(self) -> int:
        return int(sum(tensor.numel() for tensor in self._snapshot))

    def max_delta(self, policy: RrncoJointPolicy) -> float:
        largest = 0.0
        current = dict(policy.named_parameters())
        for name, reference in zip(self._names, self._snapshot):
            parameter = current.get(name)
            if parameter is None:
                raise FrozenParameterError(f"pretrained parameter {name} disappeared")
            if reference.numel() == 0:
                continue
            delta = float((parameter.detach() - reference.to(parameter.device)).abs().max())
            largest = max(largest, delta)
        return largest

    def assert_unchanged(self, policy: RrncoJointPolicy, *, where: str) -> float:
        delta = self.max_delta(policy)
        if delta != 0.0:
            raise FrozenParameterError(
                f"pretrained parameters moved by max|delta|={delta:.3e} {where}; "
                "the freeze is broken and the run must not continue"
            )
        return delta

    def pretrained_gradient_norm(self, policy: RrncoJointPolicy) -> float:
        total = 0.0
        for name, parameter in policy.named_parameters():
            if name.startswith("adapter."):
                continue
            if parameter.grad is not None:
                norm = float(parameter.grad.detach().norm())
                if norm != 0.0:
                    raise FrozenParameterError(
                        f"pretrained parameter {name} received gradient norm {norm:.3e}"
                    )
                total += norm
        return total


def _parameter_vector(parameters: Sequence[torch.nn.Parameter]) -> torch.Tensor:
    return torch.cat([parameter.detach().reshape(-1) for parameter in parameters])


def apply_group_update(
    policy: RrncoJointPolicy,
    optimizer: torch.optim.Optimizer,
    guard: FrozenGuard,
    *,
    log_probabilities: Sequence[torch.Tensor],
    entropies: Sequence[torch.Tensor],
    advantages: Sequence[float],
    beta: float,
    gradient_clip_norm: float,
    verify_pretrained: bool = True,
) -> StepMetrics:
    """Backpropagate one group's loss, clip, step; optionally verify freeze."""

    adapter = [
        parameter
        for name, parameter in policy.named_parameters()
        if name.startswith("adapter.") and parameter.requires_grad
    ]
    before = _parameter_vector(adapter)
    optimizer.zero_grad(set_to_none=True)
    loss = build_loss(log_probabilities, entropies, advantages, beta=beta)
    loss.backward()
    pretrained_gradient = guard.pretrained_gradient_norm(policy)
    gradients = [parameter.grad for parameter in adapter if parameter.grad is not None]
    if not gradients:
        raise AdapterShapeError("the adapter received no gradient")
    norm_before = float(torch.linalg.vector_norm(torch.stack([g.norm() for g in gradients])))
    clipped = torch.nn.utils.clip_grad_norm_(adapter, float(gradient_clip_norm))
    optimizer.step()
    after = _parameter_vector(adapter)
    change = float((after - before).abs().max())
    scale = float(before.abs().max().clamp_min(1e-12))
    delta_pretrained = 0.0
    if verify_pretrained:
        delta_pretrained = guard.max_delta(policy)
        if delta_pretrained != 0.0:
            raise FrozenParameterError(
                f"pretrained parameters moved by {delta_pretrained:.3e} during the update"
            )
    with torch.no_grad():
        advantage_tensor = torch.tensor(
            list(advantages),
            dtype=log_probabilities[0].dtype,
            device=log_probabilities[0].device,
        )
        policy_loss = -(advantage_tensor * torch.stack(list(log_probabilities))).mean()
        entropy_mean = torch.stack(list(entropies)).mean()
    return StepMetrics(
        loss=float(loss.detach()),
        policy_loss=float(policy_loss.detach()),
        entropy_mean=float(entropy_mean.detach()),
        entropy_coefficient=float(beta),
        gradient_norm=float(clipped),
        gradient_norm_before_clip=norm_before,
        adapter_parameter_change=change,
        adapter_parameter_relative_change=change / scale if scale > 0 else 0.0,
        pretrained_gradient_norm=float(pretrained_gradient),
        pretrained_max_delta=float(delta_pretrained),
        trained_parameters=int(sum(parameter.numel() for parameter in adapter)),
        advantages=[float(value) for value in advantages],
    )
