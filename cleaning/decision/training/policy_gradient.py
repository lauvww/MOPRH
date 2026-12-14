"""One policy-gradient update over a group of rollouts, adapter-only.

The frozen contract is enforced here, not assumed:

* the optimizer receives ``policy.adapter_parameters()`` and nothing else, and
  their total element count must equal the declared adapter size (22,530). A
  mismatch is a hard error: silently training a differently-shaped adapter would
  make every reported number meaningless;
* every pretrained tensor is snapshotted on construction and compared after every
  epoch; a non-zero ``max|delta|`` raises instead of warning, because that means
  the freeze leaked;
* every pretrained gradient is asserted to be absent or zero.

The loss is the cost-referenced REINFORCE objective::

    L = -mean(A_k * log p_k) - beta * mean(H_k)

Advantages are detached floats (the reward is measured, never differentiated),
so the only terms carrying gradient are the sampled log-probabilities and the
entropies. Gradients are clipped before ``optimizer.step()``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence

import torch

from ..models.rrnco.features import NODE_FEATURE_DIM
from ..models.rrnco.network import MotionFeatureAdapter, RrncoJointPolicy
from .reward import RewardError, build_loss

#: The adapter as it existed before the parametric extension: the node-feature
#: projection, the node-feature bias and the cost weight. Kept as a named
#: constant because it is a *format*, not a size that happens to have had this
#: value once: checkpoint loading uses it to recognise a legacy adapter.
LEGACY_ADAPTER_PARAMETER_COUNT = 22530


def declared_adapter_parameter_count(policy: RrncoJointPolicy | None = None) -> int:
    """The adapter's true size, read from the policy when one is available.

    The count is *derived*: from the live policy if given, otherwise from a fresh
    adapter at the declared architecture. A hard-coded integer would silently
    stop describing the adapter the moment either branch changed, which is the
    failure this function exists to prevent.
    """

    if policy is not None:
        return int(policy.adapter_parameter_count())
    from ..models.rrnco.network import RrncoArchitecture

    probe = MotionFeatureAdapter(
        RrncoArchitecture().embed_dim, NODE_FEATURE_DIM
    )
    return int(sum(parameter.numel() for parameter in probe.parameters()))


#: Declared size of the adapter *including* the parametric geometry branches.
ADAPTER_PARAMETER_COUNT = declared_adapter_parameter_count()


class FrozenParameterError(RuntimeError):
    """A pretrained tensor moved, or received a gradient, while training."""


class AdapterShapeError(RuntimeError):
    """The optimised parameter set is not exactly the declared adapter."""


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
    """What one update actually did, as numbers a report can cite."""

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
    policy: RrncoJointPolicy, settings: AdamWSettings
) -> torch.optim.Optimizer:
    """AdamW over ``adapter.*`` only, with the declared parameter count asserted."""

    trainable = [
        parameter for parameter in policy.adapter_parameters() if parameter.requires_grad
    ]
    if not trainable:
        raise AdapterShapeError("no adapter parameter requires a gradient")
    count = int(sum(parameter.numel() for parameter in trainable))
    if count != ADAPTER_PARAMETER_COUNT:
        raise AdapterShapeError(
            f"the optimiser would train {count} parameters, but the declared adapter "
            f"has {ADAPTER_PARAMETER_COUNT}; refusing to start"
        )
    frozen = [parameter for parameter in policy.pretrained_parameters() if parameter.requires_grad]
    if frozen:
        raise AdapterShapeError(
            f"{len(frozen)} pretrained parameter(s) have requires_grad=True; the "
            "adapter-only contract requires them frozen"
        )
    return torch.optim.AdamW(
        trainable,
        lr=float(settings.learning_rate),
        betas=tuple(settings.betas),
        eps=float(settings.eps),
        weight_decay=float(settings.weight_decay),
    )


class FrozenGuard:
    """Snapshot the pretrained tensors and prove they never move."""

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
            delta = float((parameter.detach() - reference).abs().max()) if reference.numel() else 0.0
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
) -> StepMetrics:
    """Backpropagate one group's loss, clip, step, and prove the freeze held."""

    adapter = [parameter for parameter in policy.adapter_parameters() if parameter.requires_grad]
    before = _parameter_vector(adapter)
    optimizer.zero_grad(set_to_none=True)
    loss = build_loss(log_probabilities, entropies, advantages, beta=beta)
    loss.backward()

    pretrained_gradient = guard.pretrained_gradient_norm(policy)
    gradients = [parameter.grad for parameter in adapter if parameter.grad is not None]
    if not gradients:
        raise AdapterShapeError("the adapter received no gradient")
    norm_before = float(torch.linalg.vector_norm(torch.stack([g.norm() for g in gradients])))

    # ``clip_grad_norm_`` scales in place, so ``norm_before`` is the honest
    # pre-clip magnitude and the returned value is the applied one.
    clipped = torch.nn.utils.clip_grad_norm_(adapter, float(gradient_clip_norm))
    optimizer.step()
    after = _parameter_vector(adapter)

    change = float((after - before).abs().max())
    scale = float(before.abs().max().clamp_min(1e-12))
    delta_pretrained = guard.max_delta(policy)
    if delta_pretrained != 0.0:
        raise FrozenParameterError(
            f"pretrained parameters moved by {delta_pretrained:.3e} during one step"
        )

    with torch.no_grad():
        advantage_tensor = torch.tensor(
            list(advantages), dtype=log_probabilities[0].dtype, device=log_probabilities[0].device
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
        pretrained_max_delta=delta_pretrained,
        trained_parameters=int(sum(parameter.numel() for parameter in adapter)),
        advantages=[float(value) for value in advantages],
    )
