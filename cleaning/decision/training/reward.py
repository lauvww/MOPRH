"""Cost-referenced, label-free rewards for one sampled rollout group.

The objective is the *measured* execution time, never a proxy: every rollout's
cost is recomputed by ``evaluate_decision`` from the decoded route, and every
rollout must pass ``validate_decision`` before it can contribute a gradient. An
illegal sample is a constraint failure, recorded as such and dropped from the
update -- it is not silently turned into a huge negative reward, because that
would teach the model to fear legality rather than to be cheap.

The reference is :class:`JointCostBaseline` on the *same* problem: the cost-only
search that shares every mask and every gate with the neural decoder. It is a
price to beat, not a demonstration, so nothing here imitates an action sequence.

    R_k = (J_ref - J_k) / max(J_ref, eps)

A group is the ``rollout_samples`` samples of one problem. Its advantages are
standardised inside the group and detached, so the update only depends on the
*relative* cost of the samples that were actually drawn. Groups with no spread
(identical actions, or costs within ``1e-9``) carry no signal and are skipped --
skipping is recorded, never hidden, and never allowed to produce NaN.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch

#: Below this spread a group's standardised advantage would divide by noise.
MIN_COST_SPREAD_S = 1e-9


class RewardError(RuntimeError):
    """The reference cost could not be established; training must not guess."""


@dataclass(frozen=True)
class GroupAdvantages:
    """Standardised advantages for one problem's sampled rollouts."""

    rewards: List[float]
    advantages: List[float]
    skipped: bool
    reason: str
    cost_spread_s: float
    legal_count: int

    @property
    def is_usable(self) -> bool:
        return not self.skipped and any(abs(value) > 0.0 for value in self.advantages)


def relative_reward(reference_cost_s: float, rollout_cost_s: float, *, eps: float = 1e-9) -> float:
    """``(J_ref - J_k) / max(J_ref, eps)``: positive means cheaper than reference."""

    if not math.isfinite(reference_cost_s) or reference_cost_s <= 0.0:
        raise RewardError(f"reference cost must be positive and finite, got {reference_cost_s}")
    if not math.isfinite(rollout_cost_s):
        raise RewardError(f"rollout cost must be finite, got {rollout_cost_s}")
    return float((reference_cost_s - rollout_cost_s) / max(float(reference_cost_s), float(eps)))


def group_advantages(
    costs: Sequence[float],
    legal: Sequence[bool],
    actions: Sequence[Sequence[int]],
    reference_cost_s: float,
    *,
    eps: float = 1e-8,
) -> GroupAdvantages:
    """Standardise one group's rewards; skip zero-diversity or zero-legal groups.

    ``costs``/``legal``/``actions`` are parallel per-rollout records. Illegal
    rollouts stay out of the mean and the standard deviation entirely.
    """

    if not (len(costs) == len(legal) == len(actions)):
        raise RewardError("costs, legality and action traces must be parallel")
    legal_indices = [index for index, ok in enumerate(legal) if ok]
    rewards = [float("nan")] * len(costs)
    advantages = [0.0] * len(costs)
    if len(legal_indices) < 2:
        return GroupAdvantages(
            rewards=rewards,
            advantages=advantages,
            skipped=True,
            reason=f"only {len(legal_indices)} legal rollout(s); at least 2 are needed",
            cost_spread_s=0.0,
            legal_count=len(legal_indices),
        )

    legal_costs = [float(costs[index]) for index in legal_indices]
    spread = float(max(legal_costs) - min(legal_costs))
    traces = {tuple(actions[index]) for index in legal_indices}
    if len(traces) == 1:
        return GroupAdvantages(
            rewards=rewards,
            advantages=advantages,
            skipped=True,
            reason="every legal rollout decoded the same action sequence",
            cost_spread_s=spread,
            legal_count=len(legal_indices),
        )
    if spread < MIN_COST_SPREAD_S:
        return GroupAdvantages(
            rewards=rewards,
            advantages=advantages,
            skipped=True,
            reason=f"cost spread {spread:.3e} s is below {MIN_COST_SPREAD_S:.0e} s",
            cost_spread_s=spread,
            legal_count=len(legal_indices),
        )

    for index in legal_indices:
        rewards[index] = relative_reward(reference_cost_s, float(costs[index]))
    mean = sum(rewards[index] for index in legal_indices) / len(legal_indices)
    variance = sum(
        (rewards[index] - mean) ** 2 for index in legal_indices
    ) / len(legal_indices)
    std = math.sqrt(variance)
    if not math.isfinite(std) or std <= 0.0:
        return GroupAdvantages(
            rewards=rewards,
            advantages=advantages,
            skipped=True,
            reason="reward standard deviation is zero",
            cost_spread_s=spread,
            legal_count=len(legal_indices),
        )
    for index in legal_indices:
        advantages[index] = float((rewards[index] - mean) / (std + eps))
    return GroupAdvantages(
        rewards=rewards,
        advantages=advantages,
        skipped=False,
        reason="",
        cost_spread_s=spread,
        legal_count=len(legal_indices),
    )


class ReferenceCostCache:
    """One ``J_ref`` per problem, computed once and never re-derived.

    The reference arm is the repository's own :class:`JointCostBaseline`, i.e.
    the same beam search with no neural proposal. Caching it across epochs is
    what keeps the reference a constant price rather than a moving target, and
    persisting it makes a resumed run comparable with the interrupted one.
    """

    def __init__(
        self,
        *,
        settings=None,
        persisted: Optional[Dict[str, float]] = None,
        path=None,
    ) -> None:
        from ..baselines.joint_cost import JointCostBaseline, JointSearchSettings

        self._baseline = JointCostBaseline(
            settings=settings if settings is not None else JointSearchSettings.load()
        )
        self._cache: Dict[str, float] = dict(persisted or {})
        self.path = Path(path) if path is not None else None
        if self.path is not None and self.path.is_file():
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            for instance_id, value in payload.get("reference_cost_s", {}).items():
                self._cache.setdefault(str(instance_id), float(value))

    def __contains__(self, instance_id: str) -> bool:
        return instance_id in self._cache

    def get(self, instance_id: str, problem) -> float:
        cached = self._cache.get(instance_id)
        if cached is not None:
            return cached
        result = self._baseline.solve(problem)
        if not result.legal:
            raise RewardError(
                f"{instance_id}: the cost reference produced an illegal decision: "
                + "; ".join(result.failure_reasons)
            )
        total = float(result.cost_breakdown["total_s"])
        self._cache[instance_id] = total
        self.flush()
        return total

    def flush(self) -> Optional[Path]:
        """Write the cache to disk so a resume does not re-solve the reference."""

        if self.path is None:
            return None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(
                {
                    "artifact": "joint_cost_reference",
                    "model_id": self._baseline.model_id,
                    "instances": len(self._cache),
                    "reference_cost_s": dict(sorted(self._cache.items())),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return self.path

    def as_dict(self) -> Dict[str, float]:
        return dict(sorted(self._cache.items()))

    @property
    def costs(self) -> Dict[str, float]:
        """Read-only view of the cached reference prices, keyed by instance."""

        return dict(self._cache)

    def __len__(self) -> int:
        return len(self._cache)


def build_loss(
    log_probabilities: Sequence[torch.Tensor],
    entropies: Sequence[torch.Tensor],
    advantages: Sequence[float],
    *,
    beta: float,
) -> torch.Tensor:
    """``L = -mean(A_k * log p_k) - beta * mean(H_k)`` over usable rollouts.

    ``advantages`` must already be detached floats: the reward is measured, not
    differentiated. Only the sampled log-probability and the entropy carry
    gradient.
    """

    if not log_probabilities:
        raise RewardError("a loss needs at least one rollout")
    if not (len(log_probabilities) == len(advantages) == len(entropies)):
        raise RewardError("log-probabilities, advantages and entropies must be parallel")
    advantage = torch.tensor(
        [float(value) for value in advantages],
        dtype=log_probabilities[0].dtype,
        device=log_probabilities[0].device,
    )
    logp = torch.stack(list(log_probabilities))
    entropy = torch.stack(list(entropies))
    policy_loss = -(advantage * logp).mean()
    entropy_bonus = entropy.mean()
    return policy_loss - float(beta) * entropy_bonus


def entropy_coefficient(
    base: float, *, epoch: int, max_epochs: int, decay: str
) -> float:
    """Linear or constant entropy coefficient, from the config only."""

    if decay in (None, "", "none", "constant"):
        return float(base)
    if decay != "linear":
        raise ValueError(f"unknown entropy_decay {decay!r}")
    if max_epochs <= 1:
        return float(base)
    fraction = min(1.0, max(0.0, float(epoch) / float(max_epochs - 1)))
    return float(base) * (1.0 - fraction)


def sampling_temperature(
    base: float, *, epoch: int, max_epochs: int, decay: str
) -> float:
    """Linear temperature decay to a floor of 0.5, or a constant temperature."""

    if decay in (None, "", "none", "constant"):
        return float(base)
    if decay != "linear":
        raise ValueError(f"unknown temperature_decay {decay!r}")
    if max_epochs <= 1:
        return float(base)
    fraction = min(1.0, max(0.0, float(epoch) / float(max_epochs - 1)))
    return float(base) * (1.0 - 0.5 * fraction)
