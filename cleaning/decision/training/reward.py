"""Group-relative REINFORCE over complete joint motion routes.

The objective uses the *measured complete route cost* ``J_k`` directly:

    A_k = (mean(J_group) - J_k) / (std(J_group, unbiased=False) + eps)
    loss = mean(-stop_gradient(A_k) * sum_log_probability_k)
           - beta * mean_per_decision_step_entropy

No fixed-geometry reference solve enters the main training objective; reference
costs and relative improvement belong to independent experiment reports.  When
every sampled route in a group has the same cost the centred advantages are zero
and the policy-gradient term vanishes while the entropy term still trains.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch

MIN_COST_SPREAD_S = 1e-9
ADVANTAGE_EPS = 1e-8


class RewardError(RuntimeError):
    pass


@dataclass(frozen=True)
class GroupAdvantages:
    costs: List[float]
    advantages: List[float]
    mean_cost_s: float
    std_cost_s: float
    skipped: bool
    reason: str
    cost_spread_s: float
    legal_count: int

    @property
    def is_usable(self) -> bool:
        return not self.skipped and any(abs(value) > 0.0 for value in self.advantages)


def group_advantages(
    costs: Sequence[float],
    legal: Sequence[bool],
    *,
    eps: float = ADVANTAGE_EPS,
) -> GroupAdvantages:
    """Group-relative standardised advantages from complete route costs."""

    if len(costs) != len(legal):
        raise RewardError("costs and legality must be parallel")
    legal_indices = [index for index, ok in enumerate(legal) if ok]
    advantages = [0.0] * len(costs)
    if len(legal_indices) < 2:
        return GroupAdvantages(
            costs=[float(value) for value in costs],
            advantages=advantages,
            mean_cost_s=float("nan"),
            std_cost_s=float("nan"),
            skipped=True,
            reason=f"only {len(legal_indices)} legal rollout(s); at least 2 are needed",
            cost_spread_s=0.0,
            legal_count=len(legal_indices),
        )
    legal_costs = [float(costs[index]) for index in legal_indices]
    if any(not math.isfinite(value) for value in legal_costs):
        raise RewardError("rollout costs must be finite")
    mean = sum(legal_costs) / len(legal_costs)
    variance = sum((value - mean) ** 2 for value in legal_costs) / len(legal_costs)
    std = math.sqrt(variance)
    spread = float(max(legal_costs) - min(legal_costs))
    if spread <= MIN_COST_SPREAD_S or std <= 0.0:
        return GroupAdvantages(
            costs=[float(value) for value in costs],
            advantages=advantages,
            mean_cost_s=float(mean),
            std_cost_s=float(std),
            skipped=True,
            reason=f"cost spread {spread:.3e} s is below {MIN_COST_SPREAD_S:.0e} s",
            cost_spread_s=spread,
            legal_count=len(legal_indices),
        )
    for index in legal_indices:
        advantages[index] = float((mean - float(costs[index])) / (std + float(eps)))
    return GroupAdvantages(
        costs=[float(value) for value in costs],
        advantages=advantages,
        mean_cost_s=float(mean),
        std_cost_s=float(std),
        skipped=False,
        reason="",
        cost_spread_s=spread,
        legal_count=len(legal_indices),
    )


def build_loss(
    log_probabilities: Sequence[torch.Tensor],
    entropies: Sequence[torch.Tensor],
    advantages: Sequence[float],
    *,
    beta: float,
) -> torch.Tensor:
    """``mean(-A_k * log p_k) - beta * mean(H_k)``.

    ``entropies`` is the per-rollout mean entropy over its random decision steps
    (``sum of step entropies / decision step count``), so ``beta`` weights the
    mean per-decision-step entropy.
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
    policy_loss = -(advantage.detach() * logp).mean()
    return policy_loss - float(beta) * entropy.mean()


def entropy_coefficient(base: float, *, epoch: int, max_epochs: int, decay: str) -> float:
    if decay in (None, "", "none", "constant"):
        return float(base)
    if decay != "linear":
        raise ValueError(f"unknown entropy_decay {decay!r}")
    if max_epochs <= 1:
        return float(base)
    fraction = min(1.0, max(0.0, float(epoch) / float(max_epochs - 1)))
    return float(base) * (1.0 - fraction)


def sampling_temperature(base: float, *, epoch: int, max_epochs: int, decay: str) -> float:
    if decay in (None, "", "none", "constant"):
        return float(base)
    if decay != "linear":
        raise ValueError(f"unknown temperature_decay {decay!r}")
    if max_epochs <= 1:
        return float(base)
    fraction = min(1.0, max(0.0, float(epoch) / float(max_epochs - 1)))
    return float(base) * (1.0 - 0.5 * fraction)
