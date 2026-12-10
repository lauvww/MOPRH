"""Decision-layer settings: the knobs PRISM deliberately does not own.

PRISM's ``ActionPointSettings`` describes the physical representation (tool
size, spacing, processing scale, which candidate families exist). Everything
that expresses a *preference* -- what a metre of sweeping is worth against a
metre of transfer, how much coverage a candidate may give up before it is
disqualified, which weighting the multi-objective cost uses -- lives here.

That split is the point of the layered design: changing the decision changes
this configuration, and the representation corpus stays untouched and
comparable across decisions. The two layers live in one repository but their
configuration is never merged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from PRISM.utils.settings import ActionPointSettings, config_get

from .cost import CandidateCostWeights, ExecutionCostModel


@dataclass(frozen=True)
class DecisionSettings:
    """Resolved decision preferences for one experiment arm."""

    candidate_cost_model: str = "normalized_length"
    coverage_sacrifice_tolerance: float = 0.001
    weights: CandidateCostWeights = CandidateCostWeights()
    execution_model: Optional[ExecutionCostModel] = None

    @property
    def uses_execution_time_cost(self) -> bool:
        return str(self.candidate_cost_model) == "execution_time"

    def as_dict(self) -> Dict[str, object]:
        return {
            "candidate_cost_model": str(self.candidate_cost_model),
            "coverage_sacrifice_tolerance": float(
                self.coverage_sacrifice_tolerance
            ),
            "weights": {
                "coverage_loss": float(self.weights.coverage_loss),
                "path_length": float(self.weights.path_length),
                "action_complexity": float(self.weights.action_complexity),
                "overlap_penalty": float(self.weights.overlap_penalty),
            },
            "execution_model": (
                self.execution_model.as_dict() if self.execution_model else None
            ),
        }


def _float(config: Any, key: str, default: float) -> float:
    value = config_get(config, key, default)
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be a finite number") from exc
    return parsed


def resolve_decision_settings(
    config: Any, prism_settings: ActionPointSettings
) -> DecisionSettings:
    """Resolve decision preferences from a config document.

    The controller parameters default to the frozen values; ``mm_per_px`` is
    read from the representation calibration so cost is expressed in one
    physical unit across both repositories.
    """

    model_name = str(
        config_get(config, "decision.candidate_cost_model", "normalized_length")
    )
    if model_name not in ("normalized_length", "execution_time"):
        raise ValueError(
            "decision.candidate_cost_model must be 'normalized_length' or "
            f"'execution_time', got {model_name!r}"
        )
    tolerance = _float(
        config, "decision.coverage_sacrifice_tolerance", 0.001
    )
    if not 0.0 <= tolerance <= 1.0:
        raise ValueError("decision.coverage_sacrifice_tolerance must be in [0, 1]")

    weights = CandidateCostWeights(
        coverage_loss=_float(config, "decision.cost_weight_coverage_loss", 1.0),
        path_length=_float(config, "decision.cost_weight_path_length", 0.3),
        action_complexity=_float(
            config, "decision.cost_weight_action_complexity", 0.0
        ),
        overlap_penalty=_float(
            config, "decision.cost_weight_overlap_penalty", 0.3
        ),
    )
    execution_model = ExecutionCostModel(
        sweep_speed_mm_s=_float(
            config, "decision.execution_sweep_speed_mm_s", 50.0
        ),
        transfer_speed_mm_s=_float(
            config, "decision.execution_transfer_speed_mm_s", 120.0
        ),
        turn_time_s=_float(config, "decision.execution_turn_time_s", 0.4),
        contact_switch_time_s=_float(
            config, "decision.execution_contact_switch_time_s", 0.25
        ),
        mm_per_px=float(prism_settings.deployment_mm_per_px),
    )
    return DecisionSettings(
        candidate_cost_model=model_name,
        coverage_sacrifice_tolerance=tolerance,
        weights=weights,
        execution_model=execution_model,
    )
