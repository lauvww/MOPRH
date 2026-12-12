"""The single execution-cost implementation of the whole pipeline.

Every time number in this repository -- node internal cost, directed
transition cost, initial-pose cost, exported trajectory price -- comes from
``ExecutionCostModel.time_s``. There is deliberately no second formula, no
per-method cost override and no learned surrogate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from ..configuration import config_root, load_yaml, resolve_turn_threshold


@dataclass(frozen=True)
class ExecutionCostModel:
    sweep_speed_mm_s: float
    transfer_speed_mm_s: float
    turn_time_s: float
    contact_switch_time_s: float
    mm_per_px: float
    turn_threshold_deg: float

    def __post_init__(self) -> None:
        for name in ("sweep_speed_mm_s", "transfer_speed_mm_s", "mm_per_px"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a positive finite value")
        for name in ("turn_time_s", "contact_switch_time_s"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite non-negative value")
        if not math.isfinite(float(self.turn_threshold_deg)) or not 0.0 <= float(
            self.turn_threshold_deg
        ) <= 180.0:
            raise ValueError("turn_threshold_deg must be in [0, 180]")

    def time_s(
        self,
        *,
        sweep_length_px: float,
        transfer_length_px: float,
        turn_count: int,
        contact_switch_count: int,
    ) -> float:
        return float(
            max(0.0, float(sweep_length_px)) * self.mm_per_px / self.sweep_speed_mm_s
            + max(0.0, float(transfer_length_px)) * self.mm_per_px / self.transfer_speed_mm_s
            + max(0, int(turn_count)) * self.turn_time_s
            + max(0, int(contact_switch_count)) * self.contact_switch_time_s
        )

    def as_dict(self) -> dict:
        return {
            "sweep_speed_mm_s": float(self.sweep_speed_mm_s),
            "transfer_speed_mm_s": float(self.transfer_speed_mm_s),
            "turn_time_s": float(self.turn_time_s),
            "contact_switch_time_s": float(self.contact_switch_time_s),
            "mm_per_px": float(self.mm_per_px),
            "turn_threshold_deg": float(self.turn_threshold_deg),
        }


def decision_config_path() -> Path:
    return config_root() / "decision.yaml"


def load_execution_cost_model(mm_per_px: float, path=None) -> ExecutionCostModel:
    """Build the model from ``configs/decision.yaml`` (the only cost source)."""

    config = load_yaml(Path(path) if path else decision_config_path())
    decision = config.get("decision", {})
    names = {
        "sweep_speed_mm_s": "execution_sweep_speed_mm_s",
        "transfer_speed_mm_s": "execution_transfer_speed_mm_s",
        "turn_time_s": "execution_turn_time_s",
        "contact_switch_time_s": "execution_contact_switch_time_s",
    }
    missing = [key for key in names.values() if key not in decision]
    if missing:
        raise ValueError(f"{path or decision_config_path()}: missing decision cost values: {missing}")
    # The turn threshold comes from the same resolver the representation layer
    # uses to measure in-pass turns, so both sides count turns on one scale.
    return ExecutionCostModel(
        mm_per_px=float(mm_per_px),
        turn_threshold_deg=resolve_turn_threshold(config),
        **{field: float(decision[source]) for field, source in names.items()},
    )
