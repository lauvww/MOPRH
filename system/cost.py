"""Weights of the unified multi-candidate trajectory cost.

This value type lives in its own leaf module so the low-level ``settings``
module (which exposes the same weights as a property for config round-trips)
can import it without reaching up into ``selection`` and creating a layering
back-edge.

The frozen execution cost model lives here too: it is the single source of
truth for how motion geometry turns into predicted execution time. PRISM's
candidate selection and the ``system`` layer's evaluator both read the same
instance, so a trajectory is never costed by two different controllers.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CandidateCostWeights:
    """Weights of the unified multi-objective candidate cost.

    ``action_complexity`` defaults to zero because encoded action points
    are a representation-scale metric, not an execution-complexity driver
    (plan 2.1): the frozen controller cost prices sweep/transfer/turn/
    contact-switch time and has no point-count term, and point counts
    differ by encoding family rather than by execution difficulty. The
    term stays computed and audited; it just does not steer selection by
    default. ``settings`` is the configuration entry point and always
    passes explicit values, so this default only covers direct
    construction.
    """

    coverage_loss: float = 1.0
    path_length: float = 0.3
    action_complexity: float = 0.0
    overlap_penalty: float = 0.3


@dataclass(frozen=True)
class ExecutionCostModel:
    """Controller-level execution cost model, frozen per experiment.

    Predicted execution time of a motion is the sum of four components:
    sweep time (tool on the surface, covering ground), transfer time (tool
    off the surface, moving between passes or targets), turn time (heading
    changes) and contact-switch time (engaging/disengaging the surface).
    Lengths are pixel quantities converted with ``mm_per_px``; the model
    itself is expressed in physical controller units.
    """

    sweep_speed_mm_s: float = 50.0
    transfer_speed_mm_s: float = 120.0
    turn_time_s: float = 0.4
    contact_switch_time_s: float = 0.25
    mm_per_px: float = 1.0

    def time_s(
        self,
        *,
        sweep_length_px: float,
        transfer_length_px: float,
        turn_count: int,
        contact_switch_count: int,
    ) -> float:
        sweep_mm = max(0.0, float(sweep_length_px)) * float(self.mm_per_px)
        transfer_mm = max(0.0, float(transfer_length_px)) * float(self.mm_per_px)
        return float(
            sweep_mm / max(1e-9, float(self.sweep_speed_mm_s))
            + transfer_mm / max(1e-9, float(self.transfer_speed_mm_s))
            + max(0, int(turn_count)) * float(self.turn_time_s)
            + max(0, int(contact_switch_count))
            * float(self.contact_switch_time_s)
        )

    def as_dict(self) -> dict:
        return {
            "sweep_speed_mm_s": float(self.sweep_speed_mm_s),
            "transfer_speed_mm_s": float(self.transfer_speed_mm_s),
            "turn_time_s": float(self.turn_time_s),
            "contact_switch_time_s": float(self.contact_switch_time_s),
            "mm_per_px": float(self.mm_per_px),
        }


def default_execution_model(settings) -> ExecutionCostModel:
    """Frozen execution model for a representation calibration.

    The four controller constants are decision-layer defaults; only the
    pixel-to-millimetre factor comes from the representation settings, so cost
    is expressed in one physical unit across both layers.
    """

    return ExecutionCostModel(
        mm_per_px=float(settings.deployment_mm_per_px),
    )
