"""Unified action representation (research plan section 2.1).

Every trajectory -- whatever primitive produced it and whichever planner
(external baselines included) emitted it -- is expressed as one flat
sequence of labeled motions before anyone costs or evaluates it. The
vocabulary is deliberately tiny and controller-shaped:

* ``sweep``     -- tool engaged on the surface, covering ground;
* ``transfer``  -- tool moving without cleaning (between passes or targets);
* ``turn``      -- a heading change the controller must pay for;
* ``contact_switch`` -- engaging or releasing the surface.

The four execution-cost components (sweep time, transfer time, turn time,
contact-switch time) are exactly the counts and lengths of these four kinds,
so costing a sequence under the frozen model never needs to know which
primitive family the trajectory came from.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

SWEEP = "sweep"
TRANSFER = "transfer"
TURN = "turn"
CONTACT_SWITCH = "contact_switch"

ACTION_KINDS = (SWEEP, TRANSFER, TURN, CONTACT_SWITCH)


@dataclass(frozen=True)
class MotionAction:
    """One labeled motion of a unified action sequence."""

    kind: str
    length_px: float = 0.0
    count: int = 1
    start_xy: Optional[Tuple[float, float]] = None
    end_xy: Optional[Tuple[float, float]] = None
    angle_deg: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in ACTION_KINDS:
            raise ValueError(f"unknown motion kind: {self.kind!r}")


@dataclass
class UnifiedActionSequence:
    """A whole trajectory as one ordered list of labeled motions."""

    instance_id: str = ""
    primitive_type: str = ""
    actions: List[MotionAction] = field(default_factory=list)

    def extend(self, actions: List[MotionAction]) -> None:
        self.actions.extend(actions)

    def counts_by_kind(self) -> Dict[str, int]:
        counts = {kind: 0 for kind in ACTION_KINDS}
        for action in self.actions:
            counts[action.kind] += int(action.count)
        return counts

    def components(self) -> Dict[str, float]:
        """The four execution-cost components, in planner pixel units."""

        sweep_length_px = 0.0
        transfer_length_px = 0.0
        turn_count = 0
        contact_switch_count = 0
        for action in self.actions:
            if action.kind == SWEEP:
                sweep_length_px += float(action.length_px)
            elif action.kind == TRANSFER:
                transfer_length_px += float(action.length_px)
            elif action.kind == TURN:
                turn_count += int(action.count)
            elif action.kind == CONTACT_SWITCH:
                contact_switch_count += int(action.count)
        return {
            "sweep_length_px": float(sweep_length_px),
            "transfer_length_px": float(transfer_length_px),
            "turn_count": int(turn_count),
            "contact_switch_count": int(contact_switch_count),
        }

    def time_s(self, execution_model) -> float:
        """Predicted execution time under a frozen execution cost model."""

        components = self.components()
        return float(
            execution_model.time_s(
                sweep_length_px=components["sweep_length_px"],
                transfer_length_px=components["transfer_length_px"],
                turn_count=int(components["turn_count"]),
                contact_switch_count=int(components["contact_switch_count"]),
            )
        )
