"""Execution state ledger for the closed-loop experiments (plan 2.2).

Each task carries the four state classes the plan requires -- planned
coverage, actual execution, reviewed residual and execution history --
plus the geometric coverage accounting. Task completion is judged by the
reviewed residual; final acceptance is judged by the independent
evaluator on the true residual. Target identity survives the residual
splitting or merging between rounds: every round's routes are mapped
back to the target they acted on, and new targets inherit the id of the
previous target they overlap most, so per-target history is never lost
to renumbering.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from PRISM.system.decon import dirty_pixels


@dataclass
class TargetRecord:
    """One cleaning target and its cross-round execution history."""

    target_id: int
    born_round: int
    parent_id: Optional[int]
    area_px: float
    entries: List[Dict[str, object]] = field(default_factory=list)


@dataclass
class RoundRecord:
    """What happened in one feedback round."""

    round_index: int
    routes: List[Dict[str, object]]
    contacted_px: float
    cleaned_px: float
    residual_before_px: float
    residual_after_px: float
    predicted_time_s: float
    stop_reason: Optional[str] = None
    primitive_counts: Dict[str, int] = field(default_factory=dict)
    disabled_families: List[str] = field(default_factory=list)
    interrupted: bool = False


class LoopState:
    """Mutable execution state of one task across feedback rounds."""

    def __init__(self, dirt_mask: np.ndarray) -> None:
        mask = np.asarray(dirt_mask)
        if mask.ndim != 2:
            raise ValueError(f"dirt mask must be 2D, got shape {mask.shape}")
        self.initial_dirt_px = float((mask > 0).sum())
        # ``true_dirt`` is the simulated world; ``perceived_dirt`` is what
        # the decision module may see (identical here: accurate perception,
        # plan 7.2 stage one).
        self.true_dirt = (mask > 0).astype(np.float32)
        self.perceived_dirt = self.true_dirt.copy()
        self.contact_count = np.zeros(mask.shape, dtype=np.uint8)
        self.rounds: List[RoundRecord] = []
        self.targets: Dict[int, TargetRecord] = {}
        self.cumulative_time_s = 0.0
        self._next_target_id = 0

    # -- residuals -------------------------------------------------------
    @property
    def true_residual_px(self) -> float:
        """Remaining dirt as area-equivalent pixels.

        Under the primary binary decontamination model this is exactly
        the dirty pixel count; under a fractional-removal sensitivity
        model it is the remaining dirt mass, which decays geometrically
        instead of never reaching zero. Pixel counting (``> 0``) would
        make fractional residue look permanent, so both the stop rule and
        acceptance are stated in this mass unit.
        """

        return float(self.true_dirt.sum())

    @property
    def perceived_residual_px(self) -> float:
        return float(self.perceived_dirt.sum())

    def planning_mask(self) -> np.ndarray:
        """The mask the planner is allowed to see this round."""

        return dirty_pixels(self.perceived_dirt)

    # -- target bookkeeping ----------------------------------------------
    def register_round_targets(
        self,
        round_index: int,
        target_masks: List[np.ndarray],
        route_summaries: List[Dict[str, object]],
    ) -> List[int]:
        """Map this round's routes onto stable target ids.

        A route's target mask is the region it acted on. New regions
        inherit the id of the previous-round target with the largest
        overlap, so split or merged residuals keep their history.
        """

        target_ids: List[int] = []
        # Snapshot the previous round's acted regions before mutating any
        # target: a residual that splits inside one round must see the
        # same parent regions for every child, not a partially updated
        # ledger.
        previous: Dict[int, np.ndarray] = {}
        for target_id, record in self.targets.items():
            if not record.entries:
                continue
            last = record.entries[-1]
            if last.get("round_index") == round_index - 1:
                previous[target_id] = np.asarray(
                    last["target_mask"], dtype=bool
                )
        for mask, summary in zip(target_masks, route_summaries):
            region = np.asarray(mask, dtype=bool)
            parent_id: Optional[int] = None
            best_overlap = 0
            for target_id, acted in previous.items():
                overlap = int(np.logical_and(acted, region).sum())
                if overlap > best_overlap:
                    best_overlap = overlap
                    parent_id = target_id
            if parent_id is None:
                target_id = self._next_target_id
                self._next_target_id += 1
                self.targets[target_id] = TargetRecord(
                    target_id=target_id,
                    born_round=round_index,
                    parent_id=None,
                    area_px=float(region.sum()),
                )
            else:
                target_id = parent_id
            entry = dict(summary)
            entry["round_index"] = int(round_index)
            entry["target_mask"] = region
            self.targets[target_id].entries.append(entry)
            target_ids.append(target_id)
        return target_ids
