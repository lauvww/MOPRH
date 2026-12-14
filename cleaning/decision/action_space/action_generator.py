"""Generate the legal action set for one problem at one point of the decision.

Two sources of legality, one for each layer of the vocabulary:

* **structure** -- ``constraint_manager.allowed_mask(structure, problem, state)``
  decides which node may be taken next, and ``is_complete`` decides whether a
  ``FINISH_PLAN`` is even a coherent action. This module calls those functions;
  it does not restate plan exclusivity, mandatory slots, variant uniqueness or
  route feasibility.
* **geometry** -- the discrete options enumerated by
  ``cleaning.primitives.parametric`` for each target. An option that the
  generator refused is not an action: its refusal is recorded in
  ``GeometryOptions.refused`` so the decision's audit can say why.

The split matters for correctness. If the action generator also encoded "a
plan's slots are mandatory", the mask and the validator could drift; instead the
structural part is a projection of one predicate, and the geometry part is a
choice over already-instantiated, already-measured candidates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..constraint_manager import (
    JointState,
    PlanStructure,
    allowed_mask,
    is_complete,
)
from .action_schema import (
    Action,
    ActionKind,
    ActionSpace,
    DecompositionSelection,
    DirectionSelection,
    FinishPlan,
    MergeGroupSelection,
    NextUnitSelection,
    OrientationSelection,
    PlanSelection,
    PrimitiveSelection,
    StartSideSelection,
)

_GEOMETRY_KIND_ORDER = (
    ActionKind.SELECT_PLAN,
    ActionKind.SELECT_PRIMITIVE,
    ActionKind.SELECT_ORIENTATION,
    ActionKind.SELECT_START_SIDE,
    ActionKind.SELECT_DECOMPOSITION,
    ActionKind.SELECT_MERGE_GROUP,
    ActionKind.SELECT_NEXT_UNIT,
    ActionKind.SELECT_DIRECTION,
    ActionKind.FINISH_PLAN,
)


def _sort_actions(actions: List[Action]) -> List[Action]:
    """Stable order: by kind (vocabulary order), then by target, then by index."""

    order = {kind.value: index for index, kind in enumerate(_GEOMETRY_KIND_ORDER)}
    return sorted(
        actions,
        key=lambda action: (
            order.get(action.kind.value, len(order)),
            action.target_id,
            action.payload.option_index,
            action.payload.value,
            getattr(action.payload, "node_index", -1),
        ),
    )


def _number(actions: List[Action]) -> Tuple[Action, ...]:
    return tuple(
        Action(index=index, payload=action.payload)
        for index, action in enumerate(_sort_actions(actions))
    )


@dataclass(frozen=True)
class GeometryOptions:
    """The discrete geometry choices one problem declares, per target.

    ``options`` is the *actionable* subset, in a stable order. ``refused`` keeps
    every option the generators measured and rejected, with the measured
    reason. Keeping both is what makes "the model could not do better" a
    checkable claim instead of an excuse.
    """

    #: target_id -> family -> ordered option records (from the generators)
    options: Dict[str, Dict[str, Tuple[Dict[str, Any], ...]]] = field(default_factory=dict)
    #: target_id -> family -> refused option records with reasons
    refused: Dict[str, Dict[str, Tuple[Dict[str, Any], ...]]] = field(default_factory=dict)
    #: target_id -> merge groups that are geometrically legal
    merge_groups: Dict[str, Tuple[Tuple[str, ...], ...]] = field(default_factory=dict)

    def families(self, target_id: str) -> Tuple[str, ...]:
        return tuple(self.options.get(str(target_id), {}).keys())

    def records(self, target_id: str, family: str) -> Tuple[Dict[str, Any], ...]:
        return self.options.get(str(target_id), {}).get(str(family), ())

    def option_count(self, target_id: str) -> int:
        return sum(
            len(items) for items in self.options.get(str(target_id), {}).values()
        )

    def as_dict(self) -> Dict[str, Any]:
        return {
            "targets": sorted(self.options),
            "option_counts": {
                target: {
                    family: len(items)
                    for family, items in self.options[target].items()
                }
                for target in sorted(self.options)
            },
            "refused_counts": {
                target: {
                    family: len(items)
                    for family, items in self.refused.get(target, {}).items()
                }
                for target in sorted(self.refused)
            },
            "merge_groups": {
                target: [list(group) for group in groups]
                for target, groups in sorted(self.merge_groups.items())
            },
        }


@dataclass(frozen=True)
class GeometryChoice:
    """The geometry decisions already committed for one target."""

    target_id: str
    family: str = ""
    option_index: int = -1
    orientation_index: int = -1
    start_side: str = ""
    travel_direction: str = ""
    decomposition_index: int = -1
    merge_group: Tuple[str, ...] = ()

    def as_dict(self) -> Dict[str, Any]:
        return {
            "target_id": str(self.target_id),
            "family": str(self.family),
            "option_index": int(self.option_index),
            "orientation_index": int(self.orientation_index),
            "start_side": str(self.start_side),
            "travel_direction": str(self.travel_direction),
            "decomposition_index": int(self.decomposition_index),
            "merge_group": list(self.merge_group),
        }


def geometry_actions(
    target_id: str, options: GeometryOptions, choice: Optional[GeometryChoice] = None
) -> List[Action]:
    """The geometry actions still available for one target.

    Once a family is chosen the other families are gone (a target is swept one
    way); within the chosen family, the axis, the start side and the
    decomposition remain independent choices until a plan is committed.
    """

    chosen = choice or GeometryChoice(target_id=target_id)
    actions: List[Action] = []
    families = options.families(target_id)
    if chosen.family:
        families = tuple(name for name in families if name == chosen.family)
    for family in families:
        records = options.records(target_id, family)
        if family in ("area", "contour", "branch"):
            actions.append(
                Action(
                    index=-1,
                    payload=PrimitiveSelection(
                        target_id=target_id, option_index=0, value=family, family=family
                    ),
                )
            )
        if family == "area":
            for index, record in enumerate(records):
                actions.append(
                    Action(
                        index=-1,
                        payload=OrientationSelection(
                            target_id=target_id,
                            option_index=index,
                            value=str(record["parameters"].get("sweep_axis_key", "")),
                        ),
                    )
                )
            for side in ("low", "high"):
                actions.append(
                    Action(
                        index=-1,
                        payload=StartSideSelection(
                            target_id=target_id, option_index=0, value=side
                        ),
                    )
                )
            for direction in ("forward", "reverse"):
                actions.append(
                    Action(
                        index=-1,
                        payload=DirectionSelection(
                            target_id=target_id,
                            option_index=0,
                            value=direction,
                            geometry_unit_id="",
                        ),
                    )
                )
        if family == "decomposition":
            for index, record in enumerate(records):
                mode = str(record["parameters"].get("effective_mode", "whole"))
                actions.append(
                    Action(
                        index=-1,
                        payload=DecompositionSelection(
                            target_id=target_id, option_index=index, value=mode
                        ),
                    )
                )
    for group in options.merge_groups.get(target_id, ()):
        actions.append(
            Action(
                index=-1,
                payload=MergeGroupSelection(
                    target_id=target_id,
                    option_index=0,
                    value="+".join(group),
                    merge_group=tuple(group),
                ),
            )
        )
    return actions


def structural_actions(
    problem, structure: PlanStructure, state: JointState
) -> List[Action]:
    """The legal node choices, straight from ``constraint_manager.allowed_mask``."""

    mask = allowed_mask(structure, problem, state)
    actions: List[Action] = []
    for index in np.flatnonzero(mask):
        node = problem.nodes[int(index)]
        group = structure.catalog.groups[structure.node_group[int(index)]]
        actions.append(
            Action(
                index=-1,
                payload=NextUnitSelection(
                    target_id=node.target_id,
                    option_index=int(index),
                    value=node.variant_id,
                    node_index=int(index),
                    unit_id=node.unit_id,
                ),
            )
        )
        if state.chosen[structure.node_group[int(index)]] == -1:
            actions.append(
                Action(
                    index=-1,
                    payload=PlanSelection(
                        target_id=node.target_id,
                        option_index=int(index),
                        value=structure.plan_ids[structure.node_plan[int(index)]],
                        group_id=group.group_id,
                        plan_id=structure.plan_ids[structure.node_plan[int(index)]],
                    ),
                )
            )
    return actions


def build_action_space(
    problem,
    structure: PlanStructure,
    state: JointState,
    *,
    options: Optional[GeometryOptions] = None,
    choices: Optional[Dict[str, GeometryChoice]] = None,
    include_geometry: bool = True,
) -> ActionSpace:
    """Every legal action right now, in a stable order.

    ``FINISH_PLAN`` is present exactly when the structural decision is already
    complete -- i.e. when ``constraint_manager.is_complete`` says so. It is not a
    "stop early" action, because stopping early is not legal.
    """

    actions: List[Action] = []
    if include_geometry and options is not None:
        for target_id in sorted(options.options):
            actions.extend(
                geometry_actions(
                    target_id, options, (choices or {}).get(target_id)
                )
            )
    actions.extend(structural_actions(problem, structure, state))
    if is_complete(structure, state):
        actions.append(Action(index=-1, payload=FinishPlan(value="complete")))
    return ActionSpace(actions=_number(actions))
