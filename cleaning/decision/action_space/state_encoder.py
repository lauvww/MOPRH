"""Encode a ``JointState`` plus the committed geometry into feature vectors.

The existing 22 feature columns describe a *node*: which primitive it is, what it
costs, which slot and plan it belongs to. They cannot describe the *situation the
policy is in*: how much of the required work is left, how expensive the route has
become so far, and which geometry was chosen for each target. Those are state
facts, and this module is where they become numbers.

Two blocks, and the split is not cosmetic:

* **static** -- one row per node, a function of the problem and the committed
  geometry only. The geometry parameters (axis index, start side, direction,
  strip order, decomposition mode, merged-or-not), how many geometry options the
  target has, and how much of the target the chosen geometry claims to cover.
  The frozen encoder consumes these once, in ``prepare``.
* **dynamic** -- a handful of scalars that change every step (remaining required
  slots, how many plan groups are committed, where the accumulated cost sits in
  its feasible range). They are broadcast over nodes and fed to the adapter's
  geometry branch at each decoder step, because re-running the frozen encoder per
  step would be the only alternative and that is not affordable.

Nothing here normalises by a constant that training or inference could disagree
on: option counts use ``log1p``, the axis index divides by the target's own
option count, and the cost quantile divides by the current cost plus its own
scale. A missing value is ``0.0`` and is only used where "absent" and "zero" mean
the same thing to the network.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..constraint_manager import JointState, PlanStructure, is_complete
from .action_schema import NUM_ACTION_KINDS, ActionKind, action_kind_index
from .action_generator import GeometryChoice, GeometryOptions

#: The static geometry block's column order. Index-based, so it is provenance:
#: appending is fine, reordering breaks every adapter trained before the change.
GEOMETRY_STATIC_NAMES: Tuple[str, ...] = (
    "axis_index_fraction",
    "start_side_high",
    "travel_reverse",
    "strip_order_code",
    "decomposition_mode_code",
    "merged_target",
    "geometry_option_count",
    "chosen_coverage_fraction",
    "family_area",
    "family_contour",
    "family_branch",
    "family_decomposition",
)
GEOMETRY_STATIC_DIM = len(GEOMETRY_STATIC_NAMES)

#: The dynamic block's column order.
GEOMETRY_DYNAMIC_NAMES: Tuple[str, ...] = (
    "remaining_required_slot_fraction",
    "committed_group_fraction",
    "accumulated_cost_quantile",
    "step_fraction",
)
GEOMETRY_DYNAMIC_DIM = len(GEOMETRY_DYNAMIC_NAMES)

#: What the adapter's geometry branch consumes per node.
GEOMETRY_FEATURE_DIM = GEOMETRY_STATIC_DIM + GEOMETRY_DYNAMIC_DIM

_STRIP_ORDER_CODE = {"serpentine": 0.0, "boustrophedon": 1.0, "longest_first": 2.0}
_DECOMPOSITION_CODE = {
    "whole": 0.0,
    "split_by_constriction": 1.0,
    "split_by_concavity": 2.0,
}


class StateEncodingError(ValueError):
    """A state fact cannot be encoded without inventing a value."""


@dataclass(frozen=True)
class GeometryStateBlock:
    """Static per-node geometry features plus the raw values that explain them."""

    matrix: np.ndarray
    names: Tuple[str, ...] = GEOMETRY_STATIC_NAMES

    def __post_init__(self) -> None:
        array = np.asarray(self.matrix, dtype=np.float32)
        if array.ndim != 2 or array.shape[1] != GEOMETRY_STATIC_DIM:
            raise StateEncodingError(
                f"a geometry block must be (nodes, {GEOMETRY_STATIC_DIM}), got {array.shape}"
            )
        object.__setattr__(self, "matrix", array)


def _option_for_choice(
    options: GeometryOptions, target_id: str, choice: GeometryChoice
) -> Optional[Dict[str, Any]]:
    """The option record a committed choice points at, or ``None``."""

    family = str(choice.family or "")
    if not family:
        return None
    records = options.records(target_id, family)
    if not records:
        return None
    index = int(choice.option_index)
    if index < 0 or index >= len(records):
        return None
    return dict(records[index])


def _strip_order_value(record: Optional[Dict[str, Any]]) -> float:
    if record is None:
        return 0.0
    parameters = dict(record.get("parameters", {}))
    value = str(parameters.get("strip_order", ""))
    if value:
        return _STRIP_ORDER_CODE.get(value, 0.0)
    inner = dict(parameters.get("area", {}))
    return _STRIP_ORDER_CODE.get(str(inner.get("strip_order", "")), 0.0)


def _decomposition_value(record: Optional[Dict[str, Any]]) -> float:
    if record is None:
        return 0.0
    parameters = dict(record.get("parameters", {}))
    mode = str(parameters.get("effective_mode", ""))
    if not mode:
        mode = str(dict(parameters.get("decomposition", {})).get("mode", ""))
    return _DECOMPOSITION_CODE.get(mode, 0.0)


def _is_merged(record: Optional[Dict[str, Any]]) -> float:
    if record is None:
        return 0.0
    parameters = dict(record.get("parameters", {}))
    return 1.0 if "merge" in parameters else 0.0


def _coverage_fraction(record: Optional[Dict[str, Any]], target_area_px: float) -> float:
    if record is None or target_area_px <= 0.0:
        return 0.0
    covered = float(record.get("achieved_coverage_px", 0.0))
    return float(min(1.0, covered / target_area_px))


def build_geometry_block(
    problem,
    options: GeometryOptions,
    *,
    choices: Optional[Dict[str, GeometryChoice]] = None,
    area_by_target: Optional[Dict[str, float]] = None,
) -> GeometryStateBlock:
    """The static geometry block, one row per decision node."""

    chosen = dict(choices or {})
    areas = dict(area_by_target or {})
    rows = np.zeros((len(problem.nodes), GEOMETRY_STATIC_DIM), dtype=np.float32)
    for index, node in enumerate(problem.nodes):
        target_id = str(node.target_id)
        choice = chosen.get(target_id, GeometryChoice(target_id=target_id))
        record = _option_for_choice(options, target_id, choice)
        family = str(choice.family or (record or {}).get("family", ""))
        count = max(1, options.option_count(target_id))
        axis_index = max(0, int(choice.orientation_index))
        row = rows[index]
        row[0] = float(axis_index) / float(count)
        row[1] = 1.0 if str(choice.start_side) == "high" else 0.0
        row[2] = 1.0 if str(choice.travel_direction) == "reverse" else 0.0
        row[3] = _strip_order_value(record)
        row[4] = _decomposition_value(record)
        row[5] = _is_merged(record)
        row[6] = math.log1p(float(options.option_count(target_id))) / math.log1p(64.0)
        row[7] = _coverage_fraction(record, float(areas.get(target_id, 0.0)))
        row[8] = 1.0 if family == "area" else 0.0
        row[9] = 1.0 if family == "contour" else 0.0
        row[10] = 1.0 if family == "branch" else 0.0
        row[11] = 1.0 if family == "decomposition" else 0.0
    return GeometryStateBlock(matrix=rows)


def build_dynamic_block(
    structure: PlanStructure,
    state: JointState,
    *,
    reference_cost_s: float = 0.0,
) -> np.ndarray:
    """The dynamic scalars of one state, shape ``(GEOMETRY_DYNAMIC_DIM,)``.

    ``accumulated_cost_quantile`` is the accumulated cost divided by the cost the
    steps so far would have cost at the reference step price (the median positive
    step cost of the instance). It is therefore a ratio of order one rather than a
    raw number of seconds, so the adapter sees "expensive for how far along we
    are" instead of "expensive in absolute time". A zero-cost state maps to
    ``0.0``; that is honest, because "no cost yet" and "cost zero relative to
    nothing" are the same fact.
    """

    required = set(structure.required_slots(state.chosen))
    remaining = required.difference(state.visited_slots)
    slot_count = max(1, len(required))
    groups = max(1, structure.group_count)
    committed = sum(1 for value in state.chosen if value >= 0)
    steps = len(state.order)
    step_fraction = float(min(1.0, steps / max(1, structure.node_count)))
    if steps and reference_cost_s > 0.0:
        expected = float(reference_cost_s) * step_fraction
        quantile = float(state.cost) / max(expected, 1e-9)
    else:
        quantile = 0.0
    return np.asarray(
        [
            float(len(remaining)) / float(slot_count),
            float(committed) / float(groups),
            float(min(2.0, quantile)),
            step_fraction,
        ],
        dtype=np.float32,
    )


def assemble_geometry_features(
    static: GeometryStateBlock, dynamic: np.ndarray
) -> np.ndarray:
    """Append the dynamic block to every row of the static block."""

    matrix = np.asarray(static.matrix, dtype=np.float32)
    scalars = np.asarray(dynamic, dtype=np.float32).reshape(1, -1)
    if scalars.shape[1] != GEOMETRY_DYNAMIC_DIM:
        raise StateEncodingError(
            f"dynamic block must have {GEOMETRY_DYNAMIC_DIM} values, got {scalars.shape[1]}"
        )
    if matrix.shape[0] == 0:
        return np.zeros((0, GEOMETRY_FEATURE_DIM), dtype=np.float32)
    return np.concatenate(
        [matrix, np.repeat(scalars, matrix.shape[0], axis=0)], axis=1
    ).astype(np.float32)


def action_kind_for_node(structure: PlanStructure, state: JointState, node_index: int) -> int:
    """Which kind of action taking this node would be.

    The first unit of an uncommitted plan is a *plan* choice; any other unit is a
    *next unit* choice. That is the same distinction the decoder's logits
    already encode implicitly, made explicit here so it can be a feature.
    """

    group = structure.node_group[int(node_index)]
    plan = structure.node_plan[int(node_index)]
    if group < 0 or plan < 0:
        return action_kind_index(ActionKind.SELECT_NEXT_UNIT)
    if state.chosen[group] == -1:
        return action_kind_index(ActionKind.SELECT_PLAN)
    return action_kind_index(ActionKind.SELECT_NEXT_UNIT)


def action_kind_vector(structure: PlanStructure, state: JointState) -> np.ndarray:
    """``(nodes,)`` int64 array of each node's action kind index."""

    return np.asarray(
        [
            action_kind_for_node(structure, state, index)
            for index in range(structure.node_count)
        ],
        dtype=np.int64,
    )


def remaining_requirement_fraction(structure: PlanStructure, state: JointState) -> float:
    """Share of the currently required slots that has not run yet."""

    required = set(structure.required_slots(state.chosen))
    if not required:
        return 0.0
    return float(len(required.difference(state.visited_slots))) / float(len(required))
