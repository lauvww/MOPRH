"""Three-way sequencing comparison: what each input representation buys.

Sequencing can only be as good as what it is told about the geometry. This
module runs the same masks through three arms that differ *only* in that input,
and scores each arm's order on **one shared yardstick**.

The arms
--------

``greedy_2opt``
    Deterministic insertion + 2-opt over the arbitrated visits, using real
    entry/exit poses and the frozen execution model. The reference an ordering
    must beat.

``legacy_pseudo_coords``
    The historical learned-policy input, reproduced deliberately: transitions
    priced from bounding-box centroid to bounding-box centroid with no heading
    term, and a synthetic circle layout for the encoder's coordinate branch.
    This is a faithful copy of the pipeline being replaced -- not a strawman --
    so the change is measured rather than asserted.

``real_coords``
    The same trained policy, decoded from real exit->entry transitions and the
    visits' real relative layout in millimetres.

The shared yardstick
--------------------

All three arms are scored by ``DecisionProblem.total_time_s`` over **one
target-level problem**: one candidate per target (the arbiter's choice), real
poses, frozen cost model, cleaning billed once per visit, transfers once per
gap, open path. That node set is identical for every arm, so the only thing
that can differ between the scores is the *order* -- which is precisely the
thing an input representation influences. Scoring each arm on its own matrices
would make the comparison circular: the arm that prices transfers differently
would also be scored differently.

The candidate-level GTSP arm (stage 2) is reported as an **extra** row and is
labelled as such, because it is not comparable to the three above: it has the
additional freedom of choosing which pool member to run, so its lower total is
partly candidate choice, not better ordering.

``legal`` is reported per arm: a sequence must visit every cluster exactly once
and every transition it uses must be feasible. An illegal order is reported as
illegal with a reason -- never silently dropped and never repaired, because
repairing it would hide the failure the comparison exists to show.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from PRISM.utils.planner import action_routes_for_mask

from .cost import ExecutionCostModel, default_execution_model
from .decision_problem import (
    DecisionProblem,
    DecisionProblemError,
    build_decision_problem,
)
from .decision_settings import DecisionSettings, resolve_decision_settings
from .gtsp_decoder import build_target_level_problem, decode_gtsp
from .ordering_policy import OrderingPolicy
from .plan import (
    TargetDecision,
    arbitrate_target,
    declared_carrier_decision,
    improve_order,
    refresh_decision_geometry,
)

#: Arm identifiers of the comparable three-way comparison, in report order.
ARMS = ("greedy_2opt", "legacy_pseudo_coords", "real_coords")

#: The candidate-level arm's identifier. Deliberately outside ``ARMS``: it does
#: not share the node set, so it is not part of the like-for-like comparison.
CANDIDATE_LEVEL_ARM = "gtsp_candidate_level"


@dataclass
class ArmResult:
    """One arm's ordering and its score on the shared yardstick."""

    arm: str
    sequence: List[int]
    candidate_ids: List[str]
    total_time_s: float
    transfer_time_s: float
    internal_time_s: float
    execution_length_px: float
    legal: bool
    legality_note: str
    comparable: bool = True

    def as_row(self) -> Dict[str, object]:
        return {
            "arm": self.arm,
            "order": ",".join(self.candidate_ids),
            "total_time_s": _rounded(self.total_time_s),
            "transfer_time_s": _rounded(self.transfer_time_s),
            "internal_time_s": _rounded(self.internal_time_s),
            "execution_length_px": _rounded(self.execution_length_px),
            "legal": bool(self.legal),
            "legality_note": self.legality_note,
            "comparable": bool(self.comparable),
        }


@dataclass
class ImageResult:
    image_id: str
    target_count: int
    candidate_count: int
    arms: List[ArmResult]
    pool_candidate_count: int = 0

    def arm(self, name: str) -> Optional[ArmResult]:
        for result in self.arms:
            if result.arm == name:
                return result
        return None

    def as_row(self) -> Dict[str, object]:
        return {
            "image_id": self.image_id,
            "targets": int(self.target_count),
            "candidates": int(self.candidate_count),
            "pool_candidates": int(self.pool_candidate_count),
            "arms": [arm.as_row() for arm in self.arms],
        }


def _rounded(value: float) -> float:
    number = float(value)
    return number if math.isfinite(number) else float("nan")


def decisions_for_routes(
    routes: Sequence[Dict[str, object]],
    settings,
    decision: DecisionSettings,
) -> List[TargetDecision]:
    """Arbitrate every route and describe the motion that will actually run.

    The routes handed in still carry their *declared* carrier (pool index 0),
    because arbitration has not been applied to them yet. Re-reading the
    motion fields off those routes would therefore price the declared carrier
    while claiming to describe the arbiter's choice -- on a large stain that
    is the difference between a branch sweep and the area sweep that actually
    cleans it (a 3x error in internal cleaning time).

    So when the arbiter disagrees with the declared carrier, this function
    reads the winning member's own components from the candidate row. When it
    agrees, the route already describes the right motion and is used as-is
    (the route's decomposition is the more precise figure because it follows
    the exported program rather than the pool summary).
    """

    decisions: List[TargetDecision] = []
    for route in routes:
        item = arbitrate_target(route, settings, decision)
        if item is None:
            item = declared_carrier_decision(route, settings, decision)
        if item is None:
            continue
        if item.declared_only or _declared_index(route) == item.chosen:
            decisions.append(refresh_decision_geometry(item, route))
        else:
            decisions.append(_geometry_from_row(item, route))
    return decisions


def _declared_index(route: Dict[str, object]) -> int:
    rows = list(route.get("trajectory_candidates") or [])
    for index, row in enumerate(rows):
        if row.get("carried"):
            return index
    return 0


def _geometry_from_row(
    item: TargetDecision, route: Dict[str, object]
) -> TargetDecision:
    """Describe the arbiter's winning pool member, not the declared carrier.

    Pool rows carry the candidate's own sweep/transfer/turn/contact-switch
    components, so internal cleaning time is read from the member that was
    chosen. Terminal poses come from the route when the pools agree on family
    geometry; otherwise the candidate's own sweep polyline is used.
    """

    rows = list(route.get("trajectory_candidates") or [])
    if not (0 <= int(item.chosen) < len(rows)):
        return refresh_decision_geometry(item, route)
    row = rows[int(item.chosen)]
    item.sweep_length_px = float(row.get("sweep_length", 0.0) or 0.0)
    item.transfer_length_px = float(row.get("transfer_length", 0.0) or 0.0)
    item.turn_count = int(row.get("turn_count", 0) or 0)
    item.contact_switch_count = int(row.get("contact_switch_count", 0) or 0)
    bbox = route.get("bbox_xyxy") or route.get("path_bbox_xyxy") or [0, 0, 1, 1]
    item.centroid_xy = (
        0.5 * (float(bbox[0]) + float(bbox[2])),
        0.5 * (float(bbox[1]) + float(bbox[3])),
    )
    return item


def _score(
    arm: str,
    sequence: Sequence[int],
    problem: DecisionProblem,
    lengths: Sequence[float],
    *,
    comparable: bool = True,
) -> ArmResult:
    sequence = [int(index) for index in sequence]
    legal, note = problem.sequence_is_valid(sequence)
    internal = float(np.sum(problem.internal_time_s[sequence])) if sequence else 0.0
    transfers = sum(
        float(problem.time_s[sequence[position], sequence[position + 1]])
        for position in range(len(sequence) - 1)
    )
    length = sum(float(lengths[index]) for index in sequence)
    return ArmResult(
        arm=arm,
        sequence=sequence,
        candidate_ids=[problem.candidate_ids[index] for index in sequence],
        total_time_s=float(internal + transfers),
        transfer_time_s=float(transfers),
        internal_time_s=internal,
        execution_length_px=float(length),
        legal=bool(legal),
        legality_note=note,
        comparable=comparable,
    )


def _failed(arm: str, note: str, *, comparable: bool = True) -> ArmResult:
    return ArmResult(
        arm=arm,
        sequence=[],
        candidate_ids=[],
        total_time_s=float("nan"),
        transfer_time_s=float("nan"),
        internal_time_s=float("nan"),
        execution_length_px=float("nan"),
        legal=False,
        legality_note=note,
        comparable=comparable,
    )


def _chosen_lengths(routes: Sequence[Dict[str, object]], decisions: Sequence[TargetDecision]) -> List[float]:
    """Executed path length of each arbitrated visit, in pixels."""

    by_region = {int(route.get("region_index", -1)): route for route in routes}
    lengths: List[float] = []
    for item in decisions:
        route = by_region.get(int(item.region_index))
        if route is None:
            lengths.append(0.0)
            continue
        rows = list(route.get("trajectory_candidates") or [])
        if rows and 0 <= int(item.chosen) < len(rows):
            lengths.append(float(rows[int(item.chosen)].get("length", 0.0) or 0.0))
        else:
            lengths.append(float(route.get("route_execution_length_px", 0.0) or 0.0))
    return lengths


def _legacy_centroid_matrix(
    decisions: Sequence[TargetDecision], model: ExecutionCostModel
) -> np.ndarray:
    """The historical transition matrix, reproduced exactly.

    Centroid to centroid, travel at transfer speed plus one contact engagement,
    no heading term. A function of its own so the arm cannot drift into the
    improved definition while claiming to be the old one.
    """

    size = len(decisions)
    matrix = np.zeros((size, size), dtype=np.float64)
    for i in range(size):
        for j in range(size):
            if i == j:
                continue
            travel = math.hypot(
                float(decisions[j].centroid_xy[0]) - float(decisions[i].centroid_xy[0]),
                float(decisions[j].centroid_xy[1]) - float(decisions[i].centroid_xy[1]),
            )
            matrix[i, j] = model.time_s(
                sweep_length_px=0.0,
                transfer_length_px=travel,
                turn_count=0,
                contact_switch_count=1,
            )
    return matrix


def _circle_coords(nodes: int) -> np.ndarray:
    """The retired circle layout: a numbering artefact, not geometry."""

    if nodes <= 1:
        return np.zeros((nodes, 2), dtype=np.float64)
    angles = np.arange(nodes, dtype=np.float64) * (2.0 * math.pi / nodes)
    return np.stack([np.cos(angles), np.sin(angles)], axis=-1)


def run_image(
    image_id: str,
    mask: np.ndarray,
    settings,
    *,
    decision: Optional[DecisionSettings] = None,
    checkpoint_path=None,
    seed: int = 0,
    policy: Optional[OrderingPolicy] = None,
) -> ImageResult:
    """Run every arm on one mask and score them on one shared yardstick."""

    if decision is None:
        decision = resolve_decision_settings({}, settings)
    model: ExecutionCostModel = decision.execution_model or default_execution_model(
        settings
    )
    if policy is None and checkpoint_path is not None:
        policy = OrderingPolicy.from_checkpoint(checkpoint_path)

    routes = action_routes_for_mask(np.asarray(mask, dtype=bool), settings)
    decisions = decisions_for_routes(routes, settings, decision)
    if not decisions:
        return ImageResult(image_id=image_id, target_count=0, candidate_count=0, arms=[])

    # The yardstick: one node per target, the arbiter's chosen candidate.
    problem = build_target_level_problem(decisions, decision, settings)
    lengths = _chosen_lengths(routes, decisions)
    arms: List[ArmResult] = []

    # -- arm 1: deterministic insertion + 2-opt on real geometry ------------
    greedy = improve_order(decisions, decision, settings)
    greedy_index = {id(item): index for index, item in enumerate(decisions)}
    arms.append(
        _score(
            "greedy_2opt",
            [greedy_index[id(item)] for item in greedy],
            problem,
            lengths,
        )
    )

    # -- arm 2: the retired input, decoded with the trained policy ----------
    if policy is None:
        arms.append(
            _failed("legacy_pseudo_coords", "no checkpoint supplied; the arm cannot run")
        )
    elif len(decisions) > 2:
        legacy_matrix = _legacy_centroid_matrix(decisions, model)
        legacy_coords = _circle_coords(len(decisions))
        legacy_order = policy.tour(
            legacy_matrix,
            coords=legacy_coords,
            seed=seed,
            standardize_coords=False,
        )
        arms.append(_score("legacy_pseudo_coords", legacy_order, problem, lengths))
    else:
        # Faithful to the retired pipeline, which short-circuited <=2 targets
        # to the declared order instead of calling the policy. Reproduced so
        # the arm is a copy of the old behaviour, including its shortcuts.
        arms.append(_score("legacy_pseudo_coords", list(range(len(decisions))), problem, lengths))

    # -- arm 3: the trained policy on real geometry, cluster-constrained ---
    if policy is not None:
        try:
            arms.append(
                _score("real_coords", decode_gtsp(problem, policy, seed=seed), problem, lengths)
            )
        except DecisionProblemError as exc:
            arms.append(_failed("real_coords", f"decode failed: {exc}"))
    else:
        arms.append(_failed("real_coords", "no checkpoint supplied; the arm cannot run"))

    # -- extra: candidate-level GTSP (stage 2). NOT comparable to the three --
    # Coverage is a hard constraint, not a soft term: a candidate that gives up
    # cleaning coverage is not a legal choice however short its path is. The
    # gate that enforces this lives in the arbiter, so its survival set is
    # reused here instead of offering the decoder the whole raw pool (which
    # would let it pick, say, a short low-coverage branch sweep over the area
    # sweep that actually cleans the stain).
    pool_candidates = int(problem.num_candidates)
    if policy is not None:
        try:
            gate_survivors = _coverage_gate_by_region(routes, settings, decision)
            candidate_problem = build_decision_problem(
                routes,
                model,
                gate_by_region=gate_survivors,
                scene_id=image_id,
            )
            pool_candidates = int(candidate_problem.num_candidates)
            candidate_lengths = _candidate_lengths(candidate_problem, routes)
            arms.append(
                _score(
                    CANDIDATE_LEVEL_ARM,
                    decode_gtsp(candidate_problem, policy, seed=seed),
                    candidate_problem,
                    candidate_lengths,
                    comparable=False,
                )
            )
        except DecisionProblemError as exc:
            arms.append(
                _failed(
                    CANDIDATE_LEVEL_ARM,
                    f"candidate-level decode failed: {exc}",
                    comparable=False,
                )
            )

    return ImageResult(
        image_id=image_id,
        target_count=len(decisions),
        candidate_count=problem.num_candidates,
        arms=arms,
        pool_candidate_count=pool_candidates,
    )


def _coverage_gate_by_region(
    routes: Sequence[Dict[str, object]],
    settings,
    decision: DecisionSettings,
) -> Dict[int, List[int]]:
    """Pool indices that survive the coverage gate, per region.

    The gate is the arbiter's own rule (coverage within tolerance of the best
    member), so it is read from the arbiter rather than re-implemented: a
    second implementation of "how much coverage may be traded away" is exactly
    the kind of drift the layered split exists to prevent.
    """

    survivors: Dict[int, List[int]] = {}
    for route in routes:
        rows = list(route.get("trajectory_candidates") or [])
        if not rows:
            continue
        item = arbitrate_target(route, settings, decision)
        if item is None:
            survivors[int(route.get("region_index", -1))] = list(
                range(len(rows))
            )
            continue
        survivors[int(route.get("region_index", -1))] = [
            int(score.index) for score in item.scores if score.feasible
        ]
    return survivors


def _candidate_lengths(
    problem: DecisionProblem, routes: Sequence[Dict[str, object]]
) -> List[float]:
    """Each candidate's own path length, in pixels, from its pool row."""

    by_region = {int(route.get("region_index", -1)): route for route in routes}
    lengths: List[float] = []
    for candidate_id in problem.candidate_ids:
        region_text, pool_text = candidate_id.split(":c")
        region = int(region_text.lstrip("r"))
        pool_index = int(pool_text)
        route = by_region.get(region)
        if route is None:
            lengths.append(0.0)
            continue
        rows = list(route.get("trajectory_candidates") or [])
        if rows and pool_index < len(rows):
            lengths.append(float(rows[pool_index].get("length", 0.0) or 0.0))
        else:
            lengths.append(float(route.get("route_execution_length_px", 0.0) or 0.0))
    return lengths


def run_ablation(
    images: Sequence[Tuple[str, np.ndarray]],
    settings,
    *,
    checkpoint_path,
    decision: Optional[DecisionSettings] = None,
    seed: int = 0,
) -> List[ImageResult]:
    """Run all arms over a list of ``(image_id, mask)`` pairs, loading the policy once."""

    policy = OrderingPolicy.from_checkpoint(checkpoint_path)
    return [
        run_image(
            image_id,
            mask,
            settings,
            decision=decision,
            checkpoint_path=checkpoint_path,
            seed=seed,
            policy=policy,
        )
        for image_id, mask in images
    ]


def summarize(results: Sequence[ImageResult]) -> List[Dict[str, object]]:
    """Aggregate one block per arm: totals, means and legality counts.

    Only the comparable arms get a relative improvement against
    ``greedy_2opt``; the candidate-level row is listed with its own totals and
    no comparison column, because its node set differs.
    """

    blocks: List[Dict[str, object]] = []
    names = list(ARMS) + [CANDIDATE_LEVEL_ARM]
    reference: Dict[str, float] = {}
    for name in names:
        values = [
            result.arm(name)
            for result in results
            if result.arm(name) is not None
        ]
        finite = [arm for arm in values if arm is not None and math.isfinite(arm.total_time_s)]
        block: Dict[str, object] = {
            "arm": name,
            "images": len(values),
            "legal_images": sum(1 for arm in values if arm is not None and arm.legal),
            "scored_images": len(finite),
            "total_time_s": round(sum(arm.total_time_s for arm in finite), 6),
            "total_transfer_time_s": round(
                sum(arm.transfer_time_s for arm in finite), 6
            ),
            "total_execution_length_px": round(
                sum(arm.execution_length_px for arm in finite), 6
            ),
            "mean_time_s": (
                round(sum(arm.total_time_s for arm in finite) / len(finite), 6)
                if finite
                else None
            ),
        }
        if name == "greedy_2opt":
            reference["total"] = float(block["total_time_s"])
        blocks.append(block)

    baseline = reference.get("total", 0.0)
    for block in blocks:
        arm_total = block["total_time_s"]
        block["comparable"] = block["arm"] in ARMS
        if (
            block["arm"] in ARMS
            and baseline
            and isinstance(arm_total, (int, float))
            and math.isfinite(float(arm_total))
        ):
            block["relative_to_greedy"] = round(
                float(arm_total) / float(baseline) - 1.0, 6
            )
        else:
            block["relative_to_greedy"] = None
    return blocks
