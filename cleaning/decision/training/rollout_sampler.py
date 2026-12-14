"""Sample ``K`` complete, legal decisions from one encoded instance.

One encoded instance per problem per epoch, then ``K`` rollouts that share those
node embeddings. That is what makes sampling affordable: the encoder is the
expensive part (six frozen layers over every node), and re-running it per sample
would cost ``K`` times as much for no extra information.

What a sample records is exactly what the update needs and nothing that a
gradient could flow through:

* the summed log-probability of the chosen actions (a tensor, still in the graph);
* the summed per-step entropy (a tensor, still in the graph);
* the action trace and the resulting ``DecisionResult`` cost (a float).

Legality is judged by ``validate_decision`` on the decoded result, never inferred
from the fact that the mask allowed the action. A sample that the validator
rejects is reported as illegal with its reasons, so the caller can drop it from
the update without pretending it was merely expensive.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from ..constraint_manager import (
    NoFeasibleDecisionError,
    PlanStructure,
    build_plan_structure,
    is_complete,
)
from ..contracts.decision_result import DecisionResult
from ..evaluator import evaluate_decision
from ..validator import validate_decision
from ..models.rrnco.network import EncodedInstance, RrncoJointPolicy


@dataclass(frozen=True)
class RolloutSample:
    """One decoded decision plus everything the update reads from it."""

    index: int
    seed: int
    actions: List[int]
    log_probability: torch.Tensor
    entropy: torch.Tensor
    unit_ids: List[str]
    selected_plan_ids: List[str]
    cost_s: float
    legal: bool
    failure_reasons: List[str] = field(default_factory=list)
    breakdown: Dict[str, float] = field(default_factory=dict)
    coverage_status: Dict[str, dict] = field(default_factory=dict)
    #: Geometry actions taken *before* the structural rollout, in order. Each is
    #: an ``Action.as_dict()`` record, so the audit can replay the geometry
    #: decision and rebuild the very plans that were priced.
    geometry_actions: List[Dict[str, object]] = field(default_factory=list)
    #: The geometry record of the sampled decision, i.e. what
    #: ``DecisionResult.generated_geometry_reference`` carries.
    geometry_reference: Dict[str, object] = field(default_factory=dict)
    #: The regenerated plans' measured cost, from the instantiators and
    #: ``evaluate_decision``. This -- not the pre-instantiated unit cost -- is
    #: what the reward uses, and the two are cross-checked.
    regenerated_cost_s: float = float("nan")


@dataclass(frozen=True)
class RolloutGroup:
    """Every sample of one problem, at one temperature, in one epoch."""

    instance_id: str
    temperature: float
    samples: List[RolloutSample]
    prepare_seconds: float
    decode_seconds: float

    @property
    def costs(self) -> List[float]:
        return [sample.cost_s for sample in self.samples]

    @property
    def legal_flags(self) -> List[bool]:
        return [sample.legal for sample in self.samples]

    @property
    def action_traces(self) -> List[List[int]]:
        return [sample.actions for sample in self.samples]

    def legal_samples(self) -> List[RolloutSample]:
        return [sample for sample in self.samples if sample.legal]


def decision_from_state(
    problem, structure: PlanStructure, state, *, geometry_fields=None
) -> DecisionResult:
    """The exact ``DecisionResult`` a decoded state represents.

    ``geometry_fields`` is the parametric block (``selected_primitive_types``,
    ``geometry_parameters``, ...) lifted off the plans that were instantiated.
    When it is absent the result is exactly the pre-extension one, so nothing
    about the fixed-geometry path changes.
    """

    order = [problem.nodes[index].unit_id for index in state.order]
    payload = dict(geometry_fields or {})
    if "action_sequence_audit" not in payload:
        payload["action_sequence_audit"] = [
            {"kind": "select_next_unit", "node_index": int(index),
             "unit_id": problem.nodes[index].unit_id}
            for index in state.order
        ]
    return DecisionResult(
        task_id=problem.task_id,
        selected_plan_ids=[structure.plan_ids[index] for index in state.chosen],
        selected_unit_ids=list(order),
        selected_variant_ids={
            problem.nodes[index].unit_id: problem.nodes[index].variant_id
            for index in state.order
        },
        execution_order=list(order),
        selected_primitive_types=dict(payload.get("selected_primitive_types", {})),
        geometry_parameters=dict(payload.get("geometry_parameters", {})),
        selected_decompositions=dict(payload.get("selected_decompositions", {})),
        merged_target_groups=[
            list(group) for group in payload.get("merged_target_groups", [])
        ],
        motion_directions=dict(payload.get("motion_directions", {})),
        generated_geometry_reference=dict(
            payload.get("generated_geometry_reference", {})
        ),
        action_sequence_audit=[
            dict(item) for item in payload.get("action_sequence_audit", [])
        ],
    )


def regeneration_cost(problem, result) -> Dict[str, object]:
    """Re-price a decision from its *regenerated* geometry.

    The reward must come from geometry that was instantiated from the parameter
    record, not from units that happened to be lying around. This function does
    exactly that: it rebuilds one plan per target from
    ``result.generated_geometry_reference`` with
    ``cleaning.primitives.parametric.rebuild_from_reference``, reads the declared
    per-unit sweep/turn/gap descriptors off the rebuilt units, re-prices them with
    the problem's own cost model, and compares the result with
    ``evaluate_decision`` on the original problem.

    The comparison is the point. If the two disagree, the decision was priced on
    geometry that its own record does not describe, and that must be a hard error
    -- not a slightly different reward.
    """

    from ..cost_model import load_execution_cost_model
    from ..evaluator import evaluate_decision

    references = dict(getattr(result, "generated_geometry_reference", {}) or {})
    baseline = evaluate_decision(problem, result)
    if not references:
        return {
            "regenerated": False,
            "cost_s": float(baseline["total_s"]),
            "reference_cost_s": float(baseline["total_s"]),
            "difference_s": 0.0,
            "targets": 0,
            "units": 0,
        }
    profile = dict(problem.metadata.get("tool_profile", {}))
    mm_per_px = float(profile.get("deployment_mm_per_px", 0.0))
    if mm_per_px <= 0.0:
        raise ValueError(
            "the problem carries no deployment_mm_per_px; the regenerated geometry "
            "cannot be priced with the calibrated cost model"
        )
    cost_model = load_execution_cost_model(mm_per_px)
    rebuilt_units = 0
    internal = 0.0
    for record_key, reference in sorted(references.items()):
        target_id = str(reference.get("target_id", ""))
        if not target_id:
            raise ValueError(
                f"geometry reference {record_key!r} names no target; its region mask "
                "cannot be located, so the geometry cannot be regenerated"
            )
        region = None
        for constraint in problem.coverage_constraints:
            if str(constraint.get("target_id", "")) == target_id:
                geometry = constraint.get("required_geometry")
                if isinstance(geometry, dict) and "mask" in geometry:
                    region = np.asarray(geometry["mask"], dtype=bool)
                    break
        if region is None:
            raise ValueError(
                f"target {target_id} (reference {record_key!r}) carries a geometry "
                "reference but no required mask; its geometry cannot be regenerated"
            )
        plan = rebuild_geometry(reference, region)
        for unit in plan.motion_units:
            if unit.variant_id != "forward":
                continue
            descriptors = unit.raw_descriptors
            internal += cost_model.time_s(
                sweep_length_px=float(descriptors.get("sweep_length_px", 0.0)),
                transfer_length_px=0.0,
                turn_count=int(descriptors.get("turn_count", 0)),
                contact_switch_count=0,
            )
            rebuilt_units += 1
    difference = float(internal - baseline["internal_execution_s"])
    tolerance = 1e-6 * max(1.0, abs(float(baseline["total_s"])))
    if abs(difference) > tolerance:
        raise ValueError(
            "the regenerated geometry's internal cost disagrees with the evaluated "
            f"decision by {difference:.6g} s (regenerated {internal:.6g} s vs "
            f"evaluated {baseline['internal_execution_s']:.6g} s); the decision was "
            "priced on geometry its record does not describe"
        )
    return {
        "regenerated": True,
        "cost_s": float(internal + baseline["transition_s"] + baseline["initial_transition_s"]),
        "reference_cost_s": float(baseline["total_s"]),
        "internal_execution_s": float(internal),
        "difference_s": difference,
        "targets": len(references),
        "units": rebuilt_units,
    }


def rebuild_geometry(reference, region_mask):
    """Rebuild one plan from its geometry record.

    The dispatch itself lives in ``cleaning.primitives.parametric
    .rebuild_from_reference``; this is only the sampler's entry point to it, so
    there is exactly one implementation of "record -> geometry".
    """

    from ...primitives.parametric import rebuild_from_reference

    return rebuild_from_reference(reference, region_mask)


class StructureCache:
    """One ``PlanStructure`` per instance: it is a pure function of the problem."""

    def __init__(self) -> None:
        self._cache: Dict[str, PlanStructure] = {}

    def get(self, instance_id: str, problem) -> PlanStructure:
        structure = self._cache.get(instance_id)
        if structure is None:
            structure = build_plan_structure(problem)
            self._cache[instance_id] = structure
        return structure

    def __len__(self) -> int:
        return len(self._cache)


def encode(
    policy: RrncoJointPolicy,
    problem,
    structure: PlanStructure,
    *,
    seed: int,
    grad: bool,
) -> EncodedInstance:
    """Encode one instance, keeping the adapter inside the graph when training."""

    return policy.prepare(problem, structure, seed=seed, grad=grad)


def sample_group(
    policy: RrncoJointPolicy,
    problem,
    structure: PlanStructure,
    encoded: EncodedInstance,
    *,
    instance_id: str,
    samples: int,
    temperature: float,
    seed: int,
    prepare_seconds: float = 0.0,
    geometry=None,
) -> RolloutGroup:
    """Draw ``samples`` legal-preserving decisions that share one encoding.

    ``geometry`` is an optional parametric bundle. When supplied, the *same*
    geometry is instantiated for every sample: a rollout samples the structural
    decision (which plan, which variant, which order), not the geometry, whose
    choice already happened when the bundle's plans were built. Sampling the
    geometry per rollout is what a future extension would do; pretending this one
    does it would make the reported log-probability a lie, because the geometry
    choice would contribute no term to it.
    """

    import time

    if samples < 2:
        raise ValueError("a standardised advantage needs at least two samples")
    started = time.perf_counter()
    generator = policy.action_generator(seed)
    drawn: List[RolloutSample] = []
    for index in range(samples):
        try:
            state, log_probability, actions, entropy = policy.rollout_with_trace(
                problem,
                structure,
                encoded,
                sample=True,
                temperature=temperature,
                generator=generator,
            )
        except NoFeasibleDecisionError as exc:
            drawn.append(
                RolloutSample(
                    index=index,
                    seed=seed,
                    actions=[],
                    log_probability=torch.zeros((), device=encoded.row.device),
                    entropy=torch.zeros((), device=encoded.row.device),
                    unit_ids=[],
                    selected_plan_ids=[],
                    cost_s=float("nan"),
                    legal=False,
                    failure_reasons=[str(exc)],
                )
            )
            continue
        if not is_complete(structure, state):
            raise NoFeasibleDecisionError(
                f"{instance_id}: sampled rollout {index} stopped before completion"
            )
        result = decision_from_state(
            problem,
            structure,
            state,
            geometry_fields=(
                geometry_fields_for(
                    problem,
                    structure,
                    geometry,
                    selected_plan_ids=[
                        structure.plan_ids[value] for value in state.chosen
                    ],
                )
                if geometry is not None
                else None
            ),
        )
        validate_decision(problem, result)
        breakdown = evaluate_decision(problem, result) if result.legal else {}
        regeneration = (
            regeneration_cost(problem, result)
            if result.legal
            else {"regenerated": False, "cost_s": float("nan")}
        )
        drawn.append(
            RolloutSample(
                index=index,
                seed=seed,
                actions=list(actions),
                log_probability=log_probability,
                entropy=entropy,
                unit_ids=list(result.execution_order),
                selected_plan_ids=list(result.selected_plan_ids),
                cost_s=float(breakdown.get("total_s", float("nan"))),
                legal=bool(result.legal),
                failure_reasons=list(result.failure_reasons),
                breakdown=dict(breakdown),
                coverage_status=dict(result.coverage_status),
                geometry_actions=list(result.action_sequence_audit),
                geometry_reference=dict(result.generated_geometry_reference),
                regenerated_cost_s=float(regeneration.get("cost_s", float("nan"))),
            )
        )
    return RolloutGroup(
        instance_id=instance_id,
        temperature=float(temperature),
        samples=drawn,
        prepare_seconds=float(prepare_seconds),
        decode_seconds=time.perf_counter() - started,
    )


def geometry_fields_for(
    problem,
    structure: PlanStructure,
    geometry,
    *,
    selected_plan_ids: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """The ``DecisionResult`` geometry block for the plans a decision selected.

    Only the selected plans appear in the record, and only their units. That is
    what makes the record a description of *this* decision: a record naming plans
    the decision did not select would let a rebuild produce geometry that was never
    priced, and the regeneration cross-check would be comparing two different
    objects while appearing to agree.
    """

    from ...primitives.parametric import geometry_fields_from_plans

    task_set = getattr(geometry, "task_set", None)
    if task_set is None:
        return {}
    plans = list(getattr(geometry, "plans", None) or ())
    available = {plan.plan_id for plan in plans}
    if selected_plan_ids is None:
        selected = [plan_id for plan_id in structure.plan_ids if plan_id in available]
    else:
        selected = [
            plan_id
            for plan_id in selected_plan_ids
            if plan_id in available
        ]
    wanted = set(selected)
    units = [
        unit.unit_id
        for plan in plans
        if plan.plan_id in wanted
        for unit in plan.motion_units
    ]
    return geometry_fields_from_plans(task_set, selected, units)


def greedy_decision(
    policy: RrncoJointPolicy,
    problem,
    structure: PlanStructure,
    *,
    seed: int = 0,
    refine_order: bool = True,
    geometry=None,
):
    """Deterministic decode for evaluation: argmax actions, then order refinement.

    Refinement is the same read-only post-pass the baseline runs, and it can only
    permute an already-fixed selection, so evaluation measures the policy's
    choice rather than a different search.
    """

    from ..route_refinement import improve_order

    encoded = policy.prepare(
        problem, structure, seed=seed, grad=False, parametric=geometry
    )
    state, log_probability, actions = policy.rollout(
        problem, structure, encoded, sample=False, temperature=1.0
    )
    if not is_complete(structure, state):
        raise NoFeasibleDecisionError("the greedy decode stopped before completion")
    refinements = 0
    if refine_order:
        state, refinements = improve_order(problem, state)
    result = decision_from_state(
        problem,
        structure,
        state,
        geometry_fields=(
            geometry_fields_for(
                problem,
                structure,
                geometry,
                selected_plan_ids=[structure.plan_ids[value] for value in state.chosen],
            )
            if geometry is not None
            else None
        ),
    )
    validate_decision(problem, result)
    if result.legal:
        result.cost_breakdown = evaluate_decision(problem, result)
    result.model_id = "rrnco/adapter-greedy/1"
    result.metadata["decode"] = {
        "kind": "greedy",
        "actions": len(actions),
        "order_refinements": refinements,
        "policy_log_probability": float(log_probability),
        "temperature": 1.0,
        "sample": False,
    }
    return result
