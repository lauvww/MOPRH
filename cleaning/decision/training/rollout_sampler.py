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
from typing import Dict, List, Sequence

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


def decision_from_state(problem, structure: PlanStructure, state) -> DecisionResult:
    """The exact ``DecisionResult`` a decoded state represents."""

    order = [problem.nodes[index].unit_id for index in state.order]
    return DecisionResult(
        task_id=problem.task_id,
        selected_plan_ids=[structure.plan_ids[index] for index in state.chosen],
        selected_unit_ids=list(order),
        selected_variant_ids={
            problem.nodes[index].unit_id: problem.nodes[index].variant_id
            for index in state.order
        },
        execution_order=list(order),
    )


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
) -> RolloutGroup:
    """Draw ``samples`` legal-preserving decisions that share one encoding."""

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
        result = decision_from_state(problem, structure, state)
        validate_decision(problem, result)
        breakdown = evaluate_decision(problem, result) if result.legal else {}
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
            )
        )
    return RolloutGroup(
        instance_id=instance_id,
        temperature=float(temperature),
        samples=drawn,
        prepare_seconds=float(prepare_seconds),
        decode_seconds=time.perf_counter() - started,
    )


def greedy_decision(
    policy: RrncoJointPolicy,
    problem,
    structure: PlanStructure,
    *,
    seed: int = 0,
    refine_order: bool = True,
):
    """Deterministic decode for evaluation: argmax actions, then order refinement.

    Refinement is the same read-only post-pass the baseline runs, and it can only
    permute an already-fixed selection, so evaluation measures the policy's
    choice rather than a different search.
    """

    from ..route_refinement import improve_order

    encoded = policy.prepare(problem, structure, seed=seed, grad=False)
    state, log_probability, actions = policy.rollout(
        problem, structure, encoded, sample=False, temperature=1.0
    )
    if not is_complete(structure, state):
        raise NoFeasibleDecisionError("the greedy decode stopped before completion")
    refinements = 0
    if refine_order:
        state, refinements = improve_order(problem, state)
    result = decision_from_state(problem, structure, state)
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
