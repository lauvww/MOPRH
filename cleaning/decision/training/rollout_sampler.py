"""Sample K independent complete joint rollouts from one encoded static context.

The static global context is encoded once and shared *within the same optimizer
update graph* (gradients flow from adapter outputs through the frozen encoder;
nothing is detached, and no parameter embeddings are cached across steps).
Every sample then runs its own independent ``PlanningContext`` through the same
``policy.rollout`` used by inference, sampling organisation, primitives,
geometry parameters, unit direction and execution order -- each contributing to
the sample's total log-probability.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from ..constraint_manager import NoFeasibleDecisionError
from ..coverage_constraints import node_covers_target
from ...contracts.geometry import coverage_mask, coverage_origin
from ..evaluator import evaluate_decision
from ..models.rrnco.model import build_decision_result
from ..models.rrnco.network import EncodedInstance, RrncoJointPolicy
from ..problem_builder import materialize_decision_problem
from ..validator import validate_decision


@dataclass(frozen=True)
class RolloutSample:
    index: int
    seed: int
    actions: List[Dict[str, Any]]
    log_probability: torch.Tensor
    entropy: torch.Tensor
    mean_entropy: torch.Tensor
    unit_ids: List[str]
    selected_plan_ids: List[str]
    cost_s: float
    legal: bool
    failure_reasons: List[str] = field(default_factory=list)
    breakdown: Dict[str, float] = field(default_factory=dict)
    coverage_status: Dict[str, dict] = field(default_factory=dict)
    action_counts: Dict[str, int] = field(default_factory=dict)
    logp_by_kind: Dict[str, float] = field(default_factory=dict)
    programs: List[str] = field(default_factory=list)
    organization_signature: str = ""
    geometry_signature: str = ""
    action_count: int = 0
    decision_steps: int = 0
    overlap_metrics: Dict[str, float] = field(default_factory=dict)
    result: Any = None
    final_problem: Any = None


@dataclass(frozen=True)
class RolloutGroup:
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

    def legal_samples(self) -> List[RolloutSample]:
        return [sample for sample in self.samples if sample.legal]


def _organization_signature(result) -> str:
    return "|".join(
        sorted(f"{program.program_id}:{program.organization}" for program in result.motion_programs)
    )


def _geometry_signature(result) -> str:
    import json

    payload = []
    for program in sorted(result.motion_programs, key=lambda item: item.program_id):
        payload.append(
            [
                program.program_id,
                [
                    [
                        component.component_id,
                        component.primitive,
                        component.parameters,
                    ]
                    for component in program.components
                ],
            ]
        )
    return json.dumps(payload, sort_keys=True, default=str)


def overlap_metrics(final_problem, result) -> Dict[str, float]:
    """Duplicate-sweep pixel statistics: physical overlap of executed footprints.

    Normal overlapping coverage is allowed; it is reported, never penalised.
    """

    by_id = {node.unit_id: node for node in final_problem.nodes}
    total_footprint = 0
    total_duplicate = 0
    demand_total = 0
    demand_duplicate = 0
    for constraint in final_problem.coverage_constraints:
        geometry = constraint.get("required_geometry")
        if not isinstance(geometry, dict) or "mask" not in geometry:
            continue
        reference = coverage_mask(geometry)
        ref_origin = coverage_origin(geometry)
        count = np.zeros(reference.shape, dtype=np.int16)
        for unit_id in result.execution_order:
            node = by_id.get(unit_id)
            if node is None or not node_covers_target(node, str(constraint.get("target_id"))):
                continue
            coverage = node.coverage_geometry
            if not isinstance(coverage, dict) or "mask" not in coverage:
                continue
            mask = coverage_mask(coverage)
            origin = coverage_origin(coverage)
            dx, dy = origin[0] - ref_origin[0], origin[1] - ref_origin[1]
            y1, y2 = max(0, dy), min(reference.shape[0], dy + mask.shape[0])
            x1, x2 = max(0, dx), min(reference.shape[1], dx + mask.shape[1])
            if y2 > y1 and x2 > x1:
                count[y1:y2, x1:x2] += mask[
                    y1 - dy : y1 - dy + (y2 - y1), x1 - dx : x1 - dx + (x2 - x1)
                ].astype(np.int16)
        demand_region = reference
        total_footprint += int(count[demand_region].sum())
        total_duplicate += int(np.maximum(count - 1, 0)[demand_region].sum())
        demand_total += int(demand_region.sum())
        demand_duplicate += int(((count > 1) & demand_region).sum())
    return {
        "footprint_pixels_on_demand": int(total_footprint),
        "duplicate_footprint_pixels": int(total_duplicate),
        "duplicate_fraction": (
            float(total_duplicate) / float(max(1, total_footprint))
            if total_footprint
            else 0.0
        ),
        "demand_pixels": int(demand_total),
        "demand_multi_covered_pixels": int(demand_duplicate),
    }


def sample_group(
    policy: RrncoJointPolicy,
    problem,
    encoded: Optional[EncodedInstance],
    *,
    instance_id: str,
    samples: int,
    temperature: float,
    seed: int,
    grad: bool = True,
    prepare_seconds: float = 0.0,
    return_grad: bool = True,
) -> RolloutGroup:
    """Draw ``samples`` independent complete joint rollouts for one problem."""

    if samples < 2 and return_grad:
        raise ValueError("a standardised advantage needs at least two samples")
    started = time.perf_counter()
    if encoded is None:
        encoded = policy.encode_static(problem, seed=seed, grad=grad)
    generator = policy.action_generator(seed)
    from ...primitives.parametric.program import shared_probe_cache

    default_context = policy.new_context(problem)
    shared_probe = shared_probe_cache(problem.planning_domain, default_context.tool_profile)
    drawn: List[RolloutSample] = []
    for index in range(samples):
        sample_grad = bool(grad and return_grad)
        if sample_grad:
            bundle = _rollout_with_grad(
                policy, problem, encoded, generator=generator, temperature=temperature, seed=seed + index, probe=shared_probe
            )
        else:
            with torch.no_grad():
                bundle = policy.rollout(
                    problem,
                    encoded,
                    sample=True,
                    temperature=temperature,
                    generator=generator,
                    seed=seed + index,
                    probe=shared_probe,
                    collect_stats=True,
                )
        try:
            context = bundle["context"]
            result = build_decision_result(problem, context, model_id="rrnco/joint-motion-policy/1")
            final_problem = materialize_decision_problem(problem, result)
            validate_decision(final_problem, result)
        except Exception as exc:  # explicit legality failure record
            drawn.append(
                RolloutSample(
                    index=index,
                    seed=seed + index,
                    actions=list(bundle.get("actions", [])),
                    log_probability=bundle["log_probability"],
                    entropy=bundle["entropy"],
                    mean_entropy=bundle["mean_entropy"],
                    unit_ids=[],
                    selected_plan_ids=[],
                    cost_s=float("nan"),
                    legal=False,
                    failure_reasons=[str(exc)],
                    action_counts=dict(bundle.get("action_counts", {})),
                    logp_by_kind=dict(bundle.get("logp_by_kind", {})),
                    action_count=len(bundle.get("actions", [])),
                    decision_steps=int(bundle.get("decision_steps", 0)),
                )
            )
            continue
        breakdown = evaluate_decision(final_problem, result) if result.legal else {}
        drawn.append(
            RolloutSample(
                index=index,
                seed=seed + index,
                actions=list(bundle["actions"]),
                log_probability=bundle["log_probability"],
                entropy=bundle["entropy"],
                mean_entropy=bundle["mean_entropy"],
                unit_ids=list(result.execution_order),
                selected_plan_ids=list(result.selected_plan_ids),
                cost_s=float(breakdown.get("total_s", float("nan"))),
                legal=bool(result.legal),
                failure_reasons=list(result.failure_reasons),
                breakdown=dict(breakdown),
                coverage_status=dict(result.coverage_status or {}),
                action_counts=dict(bundle.get("action_counts", {})),
                logp_by_kind=dict(bundle.get("logp_by_kind", {})),
                programs=sorted(context.programs),
                organization_signature=_organization_signature(result),
                geometry_signature=_geometry_signature(result),
                action_count=len(bundle["actions"]),
                decision_steps=int(bundle["decision_steps"]),
                overlap_metrics=overlap_metrics(final_problem, result) if result.legal else {},
                result=result,
                final_problem=final_problem,
            )
        )
    return RolloutGroup(
        instance_id=instance_id,
        temperature=float(temperature),
        samples=drawn,
        prepare_seconds=float(prepare_seconds),
        decode_seconds=time.perf_counter() - started,
    )


def _rollout_with_grad(policy, problem, encoded, *, generator, temperature, seed, probe):
    """Rollout keeping adapter gradients through the sampled log-probs."""

    # The rollout method itself is identical; grad retention is governed by the
    # policy's own parameters (requires_grad=True for adapter) and the absence
    # of no_grad here.
    return policy.rollout(
        problem,
        encoded,
        sample=True,
        temperature=temperature,
        generator=generator,
        seed=seed,
        probe=probe,
        collect_stats=True,
    )
