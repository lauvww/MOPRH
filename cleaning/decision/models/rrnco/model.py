"""The single RRNCO decision model: load, decode one joint decision, audit it.

``solve`` is a pure function of the ``DecisionProblem``:

1. gate plans and index the structure with :mod:`constraint_manager`;
2. encode once with the frozen network plus the trained adapter;
3. autoregressively decode plans, direction variants and order together;
4. optionally refine only the *order* of the decoded selection
   (``refine_order``, default on, the same post-pass the cost baseline uses);
5. build a ``DecisionResult``, then let ``validate_decision`` judge it and
   ``evaluate_decision`` recompute its cost independently.

No fallback exists. A missing or mismatched checkpoint, a missing feature scale
or an exhausted mask raises, because a decision attributed to this model must be
its own.
"""

from __future__ import annotations

import time
from typing import Dict, Optional

from ...constraint_manager import (
    NoFeasibleDecisionError,
    build_plan_structure,
    coverage_shortfall,
)
from ...contracts.decision_result import DecisionResult
from ...evaluator import evaluate_decision
from ...route_refinement import improve_order
from ...model_interface import DecisionModel
from ...validator import validate_decision
from .loader import LoadReport, load_policy


class RrncoDecisionModel(DecisionModel):
    """Joint plan/variant/order decision by one autoregressive neural policy."""

    model_id = "rrnco/joint-decoder/1"

    def __init__(
        self,
        *,
        checkpoint_root=None,
        seed: int = 0,
        temperature: float = 1.0,
        sample: bool = False,
        freeze_pretrained: bool = True,
        refine_order: bool = True,
        policy=None,
        report: Optional[LoadReport] = None,
        adapter_metadata=None,
        geometry=None,
        instantiated_plans=None,
    ) -> None:
        if policy is None:
            policy, report = load_policy(
                root=checkpoint_root, freeze_pretrained=freeze_pretrained
            )
        elif report is None:
            raise ValueError("an injected policy must come with its LoadReport")
        self.policy = policy
        self.report = report
        self.adapter_metadata = adapter_metadata
        self.seed = int(seed)
        self.temperature = float(temperature)
        self.sample = bool(sample)
        self.refine_order = bool(refine_order)
        #: Optional parametric geometry bundle. ``None`` reproduces the
        #: pre-extension decoder exactly.
        self.geometry = geometry
        #: Plans instantiated from the parametric records, keyed by plan id.
        self.instantiated_plans: Dict[str, Any] = dict(instantiated_plans or {})

    def with_geometry(self, bundle, *, instantiated_plans=None) -> "RrncoDecisionModel":
        """A copy of this model that also decides parametric geometry.

        A *copy* rather than a mutation: a model instance's behaviour is part of
        its identity, and a solver that silently grew a second mode depending on
        when its attribute was set would be unauditable.
        """

        return RrncoDecisionModel(
            policy=self.policy,
            report=self.report,
            adapter_metadata=self.adapter_metadata,
            seed=self.seed,
            temperature=self.temperature,
            sample=self.sample,
            freeze_pretrained=False,
            refine_order=self.refine_order,
            geometry=bundle,
            instantiated_plans=(
                dict(self.instantiated_plans)
                if instantiated_plans is None
                else dict(instantiated_plans)
            ),
        )
    # -- inference ------------------------------------------------------------

    def solve(self, problem) -> DecisionResult:
        started = time.perf_counter()
        structure = build_plan_structure(problem)
        encoded = self.policy.prepare(problem, structure, seed=self.seed, grad=False)
        try:
            state, log_probability, actions = self.policy.rollout(
                problem,
                structure,
                encoded,
                sample=self.sample,
                temperature=self.temperature,
            )
        except ValueError as exc:
            raise NoFeasibleDecisionError(
                "the joint decoder reached a dead end under the declared masks: "
                f"{exc}"
            ) from exc

        refinements = 0
        if self.refine_order:
            state, refinements = improve_order(problem, state)

        order = [problem.nodes[index].unit_id for index in state.order]
        result = DecisionResult(
            task_id=problem.task_id,
            selected_plan_ids=[structure.plan_ids[index] for index in state.chosen],
            selected_unit_ids=list(order),
            selected_variant_ids={
                problem.nodes[index].unit_id: problem.nodes[index].variant_id
                for index in state.order
            },
            execution_order=list(order),
            model_id=self.model_id,
        )
        validate_decision(problem, result)
        if not result.legal:
            raise NoFeasibleDecisionError(
                "the decoder produced a decision the contract rejects: "
                + "; ".join(result.failure_reasons)
            )
        result.cost_breakdown = evaluate_decision(problem, result)
        if abs(result.cost_breakdown["total_s"] - state.cost) > 1e-6:
            raise ValueError(
                "decoder's accumulated cost disagrees with independent evaluation: "
                f"{state.cost} vs {result.cost_breakdown['total_s']}"
            )

        result.metadata["decision_audit"] = self._audit(
            problem, structure, state, actions, log_probability, result
        )
        result.metadata["decision_audit"]["search"]["order_refinements"] = refinements
        result.metadata["solve_time_s"] = time.perf_counter() - started
        return result
    def _audit(self, problem, structure, state, actions, log_probability, result) -> Dict[str, object]:
        groups = {}
        for index, plan_index in enumerate(state.chosen):
            group = structure.catalog.groups[index]
            groups[group.group_id] = {
                "target_id": group.target_id,
                "selected_plan_id": structure.plan_ids[plan_index],
                "offered_plan_ids": [option.plan_id for option in group.options],
            }
        return {
            "model_id": self.model_id,
            "selected_plans": groups,
            "selected_variants": dict(result.selected_variant_ids),
            "execution_order": list(result.execution_order),
            "search": {
                "kind": "autoregressive_joint_rollout",
                "actions": len(actions),
                "temperature": self.temperature,
                "sample": self.sample,
                "seed": self.seed,
                "policy_log_probability": float(log_probability),
            },
            "checkpoint": {
                "sha256": self.report.checkpoint_sha256,
                "tensors": self.report.checkpoint_tensors,
                "missing_keys": self.report.missing_keys,
                "unexpected_keys": self.report.unexpected_keys,
            },
            "parameters": {
                "pretrained": self.report.pretrained_parameters,
                "adapter": self.report.adapter_parameters,
            },
            "adapter": (
                None
                if self.adapter_metadata is None
                else {
                    "format": "prism/rrnco-adapter/1",
                    "epoch": int(self.adapter_metadata.epoch),
                    "base_checkpoint_sha256": self.adapter_metadata.base_checkpoint_sha256,
                    "dataset_manifest_hash": self.adapter_metadata.dataset_manifest_hash,
                    "code_version": self.adapter_metadata.code_version,
                    "random_seed": int(self.adapter_metadata.random_seed),
                }
            ),
            "rejected_plans": dict(structure.catalog.rejected),
            "coverage_shortfall_px": coverage_shortfall(problem, result),
            "optimality_proven": False,
        }
