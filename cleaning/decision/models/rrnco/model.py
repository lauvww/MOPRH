"""The single RRNCO decision model: one joint rollout, one result.

``solve(problem)`` runs the single joint motion policy greedily:

1. encode the static declaration graph once (frozen encoder + trained adapter);
2. create one independent :class:`PlanningContext` for this solve;
3. run the *same* ``policy.rollout`` the trainer and validation use, with
   ``sample=False``;
4. build the ``DecisionResult`` from the context's committed programs and real
   executed units;
5. materialise the final evaluation problem from the result's real generated
   plans; validate and evaluate it.

No fallback, no post-hoc ``improve_order``: the rollout's own action sequence
*is* the execution order.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from ...model_interface import DecisionModel
from ...problem_builder import materialize_decision_problem
from ...evaluator import evaluate_decision
from ...validator import validate_decision
from ...constraint_manager import NoFeasibleDecisionError
from .loader import LoadReport, load_policy


class RrncoDecisionModel(DecisionModel):
    """Single joint policy deciding organisation, primitives, geometry,
    direction and execution order in one rollout."""

    model_id = "rrnco/joint-motion-policy/1"

    def __init__(
        self,
        *,
        checkpoint_root=None,
        seed: int = 0,
        temperature: float = 1.0,
        sample: bool = False,
        freeze_pretrained: bool = True,
        policy=None,
        report: Optional[LoadReport] = None,
        adapter_metadata=None,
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

    def solve(self, problem) -> Dict[str, Any] | Any:
        started = time.perf_counter()
        encoded = self.policy.encode_static(problem, seed=self.seed, grad=False)
        import torch

        with torch.no_grad():
            result_bundle = self.policy.rollout(
                problem,
                encoded,
                sample=self.sample,
                temperature=self.temperature,
                generator=self.policy.action_generator(self.seed) if self.sample else None,
                seed=self.seed,
                collect_stats=True,
            )
        context = result_bundle["context"]
        decision = build_decision_result(problem, context, model_id=self.model_id)
        final_problem = materialize_decision_problem(problem, decision)
        validate_decision(final_problem, decision)
        if not decision.legal:
            raise NoFeasibleDecisionError(
                "the joint policy produced a decision the contract rejects: "
                + "; ".join(decision.failure_reasons)
            )
        decision.cost_breakdown = evaluate_decision(final_problem, decision)
        if abs(decision.cost_breakdown["total_s"] - context.cost_s) > 1e-6:
            raise ValueError(
                "the rollout's accumulated cost disagrees with independent evaluation: "
                f"{context.cost_s} vs {decision.cost_breakdown['total_s']}"
            )
        decision.metadata["decision_audit"] = {
            "model_id": self.model_id,
            "actions": len(result_bundle["actions"]),
            "decision_steps": result_bundle["decision_steps"],
            "action_counts": dict(result_bundle.get("action_counts", {})),
            "logp_by_kind": dict(result_bundle.get("logp_by_kind", {})),
            "policy_log_probability": float(result_bundle["log_probability"]),
            "programs": sorted(context.programs),
            "slots": list(context.slot_order),
            "coverage_shortfall_px": {
                key: int(value.get("coverage_shortfall_px", 0))
                for key, value in (decision.coverage_status or {}).items()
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
                    "format": "morph/joint-motion-policy/1",
                    "epoch": int(self.adapter_metadata.epoch),
                    "base_checkpoint_sha256": self.adapter_metadata.base_checkpoint_sha256,
                    "dataset_manifest_hash": self.adapter_metadata.dataset_manifest_hash,
                    "code_version": self.adapter_metadata.code_version,
                    "random_seed": int(self.adapter_metadata.random_seed),
                }
            ),
            "optimality_proven": False,
            "solve_time_s": time.perf_counter() - started,
        }
        return decision


def build_decision_result(problem, context, *, model_id: str):
    """Turn a finished rollout context into the contract result."""

    from ...contracts.decision_result import DecisionResult
    from ...contracts.motion_program import ProgramSpec, ComponentSpec

    order: List[str] = list(context.executed_unit_ids)
    selected_plan_ids: List[str] = []
    selected_variants: Dict[str, str] = {}
    primitive_types: Dict[str, str] = {}
    directions: Dict[str, str] = {}
    geometry_parameters: Dict[str, dict] = {}
    decompositions: Dict[str, str] = {}
    merged_groups: List[List[str]] = []
    references: Dict[str, dict] = {}
    motion_programs: List[Any] = []
    generated_plans: Dict[str, Any] = {}
    executed_slots: List[str] = []
    # executed_slots follows the real execution order, not the slot creation
    # order: every select_next_unit execution record names its slot.
    for record in context.executed_actions:
        if record.get("kind") != "select_next_unit":
            continue
        slot_id = str(record.get("slot_id", ""))
        slot = context.slots.get(slot_id)
        if slot is None or slot.executed_variant is None:
            continue
        node = slot.variants[slot.executed_variant]
        executed_slots.append(slot_id)
        selected_variants[node.unit_id] = str(node.variant_id)
        primitive_types[node.unit_id] = str(node.primitive_family)
        directions[node.unit_id] = str(node.motion_direction)
        if slot.plan_id not in selected_plan_ids:
            selected_plan_ids.append(slot.plan_id)
    for program_id in sorted(context.programs):
        program = context.programs[program_id]
        generated_plans[program_id] = program
        component_specs = []
        for component in program.components:
            plan = component.plan
            component_specs.append(
                ComponentSpec(
                    component_id=component.component_id,
                    organization=str(component.parameters.get("organization", "whole")),
                    target_ids=tuple(component.target_ids),
                    primitive=component.primitive,
                    parameters=dict(component.parameters),
                    decomposition=str(component.parameters.get("decomposition", "")),
                    part_id=str(component.parameters.get("part_id", "")),
                )
            )
        motion_programs.append(
            ProgramSpec(
                program_id=program.program_id,
                organization=program.organization,
                source_target_ids=tuple(program.source_target_ids),
                decomposition=program.decomposition or None,
                components=tuple(component_specs),
            )
        )
        references[program_id] = {
            "program_id": program.program_id,
            "organization": program.organization,
            "source_target_ids": list(program.source_target_ids),
            "decomposition": program.decomposition,
            "components": [
                {
                    "component_id": component.component_id,
                    "source_target_ids": list(component.target_ids),
                    "organization": str(component.parameters.get("organization", "whole")),
                    "primitive": component.primitive,
                    "parameters": dict(component.parameters),
                    "decomposition": str(component.parameters.get("decomposition", "")),
                    "part_id": str(component.parameters.get("part_id", "")),
                }
                for component in program.components
            ],
            "tool_profile": dict(program.tool_profile),
        }
        for component in program.components:
            key = component.plan.plan_id
            geometry_parameters[key] = {
                "component_id": component.component_id,
                "primitive": component.primitive,
                "parameters": dict(component.parameters),
            }
        if program.decomposition:
            for target_id in program.source_target_ids:
                decompositions[str(target_id)] = str(program.decomposition)
        if program.organization == "merge":
            group = [str(item) for item in program.source_target_ids]
            if group not in merged_groups:
                merged_groups.append(group)
    from ...contracts.decision_result import DecisionResult

    return DecisionResult(
        task_id=problem.task_id,
        selected_plan_ids=selected_plan_ids,
        selected_unit_ids=list(order),
        selected_variant_ids=selected_variants,
        execution_order=list(order),
        model_id=model_id,
        selected_primitive_types=primitive_types,
        geometry_parameters=geometry_parameters,
        selected_decompositions=decompositions,
        merged_target_groups=merged_groups,
        motion_directions=directions,
        generated_geometry_reference=references,
        action_sequence_audit=list(context.executed_actions),
        motion_programs=motion_programs,
        generated_plans=generated_plans,
        executed_slots=executed_slots,
    )
