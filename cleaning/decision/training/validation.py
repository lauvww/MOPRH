"""Greedy evaluation with the ten per-instance metrics a report can cite.

Evaluation never samples and never tunes: the adapter is fixed, the decode is
argmax, and the only post-pass is the read-only order refinement the baseline
also runs. Cost comes from ``evaluate_decision`` (an independent recomputation),
legality from ``validate_decision``, coverage from the result's own statuses.

``joint_cost_reference`` is the same ``JointCostBaseline`` the reward used, solved
once per instance and cached, so the comparison is paired instance by instance
rather than two unrelated means.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..cost_model import ExecutionCostModel
from ..evaluator import evaluate_decision
from ..models.rrnco.network import RrncoJointPolicy
from ...trajectory.action_sequence import expand_routes
from ...trajectory.route_assembler import assemble_routes
from ..validator import validate_decision
from .rollout_sampler import StructureCache, greedy_decision


@dataclass(frozen=True)
class InstanceEvaluation:
    """One instance's evaluation row."""

    instance_id: str
    split: str
    legal: bool
    failure_reasons: List[str]
    total_s: float
    internal_execution_s: float
    transition_s: float
    initial_transition_s: float
    sweep_s: float
    turn_s: float
    contact_switch_s: float
    transfer_s: float
    unit_count: int
    joint_cost_reference_s: float
    relative_gain: float
    coverage_min_fraction: float
    coverage_shortfall_px: int
    unsatisfied_constraints: int
    selected_plan_ids: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, object]:
        return {
            "instance_id": self.instance_id,
            "split": self.split,
            "legal": self.legal,
            "failure_reasons": list(self.failure_reasons),
            "total_s": self.total_s,
            "internal_execution_s": self.internal_execution_s,
            "transition_s": self.transition_s,
            "initial_transition_s": self.initial_transition_s,
            "sweep_s": self.sweep_s,
            "turn_s": self.turn_s,
            "contact_switch_s": self.contact_switch_s,
            "transfer_s": self.transfer_s,
            "unit_count": self.unit_count,
            "joint_cost_reference_s": self.joint_cost_reference_s,
            "relative_gain": self.relative_gain,
            "coverage_min_fraction": self.coverage_min_fraction,
            "coverage_shortfall_px": self.coverage_shortfall_px,
            "unsatisfied_constraints": self.unsatisfied_constraints,
            "selected_plan_ids": list(self.selected_plan_ids),
        }


def cost_components(task_set, result, cost_model: ExecutionCostModel) -> Dict[str, float]:
    """Split the route's time into sweep/turn/contact/transfer, from the trajectory.

    The five numbers sum to ``evaluate_decision(...)["total_s"]`` by construction:
    the exporter expands the same selected route with the same cost model, and a
    mismatch is raised rather than reported.
    """

    routes = assemble_routes(task_set, result)
    sequences = expand_routes(
        routes,
        turn_run_px=float(task_set.tool_profile["effective_coverage_diameter_px"]) / 2.0,
        turn_angle_deg=float(cost_model.turn_threshold_deg),
        initial_pose=None,
    )
    sweep = transfer = turn = contact = 0.0
    for sequence in sequences:
        components = sequence.components()
        sweep += cost_model.time_s(
            sweep_length_px=components["sweep_length_px"],
            transfer_length_px=0.0,
            turn_count=0,
            contact_switch_count=0,
        )
        transfer += cost_model.time_s(
            sweep_length_px=0.0,
            transfer_length_px=components["transfer_length_px"],
            turn_count=0,
            contact_switch_count=0,
        )
        turn += cost_model.time_s(
            sweep_length_px=0.0,
            transfer_length_px=0.0,
            turn_count=int(components["turn_count"]),
            contact_switch_count=0,
        )
        contact += cost_model.time_s(
            sweep_length_px=0.0,
            transfer_length_px=0.0,
            turn_count=0,
            contact_switch_count=int(components["contact_switch_count"]),
        )
    return {
        "sweep_s": float(sweep),
        "turn_s": float(turn),
        "contact_switch_s": float(contact),
        "transfer_s": float(transfer),
    }


def evaluate_instance(
    policy: RrncoJointPolicy,
    corpus,
    instance_id: str,
    *,
    split: str,
    structures: Optional[StructureCache] = None,
    reference: Optional["ReferenceCostCache"] = None,
    seed: int = 0,
    refine_order: bool = True,
) -> InstanceEvaluation:
    """Greedy decode one instance and measure it against the cost reference."""

    from .reward import ReferenceCostCache

    structures = StructureCache() if structures is None else structures
    reference = ReferenceCostCache() if reference is None else reference
    problem = corpus.load_problem(instance_id)
    task_set = corpus.load_task_set(instance_id)
    cost_model = corpus.cost_model(instance_id)
    structure = structures.get(instance_id, problem)

    result = greedy_decision(
        policy, problem, structure, seed=seed, refine_order=refine_order
    )
    validate_decision(problem, result)
    breakdown = evaluate_decision(problem, result) if result.legal else {}
    # One reference price per problem, shared with the reward: evaluation and
    # training must compare against the same number, or the reported gain and the
    # trained objective would disagree.
    reference_cost = reference.get(instance_id, problem)

    components = (
        cost_components(task_set, result, cost_model) if result.legal else {
            "sweep_s": float("nan"),
            "turn_s": float("nan"),
            "contact_switch_s": float("nan"),
            "transfer_s": float("nan"),
        }
    )
    total = float(breakdown.get("total_s", float("nan")))
    if result.legal:
        component_sum = sum(components.values())
        if abs(component_sum - total) > 1e-6:
            raise ValueError(
                f"{instance_id}: trajectory components sum to {component_sum}, but the "
                f"independent evaluation says {total}"
            )

    statuses = result.coverage_status or {}
    fractions = [
        float(status.get("coverage_fraction", 0.0))
        for status in statuses.values()
        if status.get("coverage_fraction") is not None
    ]
    shortfall = sum(int(status.get("coverage_shortfall_px") or 0) for status in statuses.values())
    unsatisfied = sum(1 for status in statuses.values() if not status.get("satisfied", False))
    gain = (
        (reference_cost - total) / reference_cost if math.isfinite(total) and reference_cost > 0
        else float("nan")
    )
    return InstanceEvaluation(
        instance_id=instance_id,
        split=split,
        legal=bool(result.legal),
        failure_reasons=list(result.failure_reasons),
        total_s=total,
        internal_execution_s=float(breakdown.get("internal_execution_s", float("nan"))),
        transition_s=float(breakdown.get("transition_s", float("nan"))),
        initial_transition_s=float(breakdown.get("initial_transition_s", float("nan"))),
        sweep_s=float(components["sweep_s"]),
        turn_s=float(components["turn_s"]),
        contact_switch_s=float(components["contact_switch_s"]),
        transfer_s=float(components["transfer_s"]),
        unit_count=int(breakdown.get("unit_count", 0)),
        joint_cost_reference_s=float(reference_cost),
        relative_gain=float(gain),
        coverage_min_fraction=float(min(fractions)) if fractions else 0.0,
        coverage_shortfall_px=int(shortfall),
        unsatisfied_constraints=int(unsatisfied),
        selected_plan_ids=list(result.selected_plan_ids),
    )


def summarise(rows: Sequence[InstanceEvaluation]) -> Dict[str, object]:
    """Aggregate rows: means, feasibility rate, paired differences, win counts."""

    if not rows:
        return {
            "instances": 0,
            "feasibility_rate": 0.0,
            "mean_total_s": float("nan"),
            "median_total_s": float("nan"),
            "mean_joint_cost_reference_s": float("nan"),
            "mean_relative_gain": float("nan"),
            "coverage_min_fraction": 0.0,
            "coverage_shortfall_px_total": 0,
            "illegal_instances": 0,
        }

    legal = [row for row in rows if row.legal]
    totals = [row.total_s for row in legal]
    references = [row.joint_cost_reference_s for row in legal]
    differences = [row.total_s - row.joint_cost_reference_s for row in legal]
    wins = sum(1 for value in differences if value < -1e-9)
    losses = sum(1 for value in differences if value > 1e-9)
    ties = len(differences) - wins - losses
    return {
        "instances": len(rows),
        "legal_instances": len(legal),
        "illegal_instances": len(rows) - len(legal),
        "feasibility_rate": len(legal) / len(rows),
        "mean_total_s": float(np.mean(totals)) if totals else float("nan"),
        "median_total_s": float(np.median(totals)) if totals else float("nan"),
        "mean_internal_execution_s": float(np.mean([row.internal_execution_s for row in legal]))
        if legal else float("nan"),
        "mean_transition_s": float(np.mean([row.transition_s for row in legal]))
        if legal else float("nan"),
        "mean_initial_transition_s": float(np.mean([row.initial_transition_s for row in legal]))
        if legal else float("nan"),
        "mean_sweep_s": float(np.mean([row.sweep_s for row in legal])) if legal else float("nan"),
        "mean_turn_s": float(np.mean([row.turn_s for row in legal])) if legal else float("nan"),
        "mean_contact_switch_s": float(np.mean([row.contact_switch_s for row in legal]))
        if legal else float("nan"),
        "mean_transfer_s": float(np.mean([row.transfer_s for row in legal]))
        if legal else float("nan"),
        "mean_joint_cost_reference_s": float(np.mean(references)) if references else float("nan"),
        "mean_relative_gain": float(np.mean([row.relative_gain for row in legal]))
        if legal else float("nan"),
        "paired_difference_mean_s": float(np.mean(differences)) if differences else float("nan"),
        "paired_difference_median_s": float(np.median(differences)) if differences else float("nan"),
        "paired_difference_min_s": float(np.min(differences)) if differences else float("nan"),
        "paired_difference_max_s": float(np.max(differences)) if differences else float("nan"),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "coverage_min_fraction": float(min(row.coverage_min_fraction for row in legal))
        if legal else 0.0,
        "coverage_shortfall_px_total": int(sum(row.coverage_shortfall_px for row in legal)),
        "unsatisfied_constraints_total": int(sum(row.unsatisfied_constraints for row in legal)),
        "mean_unit_count": float(np.mean([row.unit_count for row in legal])) if legal else 0.0,
        "failure_reasons": sorted(
            {reason for row in rows for reason in row.failure_reasons}
        ),
    }
