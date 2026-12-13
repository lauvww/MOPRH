"""Contract validation: structural constraints + coverage, nothing else.

The validator is a pure judge. It writes its verdict into the result
(``legal``, ``failure_reasons``, ``coverage_status``) and never repairs,
reorders or re-selects anything. Every failure names the rule and the items
involved, so a caller never has to guess why a plan was rejected.

The five discrete checks come from :mod:`cleaning.decision.constraint_manager`,
the same implementation the action mask and the joint search use. The coverage
verdict additionally records ``coverage_shortfall_px``: the number of required
pixels the selected union leaves untouched. It is a geometric fact, not a
verdict -- a non-zero value is normal, because satisfaction is judged against
the constraint's declared ``minimum_fraction``, never against 100%.
"""

from __future__ import annotations

from .constraint_manager import constraint_failures, coverage_failures


def validate_decision(problem, result):
    """Set ``legal``/``failure_reasons``/``coverage_status`` from explicit rules."""

    errors = list(constraint_failures(problem, result))
    by_id = {node.unit_id: node for node in problem.nodes}
    selected_nodes = [by_id[unit_id] for unit_id in result.selected_unit_ids if unit_id in by_id]
    statuses, coverage_errors = coverage_failures(problem.coverage_constraints, selected_nodes)
    errors.extend(coverage_errors)
    for constraint_id, status in statuses.items():
        status["coverage_shortfall_px"] = int(status.get("missing_pixels") or 0)
    result.coverage_status = statuses
    result.legal = not errors
    result.failure_reasons = errors
    return result
