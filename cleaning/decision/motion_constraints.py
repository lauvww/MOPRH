"""Discrete structural constraints: plans, mandatory units, direction variants.

This module is the stable import path for the five checks. Their single
implementation lives in :mod:`cleaning.decision.constraint_manager`, which the
validator, the action mask and the bounded search all read, so a decision can
never satisfy one and fail another for the same rule.
"""

from __future__ import annotations

from .constraint_manager import (
    check_direction_variants,
    check_execution_order,
    check_geometry_validity,
    check_mandatory_units,
    check_plan_groups,
    constraint_failures,
)

__all__ = [
    "check_direction_variants",
    "check_execution_order",
    "check_geometry_validity",
    "check_mandatory_units",
    "check_plan_groups",
    "constraint_failures",
]
