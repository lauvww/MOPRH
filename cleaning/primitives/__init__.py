"""Candidate geometry -> MotionPlan / MotionUnit, plus validity checks.

No family constants live here: the real geometry comes from ``utils``, and
these modules only describe, split and group it. The layer depends on
``cleaning.contracts`` and the kernel -- never on ``representation``.
"""

from .candidate_generator import generate
from .geometry_validator import validate_plan_geometry, validate_unit_geometry
from .motion_plan_builder import build_motion_plans
from .motion_unit_builder import split_candidate_into_units
from .variant_builder import build_direction_variants, reversal_is_meaningful

__all__ = [
    "build_direction_variants",
    "build_motion_plans",
    "generate",
    "reversal_is_meaningful",
    "split_candidate_into_units",
    "validate_plan_geometry",
    "validate_unit_geometry",
]
