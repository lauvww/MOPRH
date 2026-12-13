"""Control arms: a declaration reader and a cost-only search.

Both are measured against the learned joint decoder on identical problems.
Neither is a formal decision model: ``DeclaredGeometryBaseline`` reads the
declared order, ``JointCostBaseline`` searches by cost with no neural proposal.
"""

from .declared_geometry import DeclaredGeometryBaseline
from .joint_cost import JointCostBaseline

__all__ = ["DeclaredGeometryBaseline", "JointCostBaseline"]
