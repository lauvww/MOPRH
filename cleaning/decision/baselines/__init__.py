"""Fixed-geometry control arms, isolated from the main policy and training.

``JointCostBaseline`` is the old fixed-geometry beam search over an existing
``DecisionProblem``.  It is only run by the standalone evaluation script
``scripts/evaluate_fixed_geometry_baseline.py`` and never by ``main.py plan``,
the joint policy or the trainer.
"""

from .joint_cost import JointCostBaseline

__all__ = ["JointCostBaseline"]
