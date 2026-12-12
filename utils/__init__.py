"""Frozen geometry kernel: settings -> workspace -> skeleton -> candidates ->
consolidation -> planner.

The public entry point is :func:`utils.planner.candidate_pools_for_mask`.
Supporting modules follow the dependency chain
``settings -> workspace -> skeleton -> candidates/consolidation -> planner``
with ``primitives`` shared by the candidate families.

Scope boundary: this kernel produces candidate *geometry* -- actionable
targets and, per target, the pool of candidate trajectories with their
coverage masks and motion decompositions. It never scores, ranks, selects or
orders candidates, and it contains no execution cost model. Those belong to
``cleaning.decision``.
"""
