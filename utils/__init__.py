"""PRISM planning utilities.

Self-contained extraction of the cleaning-trajectory candidate builder. The
public entry point is :func:`PRISM.utils.export._mask_geometry`; supporting
modules follow the single-direction dependency chain
``settings -> workspace -> skeleton -> candidates/consolidation -> planner ->
export`` with ``primitives`` shared and ``contracts`` used only by the export
layer.

Scope boundary: PRISM builds the representation -- actionable targets and,
per target, a candidate pool with one declared carrier route. It does not
score, rank or select candidates, and it does not model execution cost or
coverage acceptance. Those are the decision layer's job, in a separate
repository, reached through the exported route/candidate dicts.
"""
