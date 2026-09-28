"""PRISM planning utilities.

Self-contained extraction of the Ground_SAM cleaning-trajectory planner. The
public entry point is :func:`PRISM.utils.export._mask_geometry`; supporting
modules follow the single-direction dependency chain
``settings -> workspace -> skeleton -> candidates/consolidation -> selection ->
planner -> export`` with ``primitives`` shared and ``contracts`` used only by
the export layer.
"""
