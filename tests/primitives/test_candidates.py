"""Candidate-family regression tests.

Three invariants the candidate families must hold, each of which was broken
once and is now pinned here:

* the exported compact primitive and the accounting geometry describe the
  SAME motion. The spiral family used to filter its own nodes by eroded-
  workspace membership and then resample the survivors, which turned the
  sweep into straight chords across the gaps: on real masks only ~9% of the
  spiral nodes stayed inside the workspace, so the exported sweep covered
  about half the dirt the exported spiral would. The accounting polyline is
  now the spiral itself, bounded by the workspace's farthest pixel.
* every exported anchor lies on the exported mask (the export contract
  raises otherwise), so anchors are snapped onto the region.
* the lawnmower spacing audit records the REALIZED band width next to the
  configured one, because the tiling bands are equal divisions of the
  extent and only coincide with the configured spacing by accident.
"""

from __future__ import annotations

import math
import numpy as np
import pytest

from utils.primitives import globalize_primitive_geometry
from utils.candidates import (
    _candidate_from_path,
    center_workspace_mask,
    lawnmower_candidate,
    spiral_candidate,
)
from utils.candidates import _dominant_axes, _extent_along
from utils.settings import resolve_action_point_settings
from utils.workspace import local_tool_coverage

_SETTINGS_CONFIG = {
    "action_points": {
        "mode": "hardware_aware",
        "hardware_profile": "PROVISIONAL_SIMULATION_30MM_0P20MM_PER_PX",
        "tool_effective_coverage_diameter_mm": 30.0,
        "deployment_mm_per_px": 0.2,
        "route_overlap_ratio": 0.2,
        "min_actionable_dirt_area_mm2": 8.0,
        "route_processing_max_size": 1024,
    }
}


def _settings():
    return resolve_action_point_settings(_SETTINGS_CONFIG)


def _dumbbell_mask(size: int = 620, radius: int = 190, bar: int = 46):
    """Two lobes joined by a narrow bar: the eroded workspace splits in two
    and the centroid falls in the gap, so a spiral from the centroid leaves
    the workspace immediately -- the shape that exposed the chord bug."""

    yy, xx = np.mgrid[0:size, 0:size]
    left = ((yy - 170) ** 2 + (xx - 170) ** 2) <= radius**2
    right = ((yy - (size - 170)) ** 2 + (xx - (size - 170)) ** 2) <= radius**2
    bridge = (
        (np.abs(yy - xx) <= bar // 2)
        & (yy >= 150)
        & (yy <= size - 150)
        & (xx >= 150)
        & (xx <= size - 150)
    )
    return left | right | bridge


def _spiral_footprint_from_primitive(primitive, shape, radius_px):
    """The footprint an executor rebuilds from the exported primitive."""

    cx, cy = primitive["center"]
    start_radius = float(primitive["start_radius"])
    arm_spacing = float(primitive["arm_spacing"])
    turns = float(primitive["turns"])
    points = []
    theta = 0.0
    while theta < 2.0 * math.pi * turns:
        radius = start_radius + (arm_spacing / (2.0 * math.pi)) * theta
        x = cx + radius * math.cos(theta)
        y = cy + radius * math.sin(theta)
        theta += max(0.05, arm_spacing / max(1.0, 2.0 * radius)) * 2.0
        px, py = int(round(x)), int(round(y))
        if 0 <= px < shape[1] and 0 <= py < shape[0]:
            points.append([px, py])
    footprint = np.zeros(shape, dtype=bool)
    if points:
        (x1, x2, y1, y2), local = local_tool_coverage(shape, points, radius_px)
        footprint[y1:y2, x1:x2] = local
    return footprint


class TestSpiralAccountingMatchesPrimitive:
    def test_accounting_geometry_is_the_exported_spiral(self):
        settings = _settings()
        radius_px = float(settings.effective_coverage_diameter_px) / 2.0
        spacing_px = float(settings.route_spacing_px)
        region = _dumbbell_mask()
        workspace = center_workspace_mask(region, radius_px)
        assert workspace.any()
        candidate = spiral_candidate(region, workspace, radius_px=radius_px, spacing_px=spacing_px)
        assert candidate is not None

        accounting = np.logical_and(candidate.coverage_mask, region).sum()
        regenerated = np.logical_and(
            _spiral_footprint_from_primitive(
                dict(candidate.primitive), region.shape, radius_px
            ),
            region,
        ).sum()
        # Same motion, resampled at a different phase: the footprints agree
        # to within a few percent. The chord-polygon regression diverged by
        # more than 100% on this shape.
        assert abs(accounting - regenerated) <= 0.05 * max(1, accounting)

    def test_primitive_globalizes_with_the_audit_keys(self):
        settings = _settings()
        radius_px = float(settings.effective_coverage_diameter_px) / 2.0
        spacing_px = float(settings.route_spacing_px)
        region = _dumbbell_mask()
        workspace = center_workspace_mask(region, radius_px)
        candidate = spiral_candidate(region, workspace, radius_px=radius_px, spacing_px=spacing_px)
        assert candidate is not None
        # Every scalar key the candidates export must be recognised by the
        # globalization guard, or export raises on the unknown key.
        globalized = globalize_primitive_geometry(dict(candidate.primitive), (3, 7))
        assert globalized["frame"] == "image_pixels"
        assert globalized["origin_xy"] == [3, 7]


class TestAnchorSnapping:
    def test_anchor_outside_region_is_snapped_onto_it(self):
        settings = _settings()
        radius_px = float(settings.effective_coverage_diameter_px) / 2.0
        spacing_px = float(settings.route_spacing_px)
        region = np.zeros((60, 60), dtype=bool)
        region[10:50, 10:50] = True
        candidate = _candidate_from_path(
            region,
            candidate_type="area_sweep",
            pattern="spiral",
            anchor_points=[[-5, -5], [55, 55]],
            path_polylines=[[[20, 20], [30, 30]]],
            primitive={},
            radius_px=radius_px,
            spacing_px=spacing_px,
        )
        assert candidate is not None
        # Anchors land on region pixels, so the export contract accepts them.
        for x, y in candidate.anchor_points:
            assert region[y, x]


class TestLawnmowerSpacingAudit:
    def test_realized_band_width_is_recorded(self):
        settings = _settings()
        radius_px = float(settings.effective_coverage_diameter_px) / 2.0
        spacing_px = float(settings.route_spacing_px)
        # A square workspace whose extent is not a multiple of the spacing.
        region = np.zeros((700, 700), dtype=bool)
        region[100:604, 100:604] = True
        workspace = center_workspace_mask(region, radius_px)
        ys, xs = np.nonzero(workspace)
        _, _, short_axis = _dominant_axes(workspace)
        span_short = _extent_along(xs, ys, short_axis)[1] - _extent_along(
            xs, ys, short_axis
        )[0]
        candidate = lawnmower_candidate(region, workspace, radius_px=radius_px, spacing_px=spacing_px)
        assert candidate is not None
        primitive = candidate.primitive
        strips = len(primitive["strips"])
        assert strips > 1
        assert float(primitive["strip_spacing_px"]) == pytest.approx(spacing_px)
        realized = float(primitive["strip_spacing_actual_px"])
        assert realized == pytest.approx(span_short / strips)
        assert realized != pytest.approx(spacing_px)  # not an exact multiple
        # The exported strips must sit one realized band apart.
        ys = [strip["start"][1] for strip in primitive["strips"]]
        gaps = np.diff(np.sort(np.asarray(ys, dtype=float)))
        assert np.allclose(gaps, realized, atol=1.0)
