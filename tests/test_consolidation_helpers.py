"""Direct tests of the consolidation helpers (audit I6).

Hole filling, the tool-scale planning mask, the connection cost and the
mask-exit predicate were only covered indirectly through the frozen-mask
contract tests, so their boundaries (which hole is filled, when a merge is
refused for crossing clean area) had no guard.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from PRISM.utils.consolidation import (
    _consolidate_trajectory_segments,
    _fill_subfootprint_holes,
    _segment_exits_mask,
    _tool_footprint_safe_motion_mask,
    _tool_scale_planning_mask,
    _trajectory_connection_cost,
)

RADIUS = 75.0
MAX_HOLE_AREA = math.pi * RADIUS * RADIUS


def _band_with_hole(hole: int):
    mask = np.zeros((600, 600), dtype=bool)
    mask[100:500, 100:500] = True
    center = 300
    mask[
        center - hole : center + hole, center - hole : center + hole
    ] = False
    return mask


class TestSubFootprintHoles:
    def test_small_enclosed_hole_is_filled(self):
        mask = _band_with_hole(15)  # 900 px << one tool footprint
        filled = _fill_subfootprint_holes(mask, max_area=MAX_HOLE_AREA)
        assert filled.sum() == mask.sum() + 30 * 30
        assert filled[300, 300]

    def test_large_hole_survives(self):
        mask = _band_with_hole(200)  # 160k px > one tool footprint
        filled = _fill_subfootprint_holes(mask, max_area=MAX_HOLE_AREA)
        assert filled.sum() == mask.sum()

    def test_border_pocket_is_not_filled(self):
        # A pocket that opens to the image border is outside the world, not
        # an enclosed hole: it stays open even when it is small.
        mask = np.zeros((600, 600), dtype=bool)
        mask[0:400, 100:500] = True
        mask[0:400, 200:220] = False  # 8000 px, but open at the top edge
        filled = _fill_subfootprint_holes(mask, max_area=MAX_HOLE_AREA)
        assert filled.sum() == mask.sum()
        assert not filled[5, 210]


class TestToolScalePlanningMask:
    def test_narrow_neck_closes_and_nothing_is_removed(self):
        # Two lobes joined by a neck thinner than the tool diameter: at the
        # tool scale that neck is not route topology, so the planning mask
        # closes it. Closing never removes foreground.
        # The neck is wider than one tool footprint, so only the tool-scale
        # closing (not the hole filler) can close it.
        mask = np.zeros((600, 600), dtype=bool)
        mask[100:300, 100:500] = True
        mask[300:500, 100:500] = True
        mask[280:340, 100:500] = False  # 60 px neck across the whole band
        planning = _tool_scale_planning_mask(mask, radius_px=RADIUS)
        assert planning.sum() >= mask.sum()
        assert planning[310, 300]  # the neck is closed
        assert np.logical_and(mask, np.logical_not(planning)).sum() == 0


class TestSegmentExitsMask:
    def test_edge_leaving_the_mask_is_reported(self):
        mask = np.zeros((200, 200), dtype=bool)
        mask[50:150, 50:150] = True
        assert _segment_exits_mask([[60, 60], [140, 140]], mask) is False
        assert _segment_exits_mask([[60, 60], [180, 60]], mask) is True
        assert _segment_exits_mask([[60, 60]], mask) is False


class TestConnectionCost:
    def test_zero_distance_costs_nothing(self):
        safe = np.ones((100, 100), dtype=bool)
        assert (
            _trajectory_connection_cost(
                [10, 10], [10, 10], safe, merge_distance_px=150.0, violation_weight=8.0
            )
            == 0.0
        )

    def test_distance_penalty_and_violation_are_additive(self):
        safe = np.ones((200, 200), dtype=bool)  # both endpoints in bounds
        cost = _trajectory_connection_cost(
            [10, 10], [110, 10], safe, merge_distance_px=200.0, violation_weight=8.0
        )
        assert cost == pytest.approx(100.0 / 200.0)
        # The same connection across a mask that is clean everywhere pays
        # the full violation weight on top of the distance penalty.
        unsafe = np.zeros((200, 200), dtype=bool)
        cost = _trajectory_connection_cost(
            [10, 10], [110, 10], unsafe, merge_distance_px=200.0, violation_weight=8.0
        )
        assert cost == pytest.approx(0.5 + 8.0)

    def test_out_of_bounds_samples_count_as_violations(self):
        safe = np.ones((50, 50), dtype=bool)
        cost = _trajectory_connection_cost(
            [10, 10], [200, 10], safe, merge_distance_px=1000.0, violation_weight=8.0
        )
        assert cost > 8.0 * 0.5  # half the samples fall outside the mask


class TestConsolidationMerge:
    def _mask(self):
        mask = np.zeros((400, 400), dtype=bool)
        mask[90:110, 90:320] = True  # one horizontal dirt band
        return mask

    def test_short_aligned_connection_merges_without_moving_points(self):
        mask = self._mask()
        safe = _tool_footprint_safe_motion_mask(mask, RADIUS)
        segments = [
            {"action_points_xy": [[100, 100], [200, 100]]},
            {"action_points_xy": [[210, 100], [300, 100]]},
        ]
        merged = _consolidate_trajectory_segments(
            segments,
            safe_mask=safe,
            stain_mask=mask,
            merge_distance_px=150.0,
            max_angle_rad=math.radians(30.0),
            connection_cost_threshold=0.75,
            violation_weight=8.0,
        )
        assert len(merged) == 1
        # Consolidation only regroups: the point set is exactly the input's.
        assert merged[0]["action_points_xy"] == [
            [100, 100],
            [200, 100],
            [210, 100],
            [300, 100],
        ]
        assert merged[0]["continuous_motion"] is True

    def test_connection_crossing_clean_area_is_refused(self):
        # Two bands 250 px apart: the straight connection between them
        # crosses clean space, so the merge is refused under the frozen
        # parameters (the distance term already exceeds the threshold, and
        # the violation term adds to it).
        mask = np.zeros((700, 400), dtype=bool)
        mask[90:110, 90:320] = True
        mask[340:360, 90:320] = True
        safe = _tool_footprint_safe_motion_mask(mask, RADIUS)
        segments = [
            {"action_points_xy": [[100, 100], [200, 100]]},
            {"action_points_xy": [[100, 350], [200, 350]]},
        ]
        merged = _consolidate_trajectory_segments(
            segments,
            safe_mask=safe,
            stain_mask=mask,
            merge_distance_px=150.0,
            max_angle_rad=math.radians(30.0),
            connection_cost_threshold=0.75,
            violation_weight=8.0,
        )
        assert len(merged) == 2  # 60 px gap still exceeds the merge budget

    def test_violation_term_alone_can_refuse_a_merge(self):
        # With a generous merge distance the distance penalty alone would
        # admit the connection; it is the tool-footprint violation term
        # that refuses it. Same geometry with the weight at zero merges,
        # which isolates the term the audit found untested.
        mask = np.zeros((700, 400), dtype=bool)
        mask[90:110, 90:320] = True
        mask[340:360, 90:320] = True
        safe = _tool_footprint_safe_motion_mask(mask, RADIUS)
        segments = [
            {"action_points_xy": [[100, 100], [200, 100]]},
            {"action_points_xy": [[200, 350], [300, 350]]},
        ]
        refused = _consolidate_trajectory_segments(
            segments,
            safe_mask=safe,
            stain_mask=mask,
            merge_distance_px=1000.0,
            max_angle_rad=math.radians(30.0),
            connection_cost_threshold=0.75,
            violation_weight=8.0,
        )
        assert len(refused) == 2
        admitted = _consolidate_trajectory_segments(
            segments,
            safe_mask=safe,
            stain_mask=mask,
            merge_distance_px=1000.0,
            max_angle_rad=math.radians(30.0),
            connection_cost_threshold=0.75,
            violation_weight=0.0,
        )
        assert len(admitted) == 1

    def test_heading_change_above_the_angle_budget_is_refused(self):
        mask = self._mask()
        safe = _tool_footprint_safe_motion_mask(mask, RADIUS)
        segments = [
            {"action_points_xy": [[100, 100], [200, 100]]},
            {"action_points_xy": [[200, 105], [200, 200]]},
        ]
        merged = _consolidate_trajectory_segments(
            segments,
            safe_mask=safe,
            stain_mask=mask,
            merge_distance_px=150.0,
            max_angle_rad=math.radians(30.0),
            connection_cost_threshold=0.75,
            violation_weight=8.0,
        )
        assert len(merged) == 2  # a ~90 degree turn is not a merge
