"""Golden-baseline geometry test for the frozen kernel.

Re-baseline history (unchanged fixtures, unchanged masks):

1. 2026-10-17, after the spiral accounting fix.
2. 2026-12-09, after the representation/decision split: the kernel produces a
   candidate *pool* plus one declared carrier instead of a cost-selected
   winner, and cross-target swept credit was removed (it is a sequencing
   decision).

What this test anchors, and what it deliberately no longer anchors
---------------------------------------------------------------

The stored fixtures were captured from the historical export structure, which
carried the whole per-instance ``action_point_*`` audit block. That structure
and its exporter no longer exist in this repository, so the fixtures' export
contract is not reproducible and this test does not claim it is. The fixtures
are kept **unmodified** as historical data, and the test anchors the part of
them that is still the same object: the **candidate geometry**.

For every one of the 12 frozen masks it asserts, against the fixture:

* the target count equals ``instance_count``;
* each target's area and bounding box equal the instance's ``area_pixels`` and
  ``bbox_from_mask_xyxy``;
* each target's candidate pool is field-for-field identical to the fixture's
  ``trajectory_candidates`` rows on every geometry field the kernel still
  produces (type, pattern, coverage pixels, footprint pixels, length, sweep and
  transfer lengths, turn and contact-switch counts, action and reposition
  counts, new-coverage pixels).

The fields the fixture has but the kernel no longer emits (``carried``, which
recorded the legacy declared carrier) are compared only for their continued
absence, so a silent reintroduction of carrier selection would fail here.

The settings echo is compared separately and with capture-time rounding, since
the fixture rounded floats to 6 decimals.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from utils.planner import candidate_pools_for_mask
from utils.settings import resolve_action_point_settings

_FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "golden_00c1387"
_MASK_ROOT = _FIXTURE_DIR / "masks"

# The exact config the fixtures were generated with. Every candidate and
# consolidation field is left at its default, matching capture time.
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

# Geometry fields the kernel still produces and the fixture still stores.
_COMPARED_FIELDS = (
    "candidate_type",
    "pattern",
    "coverage_pixels",
    "footprint_pixels",
    "length",
    "sweep_length",
    "transfer_length",
    "turn_count",
    "contact_switch_count",
    "action_count",
    "reposition_count",
    "new_coverage_pixels",
)

# Fields the fixture recorded for the legacy export layer and the kernel no
# longer produces. Their absence is asserted, not glossed over.
_LEGACY_FIELDS = ("carried",)

_CAPTURE_DECIMALS = 6


def _load_mask(mask_rel: str) -> np.ndarray:
    return np.array(Image.open(_MASK_ROOT / mask_rel)) > 0


def _picks():
    index = json.loads((_FIXTURE_DIR / "INDEX.json").read_text(encoding="utf-8"))
    return index["picks"]


@pytest.mark.parametrize("pick", _picks(), ids=lambda p: p["fixture"])
def test_golden_candidate_geometry_matches(pick):
    fixture = json.loads((_FIXTURE_DIR / pick["fixture"]).read_text(encoding="utf-8"))
    settings = resolve_action_point_settings(_SETTINGS_CONFIG)
    mask = _load_mask(pick["mask_rel"])
    routes = candidate_pools_for_mask(mask, settings)

    assert int(mask.sum()) == int(fixture["mask_sum"])
    assert len(routes) == int(fixture["instance_count"])
    assert len(routes) == len(fixture["instances"])

    for route, instance in zip(routes, fixture["instances"]):
        target_mask = np.asarray(route["route_mask"], dtype=bool)
        assert int(target_mask.sum()) == int(instance["area_pixels"])
        assert [int(value) for value in route["bbox_xyxy"]] == [
            int(value) for value in instance["bbox_from_mask_xyxy"]
        ]
        produced = route["trajectory_candidates"]
        expected = instance["trajectory_candidates"]
        assert len(produced) == len(expected), (
            f"instance {instance['instance_id']}: {len(produced)} candidates produced, "
            f"{len(expected)} recorded"
        )
        for produced_row, expected_row in zip(produced, expected):
            for field in _COMPARED_FIELDS:
                got, want = produced_row[field], expected_row[field]
                if isinstance(want, float):
                    assert float(got) == pytest.approx(float(want), abs=10 ** (-_CAPTURE_DECIMALS)), (
                        f"instance {instance['instance_id']} field {field}: {got!r} vs {want!r}"
                    )
                else:
                    assert got == want, (
                        f"instance {instance['instance_id']} field {field}: {got!r} vs {want!r}"
                    )
            for field in _LEGACY_FIELDS:
                assert field not in produced_row, (
                    f"instance {instance['instance_id']}: legacy export field {field!r} "
                    "came back"
                )


def test_capture_settings_are_reproduced():
    """The fixture's settings echo must match the live settings exactly."""

    fixture = json.loads(
        (_FIXTURE_DIR / "test__204-20260829.json").read_text(encoding="utf-8")
    )
    expected = fixture["action_point_config"]
    settings = resolve_action_point_settings(_SETTINGS_CONFIG)
    live = settings.as_dict()
    assert set(expected) <= set(live), (
        f"capture-time settings keys missing: {sorted(set(expected) - set(live))}"
    )
    for key, want in expected.items():
        got = live[key]
        if isinstance(want, float):
            assert float(got) == pytest.approx(float(want), abs=10 ** (-_CAPTURE_DECIMALS)), key
        else:
            assert got == want, key


def test_fixtures_are_not_regenerated():
    """The 12 fixtures and their masks are read-only historical data."""

    index = json.loads((_FIXTURE_DIR / "INDEX.json").read_text(encoding="utf-8"))
    assert len(index["picks"]) == 12
    for pick in index["picks"]:
        assert (_FIXTURE_DIR / pick["fixture"]).is_file()
        assert (_MASK_ROOT / pick["mask_rel"]).is_file()
