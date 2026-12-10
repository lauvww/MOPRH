"""Golden-baseline contract test for the PRISM planner extraction.

Ground truth was captured on Ground_SAM commit ``00c1387`` by calling
``_mask_geometry(mask, action_point_settings=settings)`` on 12 representative
masks and storing the **full** top-level geometry — every aggregate field as
well as the per-instance records (with the ndarray route fields removed and
floats rounded to 6 places). This test reruns the migrated
``PRISM.utils.export._mask_geometry`` on the same masks with the same settings
and asserts the whole cleaned structure is field-for-field identical to the
fixtures.

Any drift here means the migration changed algorithm behaviour, so the fixtures
and the comparison are deliberately strict: no rounding slack beyond the 6-place
capture, no field is skipped — top-level aggregates (counts, bbox, route sums,
status histograms, action_point_config) included.

The 12 input masks are frozen copies of the 64B raw-draft masks as of Ground_SAM
commit ``00c1387`` (copied from ``sam3_draft_cache`` on 2026-10-08 when the
production dataset switched to the post-intersection exported masks). The
baseline pins the algorithm against its original capture inputs, so dataset
swaps cannot move it; a deliberate re-baseline requires regenerating both the
frozen masks and the geometry fixtures together and documenting the diff.

Re-baseline history:

1. 2026-10-17, after the spiral accounting fix
   (``docs/spiral_accounting_fix_20261017.md``). The frozen masks and
   INDEX.json were untouched; 5 of the 12 fixtures stayed byte-identical and 7
   changed because large compact targets were then served by one area sweep
   instead of many skeleton routes. Recoverable from git history (commit
   5194f8f).

2. 2026-12-09, after the **representation/decision split**. PRISM.utils now
   produces a candidate pool plus one *declared* carrier instead of a
   cost-selected winner, and cross-target swept credit was removed (it is a
   sequencing decision). This is an intentional behaviour change, so the
   fixtures were regenerated and the old vs new instance counts are recorded in
   ``INDEX.json`` under ``history``. The frozen input masks are untouched.

   What the difference means, concretely: instance counts rise on
   multi-fragment masks (``val/001``: 3 -> 25, ``test/041``: 3 -> 196) because
   a target is no longer absorbed by a neighbour's sweep chosen earlier in
   scan order. Coverage per target is unchanged; what changed is that the
   representation no longer pre-empts a decision it does not own.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from PRISM.utils.export import _mask_geometry
from PRISM.utils.settings import resolve_action_point_settings

_FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "golden_00c1387"
# The 12 capture-time inputs are frozen inside the fixture directory. The
# contract test deliberately does NOT read the mutable production dataset
# (data/mask_64B now holds the post-intersection exported masks): a dataset
# swap must never silently move the algorithm baseline.
_MASK_ROOT = _FIXTURE_DIR / "masks"

# The exact config the fixtures were generated with. Every candidate and
# consolidation field is left at the dataclass default, matching capture time.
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

# ndarray route fields intentionally dropped from the captured geometry.
_DROPPED_NDARRAY_KEYS = {
    "route_mask",
    "path_mask",
    "route_support_mask",
    "covered_mask",
}

# Fixture bookkeeping keys added at capture time, not part of _mask_geometry.
_FIXTURE_ONLY_KEYS = {"mask_sum", "mask_rel"}

# Fields that legitimately differ between a mask file and its capture (the
# settings echo is captured from the fixture config; compare separately).
_SETTINGS_ECHO_KEY = "action_point_config"


def _clean(value):
    """Match the fixture capture: drop ndarray route fields, round floats to 6.

    numpy scalars are converted to native Python, tuples to lists, and dict
    keys are coerced to ``str`` so the structure round-trips through JSON the
    same way the stored fixtures did.
    """

    if isinstance(value, dict):
        return {
            str(key): _clean(item)
            for key, item in value.items()
            if key not in _DROPPED_NDARRAY_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (int,)):
        return value
    if isinstance(value, (float, np.floating)):
        return round(float(value), 6)
    return value


def _load_mask(mask_rel: str) -> np.ndarray:
    return np.array(Image.open(_MASK_ROOT / mask_rel)) > 0


def _picks():
    index = json.loads((_FIXTURE_DIR / "INDEX.json").read_text(encoding="utf-8"))
    return index["picks"]


@pytest.mark.parametrize("pick", _picks(), ids=lambda p: p["fixture"])
def test_golden_full_geometry_matches(pick):
    fixture = json.loads((_FIXTURE_DIR / pick["fixture"]).read_text(encoding="utf-8"))
    settings = resolve_action_point_settings(_SETTINGS_CONFIG)
    mask = _load_mask(pick["mask_rel"])

    geometry = _mask_geometry(mask, action_point_settings=settings)

    # Sanity anchors from the INDEX before the deep comparison.
    assert int(mask.sum()) == int(fixture["mask_sum"])
    assert int(geometry["instance_count"]) == int(fixture["instance_count"])

    # Compare the FULL top-level structure, not just instances: every
    # aggregate field (counts, bbox, route sums, status histograms) must
    # survive the extraction untouched.
    produced = {
        key: value
        for key, value in _clean(geometry).items()
        if key not in _FIXTURE_ONLY_KEYS
    }
    # The fixtures are JSON, so round-trip the expected side too; this keeps
    # tuple/list and int/float representations aligned with the produced side.
    expected = {
        key: value
        for key, value in json.loads(json.dumps(fixture)).items()
        if key not in _FIXTURE_ONLY_KEYS
    }

    # The settings echo is handled separately: it is additive by design (a
    # new default-off knob extends the schema without changing behavior), so
    # the fixture anchors the capture-time keys and their values only. Drift
    # or removal of a capture-time field is still a failure; schema growth is
    # not, because behavior is anchored by the geometry comparison above and
    # by the live-settings equality below.
    echo_produced = produced.pop(_SETTINGS_ECHO_KEY)
    echo_expected = expected.pop(_SETTINGS_ECHO_KEY)

    assert set(produced) == set(expected)
    assert produced == expected
    assert set(echo_expected) <= set(echo_produced)
    assert all(echo_produced[key] == echo_expected[key] for key in echo_expected)
    # The settings echo must equal the live resolved settings exactly.
    assert echo_produced == _clean(settings.as_dict())
