"""Shape-rule primitive routing for the I4 baseline (plan 4.1).

I4 replaces PRISM's cost-based candidate competition with a fixed
morphology-to-primitive rule table: every residual component is bucketed
by its own geometry (fill, aspect, fragmentation) and planned with the
single candidate family the table assigns to that bucket. The table is
derived from the VALIDATION split only -- the winning family per bucket
over the E00-planned validation targets -- and frozen before any test
access, as the plan's parameter protocol requires (8.3). The rules are
deliberately simple and interpretable; their quality is what the I4 arm
measures, not something to tune on test.

Buckets are coarse on purpose: ``compact`` (solid blob), ``thin``
(slender or sparse), ``fragmented`` (many pieces in one target),
``mixed`` (everything else). The table lives in ``shape_rules.json``
next to this module; the corpus run records its sha256 in provenance.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np

RULES_PATH = Path(__file__).resolve().parent / "shape_rules.json"

BUCKETS = ("compact", "thin", "fragmented", "mixed")
FAMILIES = ("skeleton", "contour", "area")

COMPACT_FILL = 0.55
COMPACT_ASPECT = 2.5
THIN_FILL = 0.2
THIN_ASPECT = 4.0
FRAGMENTED_COMPONENTS = 4


def component_count(mask: np.ndarray) -> int:
    import cv2

    count, _ = cv2.connectedComponents(
        np.asarray(mask, dtype=bool).astype(np.uint8), connectivity=8
    )
    return int(count) - 1


def morphology_bucket(mask: np.ndarray) -> str:
    """Bucket one target's shape from its mask geometry."""

    binary = np.asarray(mask, dtype=bool)
    if not binary.any():
        return "mixed"
    ys, xs = np.nonzero(binary)
    height = int(ys.max()) - int(ys.min()) + 1
    width = int(xs.max()) - int(xs.min()) + 1
    area = float(binary.sum())
    fill = area / float(max(1, height * width))
    aspect = float(max(height, width)) / float(max(1, min(height, width)))
    pieces = component_count(binary)
    if pieces >= FRAGMENTED_COMPONENTS:
        return "fragmented"
    if aspect >= THIN_ASPECT or fill < THIN_FILL:
        return "thin"
    if fill >= COMPACT_FILL and aspect < COMPACT_ASPECT:
        return "compact"
    return "mixed"


def load_rule_table(path: Optional[Path] = None) -> Dict[str, str]:
    """The frozen bucket -> family table (validation-derived)."""

    rules_path = Path(path) if path is not None else RULES_PATH
    if not rules_path.is_file():
        raise FileNotFoundError(
            f"I4 needs the frozen shape-rule table at {rules_path}; build it "
            "from the validation split with build_rule_table() first."
        )
    table = json.loads(rules_path.read_text(encoding="utf-8"))
    families = table.get("families", table)
    if not isinstance(families, dict):
        raise ValueError(f"malformed shape-rule table: {rules_path}")
    return {str(bucket): str(family) for bucket, family in families.items()}


def family_for_bucket(bucket: str, table: Optional[Dict[str, str]] = None) -> str:
    rules = table if table is not None else load_rule_table()
    family = rules.get(bucket, rules.get("mixed", "skeleton"))
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r} in shape-rule table")
    return family


def build_rule_table(
    mask_paths,
    settings,
    split: str = "val",
) -> Dict[str, object]:
    """Derive the bucket -> family table from validation E00 planning.

    Runs the planner over the given validation masks and counts, per
    bucket, which candidate family actually won the cost competition.
    Ties break towards the skeleton family (the substrate). The returned
    mapping also carries the raw counts for provenance.
    """

    from PIL import Image

    from PRISM.utils.planner import action_routes_for_mask

    wins: Dict[str, Dict[str, int]] = {
        bucket: {family: 0 for family in FAMILIES} for bucket in BUCKETS
    }
    for mask_path in mask_paths:
        mask = np.asarray(Image.open(mask_path).convert("L")) > 0
        for route in action_routes_for_mask(mask, settings):
            route_mask = route.get("route_mask")
            if not isinstance(route_mask, np.ndarray) or not route_mask.any():
                continue
            bucket = morphology_bucket(route_mask)
            selected = str(route.get("trajectory_primitive_type", "branch_sweep"))
            if selected in ("branch_sweep",):
                family = "skeleton"
            elif selected in ("contour_follow",):
                family = "contour"
            elif selected in ("lawnmower_sweep", "spiral_sweep", "area_sweep"):
                family = "area"
            else:
                family = "skeleton"
            if family in wins.get(bucket, {}):
                wins[bucket][family] += 1

    families: Dict[str, str] = {}
    counts: Dict[str, Dict[str, int]] = {}
    for bucket in BUCKETS:
        bucket_wins = wins[bucket]
        best = max(bucket_wins.values())
        # Deterministic tie-break: skeleton first, then the table order.
        family = next(
            (f for f in FAMILIES if bucket_wins.get(f, 0) == best),
            "skeleton",
        )
        families[bucket] = family
        counts[bucket] = dict(bucket_wins)
    return {
        "split": str(split),
        "derived_from": "E00-planned validation targets (cost competition winners)",
        "families": families,
        "counts": counts,
    }


def write_rule_table(table: Dict[str, object], path: Optional[Path] = None) -> Path:
    rules_path = Path(path) if path is not None else RULES_PATH
    rules_path.write_text(
        json.dumps(table, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return rules_path
