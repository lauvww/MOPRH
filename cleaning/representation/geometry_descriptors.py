from __future__ import annotations

from typing import Any, Dict

import numpy as np


def overlap_count(reference_mask, reference_origin, other_mask, other_origin) -> int:
    """Pixels shared by two masks that may live in different crop frames.

    Masks travel with their own ``origin_xy``; comparing raw arrays is only
    correct when the crops coincide, which is a coincidence, not a contract.
    This is the single place that answers "how many of the reference pixels
    does this footprint actually cover".
    """

    reference = np.asarray(reference_mask, dtype=bool)
    other = np.asarray(other_mask, dtype=bool)
    dx = int(other_origin[0]) - int(reference_origin[0])
    dy = int(other_origin[1]) - int(reference_origin[1])
    y1, y2 = max(0, dy), min(reference.shape[0], dy + other.shape[0])
    x1, x2 = max(0, dx), min(reference.shape[1], dx + other.shape[1])
    if y2 <= y1 or x2 <= x1:
        return 0
    shared = np.logical_and(
        reference[y1:y2, x1:x2],
        other[y1 - dy:y1 - dy + (y2 - y1), x1 - dx:x1 - dx + (x2 - x1)],
    )
    return int(shared.sum())


def candidate_descriptors(candidate) -> Dict[str, Any]:
    """Local, geometry-derived numbers a candidate declares about itself.

    These are the only numbers the decision layer may read about a unit: cost
    is computed there from these components, never stored here.
    """

    return {
        "coverage_pixels": int(np.asarray(candidate.coverage_mask, dtype=bool).sum()),
        "footprint_pixels": int(getattr(candidate, "footprint_pixels", 0)),
        "path_length_px": float(getattr(candidate, "path_length_px", 0.0)),
        "sweep_length_px": float(getattr(candidate, "sweep_length_px", 0.0)),
        "transfer_length_px": float(getattr(candidate, "transfer_length_px", 0.0)),
        "turn_count": int(getattr(candidate, "turn_count", 0)),
        "contact_switch_count": int(getattr(candidate, "contact_switch_count", 0)),
        "action_count": int(getattr(candidate, "action_count", 0)),
        "reposition_count": int(getattr(candidate, "reposition_count", 0)),
    }
