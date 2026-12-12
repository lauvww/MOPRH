from __future__ import annotations

import cv2
import numpy as np


def topology_features(mask: np.ndarray) -> dict:
    """Shape-free topology of one target mask (geometry description only)."""

    binary = np.asarray(mask, dtype=bool)
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        binary.astype(np.uint8), connectivity=8
    )
    _, hierarchy = cv2.findContours(
        binary.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    holes = 0 if hierarchy is None else int(sum(1 for item in hierarchy[0] if int(item[3]) >= 0))
    ys, xs = np.nonzero(binary)
    return {
        "area_px": int(binary.sum()),
        "connected_components_8": int(count - 1),
        "component_areas_px": [int(stats[index, cv2.CC_STAT_AREA]) for index in range(1, count)],
        "hole_count_approx": int(holes),
        "bbox_xyxy_local": (
            [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
            if len(xs)
            else [0, 0, -1, -1]
        ),
    }
