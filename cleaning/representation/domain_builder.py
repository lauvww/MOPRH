"""Build the pure-data ``PlanningDomain`` from representation geometry.

This module belongs to paper one: it enumerates what discrete geometries the
deterministic generators accept for each target and records real refusals with
reasons.  It never costs, ranks, selects or orders anything.  Masks are kept as
the representation already produced them; the serializer stores them in NPZ.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..contracts.planning_domain import MergeOption, PlanningDomain, TargetDomain
from ..primitives.parametric import ToolProfile
from ..primitives.parametric.area import area_parameter_records
from ..primitives.parametric.branch import branch_parameter_records
from ..primitives.parametric.contour import contour_parameter_records
from ..primitives.parametric.decomposition import decomposition_records
from ..primitives.parametric.merge import cross_target_adjacency


def build_planning_domain(
    *,
    task_id: str,
    targets: Sequence[Dict[str, Any]],
    tool_profile: Dict[str, Any],
    allowed_region: Optional[np.ndarray] = None,
) -> PlanningDomain:
    """Enumerate each target's primitives/parameters and the merge options.

    ``targets`` entries carry at least ``target_id``, ``mask``, ``origin_xy``
    and optionally ``branch_paths``.  Refusals keep the generator's own reason.
    """

    profile = ToolProfile.from_dict(
        {
            "radius_px": float(tool_profile.get("effective_coverage_diameter_px", 0.0)) / 2.0,
            "spacing_px": float(tool_profile.get("route_spacing_px", 0.0)),
            "turn_threshold_deg": float(tool_profile.get("turn_threshold_deg", 30.0)),
        }
    )
    domain_targets: Dict[str, TargetDomain] = {}
    masks: Dict[str, np.ndarray] = {}
    region_masks: Dict[str, np.ndarray] = {}
    origins: Dict[str, Tuple[int, int]] = {}
    for item in targets:
        target_id = str(item["target_id"])
        mask = np.asarray(item["mask"], dtype=bool)
        origin = tuple(int(v) for v in item.get("origin_xy", (0, 0)))
        origin = (origin[0], origin[1])
        masks[target_id] = mask
        origins[target_id] = origin
        branch_paths = tuple(
            tuple(tuple(int(v) for v in point) for point in path)
            for path in (item.get("branch_paths") or ())
        )
        primitives: Dict[str, List[Dict[str, Any]]] = {}
        refusals: Dict[str, List[Dict[str, Any]]] = {}
        area_records, area_refused = area_parameter_records(mask, profile)
        primitives["area"] = area_records
        if area_refused:
            refusals["area"] = area_refused
        contour_records, contour_refused = contour_parameter_records(mask)
        if contour_records:
            primitives["contour"] = contour_records
        if contour_refused:
            refusals["contour"] = contour_refused
        branch_records, branch_refused = branch_parameter_records(branch_paths)
        if branch_records:
            primitives["branch"] = branch_records
        if branch_refused:
            refusals["branch"] = branch_refused
        decompositions: List[Dict[str, Any]] = []
        regions: Dict[str, Dict[str, Any]] = {}
        for entry in decomposition_records(mask, profile):
            parts_json = []
            for part in entry["parts"]:
                local_offset = part["local_offset_xy"]
                part_origin = (
                    origin[0] + int(local_offset[0]),
                    origin[1] + int(local_offset[1]),
                )
                part_scope = f"{target_id}:decomp:{entry['decomposition_id']}:{part['part_id']}"
                regions[part_scope] = {
                    "origin_xy": part_origin,
                    "area_px": int(part["area_px"]),
                    "target_id": target_id,
                    "decomposition_id": str(entry["decomposition_id"]),
                    "part_id": str(part["part_id"]),
                }
                region_masks[part_scope] = np.asarray(part["mask"], dtype=bool)
                parts_json.append(
                    {
                        "part_id": str(part["part_id"]),
                        "origin_xy": [int(part_origin[0]), int(part_origin[1])],
                        "area_px": int(part["area_px"]),
                        "scope_id": part_scope,
                    }
                )
            # Parts are also addressable as the whole decomposition scope (a
            # list entry), so the decision layer can enumerate per-part options.
            decompositions.append(
                {
                    "decomposition_id": str(entry["decomposition_id"]),
                    "mode": str(entry["mode"]),
                    "parameters": dict(entry["parameters"]),
                    "parts": parts_json,
                }
            )
        if contour_records:
            # Composite organisation: a real contour first, then the remaining
            # interior as its own component (residual geometry is derived from
            # the contour's actual footprint after the contour record is chosen).
            decompositions.append(
                {
                    "decomposition_id": "contour_residual",
                    "mode": "contour_residual",
                    "parameters": {"kind": "contour_residual"},
                    "parts": [
                        {"part_id": "contour", "primitive": "contour", "area_px": int(mask.sum())},
                        {"part_id": "residual", "dynamic": True, "area_px": 0},
                    ],
                }
            )
        domain_targets[target_id] = TargetDomain(
            target_id=target_id,
            origin_xy=origin,
            mask_shape=tuple(int(v) for v in mask.shape),
            area_px=int(mask.sum()),
            branch_paths=branch_paths,
            primitives=primitives,
            refusals=refusals,
            decompositions=decompositions,
            regions=regions,
        )

    diameter = float(profile.radius_px) * 2.0
    merges: List[MergeOption] = []
    for group, gap in cross_target_adjacency(
        masks, origins, diameter_px=diameter
    ):
        adjacency = []
        from ..primitives.parametric.merge import aligned_group_masks, target_gap_px

        aligned, _ = aligned_group_masks(masks, origins, list(group))
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                adjacency.append(
                    (group[i], group[j], float(target_gap_px(aligned[i], aligned[j])))
                )
        merges.append(
            MergeOption(
                merge_id=f"merge:{'+'.join(group)}",
                target_ids=tuple(group),
                gap_px=float(gap),
                adjacency_pairs=tuple(adjacency),
            )
        )
    return PlanningDomain(
        task_id=str(task_id),
        targets=domain_targets,
        merges=merges,
        tool_profile=dict(tool_profile),
        target_masks=masks,
        region_masks=region_masks,
    )
