"""Pure-data ``PlanningDomain`` carried by ``CandidateTaskSet``.

What it is: the only cross-paper interface that tells the decision layer which
discrete geometry a target can be instantiated with.  It carries *facts*, never
a preference:

* each original target's mask / origin reference and topology facts;
* the branch geometry the representation layer already produced
  (``branch_path_polylines``), when it exists;
* which primitives are available for a target and which discrete parameter
  records the deterministic geometry service accepts (feasible and refused with
  reasons);
* decomposition descriptions (parts' masks / origins) and merge adjacency
  groups declared by the representation;
* declared connection feasibility between targets (upstream facts only).

No model, no cost, no callback, no selection.  Masks stay in the NPZ archive
through the serializer; everything else is JSON.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class TargetDomain:
    """One original target as the parameter domain sees it."""

    target_id: str
    origin_xy: Tuple[int, int]
    mask_shape: Tuple[int, int]
    area_px: int
    branch_paths: Tuple[Tuple[Tuple[int, int], ...], ...] = ()
    #: primitive family -> ordered parameter records (JSON-safe)
    primitives: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
    #: primitive family -> refusal reasons (measurements, never actions)
    refusals: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
    #: named decompositions: {"decomposition_id","mode","parts":[{"part_id","mask","origin_xy","area_px"}]}
    decompositions: List[Dict[str, Any]] = field(default_factory=list)
    regions: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.target_id = str(self.target_id)
        self.origin_xy = (int(self.origin_xy[0]), int(self.origin_xy[1]))
        self.mask_shape = (int(self.mask_shape[0]), int(self.mask_shape[1]))
        self.area_px = int(self.area_px)
        self.branch_paths = tuple(
            tuple((int(p[0]), int(p[1])) for p in path) for path in self.branch_paths
        )
        self.primitives = {
            str(family): [dict(record) for record in records]
            for family, records in self.primitives.items()
        }
        self.refusals = {
            str(family): [dict(record) for record in records]
            for family, records in self.refusals.items()
        }
        self.decompositions = [dict(item) for item in self.decompositions]
        self.regions = {
            str(key): {
                **dict(value),
                "mask": None,
            }
            for key, value in self.regions.items()
        }

    def as_dict(self) -> Dict[str, Any]:
        return {
            "target_id": self.target_id,
            "origin_xy": [self.origin_xy[0], self.origin_xy[1]],
            "mask_shape": [self.mask_shape[0], self.mask_shape[1]],
            "area_px": self.area_px,
            "branch_paths": [
                [[int(p[0]), int(p[1])] for p in path] for path in self.branch_paths
            ],
            "primitives": {key: [dict(item) for item in value] for key, value in self.primitives.items()},
            "refusals": {key: [dict(item) for item in value] for key, value in self.refusals.items()},
            "decompositions": [dict(item) for item in self.decompositions],
            "regions": {key: dict(value) for key, value in self.regions.items()},
        }


@dataclass
class MergeOption:
    """One declared merge organisation (adjacent connected target group)."""

    merge_id: str
    target_ids: Tuple[str, ...]
    gap_px: float
    adjacency_pairs: Tuple[Tuple[str, str, float], ...] = ()

    def __post_init__(self) -> None:
        self.merge_id = str(self.merge_id)
        self.target_ids = tuple(str(item) for item in self.target_ids)
        self.gap_px = float(self.gap_px)
        self.adjacency_pairs = tuple(
            (str(a), str(b), float(gap)) for a, b, gap in self.adjacency_pairs
        )

    def as_dict(self) -> Dict[str, Any]:
        return {
            "merge_id": self.merge_id,
            "target_ids": list(self.target_ids),
            "gap_px": self.gap_px,
            "adjacency_pairs": [
                {"first": a, "second": b, "gap_px": gap}
                for a, b, gap in self.adjacency_pairs
            ],
        }


@dataclass
class PlanningDomain:
    """The decision layer's complete static parameter domain."""

    task_id: str
    targets: Dict[str, TargetDomain] = field(default_factory=dict)
    merges: List[MergeOption] = field(default_factory=list)
    tool_profile: Dict[str, Any] = field(default_factory=dict)
    #: upstream-declared connection feasibility between targets (image frame)
    connections: List[Dict[str, Any]] = field(default_factory=list)
    #: target masks by target_id (instances only; serialized as NPZ arrays)
    target_masks: Dict[str, np.ndarray] = field(default_factory=dict)
    #: decomposition part masks by scope_id (instances only; serialized as NPZ arrays)
    region_masks: Dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.task_id = str(self.task_id)
        self.targets = {str(key): value for key, value in self.targets.items()}
        self.merges = list(self.merges)
        self.tool_profile = dict(self.tool_profile)
        self.connections = [dict(item) for item in self.connections]
        self.target_masks = {
            str(key): np.asarray(value, dtype=bool)
            for key, value in self.target_masks.items()
        }
        self.region_masks = {
            str(key): np.asarray(value, dtype=bool)
            for key, value in self.region_masks.items()
        }

    # -- pure lookups ---------------------------------------------------------

    def target_ids(self) -> List[str]:
        return sorted(self.targets)

    def origin_map(self) -> Dict[str, Tuple[int, int]]:
        return {key: tuple(value.origin_xy) for key, value in self.targets.items()}

    def region_mask(self, target_id: str) -> np.ndarray:
        target_id = str(target_id)
        target = self.targets.get(target_id)
        if target is None:
            raise KeyError(f"unknown target_id {target_id!r} in planning domain")
        mask = self.target_masks.get(target_id)
        if mask is None:
            raise KeyError(
                f"target {target_id!r} has no mask in the planning domain; the "
                "geometry service cannot instantiate it"
            )
        return mask

    def branch_paths(self, target_id: str) -> Tuple[Tuple[Tuple[int, int], ...], ...]:
        target = self.targets.get(str(target_id))
        return () if target is None else target.branch_paths

    def decomposition_parts(self, target_id: str, decomposition_id: str) -> List[Dict[str, Any]]:
        target = self.targets.get(str(target_id))
        if target is None:
            return []
        for item in target.decompositions:
            if str(item.get("decomposition_id")) == str(decomposition_id):
                return list(item.get("parts", []))
        return []

    def parameter_records(self, target_id: str, primitive: str) -> List[Dict[str, Any]]:
        target = self.targets.get(str(target_id))
        if target is None:
            return []
        return list(target.primitives.get(str(primitive), []))

    def region_for(
        self, target_id: str, decomposition_id: str = "", part_id: str = ""
    ) -> Dict[str, Any]:
        """Resolve the real region record ``(mask, origin_xy)`` for one target scope.

        Without a decomposition/part scope this is the original target region.
        With a decomposition scope the part's own mask (stored in
        ``regions``) and its globalized image origin are returned, so the
        geometry service instantiates exactly that part.
        """

        key = str(target_id)
        if not decomposition_id:
            target = self.targets.get(key)
            if target is None:
                raise KeyError(f"unknown target_id {key!r} in planning domain")
            return {
                "mask": self.region_mask(key),
                "origin_xy": tuple(target.origin_xy),
                "scope_id": key,
            }
        scope_id = f"{key}:decomp:{decomposition_id}"
        if part_id:
            scope_id = f"{scope_id}:{part_id}"
        record = target_record = None
        for target in self.targets.values():
            if scope_id in target.regions:
                record = target.regions[scope_id]
                break
        if record is None:
            raise KeyError(f"planning domain has no region record {scope_id!r}")
        mask = self.region_masks.get(scope_id)
        if mask is None:
            raise KeyError(f"planning domain region {scope_id!r} has no mask")
        origin = record.get("origin_xy", (0, 0))
        return {
            "mask": np.asarray(mask, dtype=bool),
            "origin_xy": (int(origin[0]), int(origin[1])),
            "scope_id": scope_id,
        }

    def merge_inputs(self, merge_id: str) -> Dict[str, Any]:
        """Aligned union crop + per-target aligned masks of one merge option."""

        merge = next((item for item in self.merges if item.merge_id == str(merge_id)), None)
        if merge is None:
            raise KeyError(f"unknown merge_id {merge_id!r} in planning domain")
        origins = self.origin_map()
        masks = {name: self.region_mask(name) for name in merge.target_ids}
        aligned, origin = _aligned_group(masks, origins, list(merge.target_ids))
        union = np.zeros_like(aligned[0], dtype=bool)
        for mask in aligned:
            union |= mask
        return {
            "mask": union,
            "origin_xy": tuple(origin),
            "target_ids": merge.target_ids,
            "merge_id": merge.merge_id,
        }

    def as_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "targets": [self.targets[key].as_dict() for key in sorted(self.targets)],
            "merges": [merge.as_dict() for merge in self.merges],
            "tool_profile": dict(self.tool_profile),
            "connections": [dict(item) for item in self.connections],
        }


def _aligned_group(masks_by_target, origins, group):
    from ..primitives.parametric.merge import aligned_group_masks

    return aligned_group_masks(masks_by_target, origins, group)
