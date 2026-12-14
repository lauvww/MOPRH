"""Group-aware 70/15/15 split over the cached corpus.

The ``val``/``test`` directory names of the mask corpus are **not** a usable
train/validation/test split: ``data/mask_64B/scene_groups.json`` groups 200 masks
into 143 union-find components over GT pollution-mask IoU >= 0.45, and eight of
those components straddle the two directories. Splitting by directory would put
the same scene on both sides of the evaluation, which is leakage, not evidence.

So the split is drawn over **groups**, never over instances: a group is assigned
whole to one side. Group order is shuffled by a fixed seed and cut at 70/15/15 by
instance count (a large group is not allowed to tilt the sizes), and the decision
is written to ``split_manifest.json`` so that every later run is auditable and
reproducible.

Instances with no motion units are excluded from the sample counts and listed
separately as ``evaluation_only``: they are legality fixtures, not training data.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from .dataset import TaskSetCorpus

_SPLITS = ("train", "val", "test")
_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}


class SplitError(RuntimeError):
    """The grouping and the corpus disagree, or a split would leak."""


@dataclass(frozen=True)
class SplitManifest:
    """The committed split: group -> instances, plus the counts it produces."""

    seed: int
    groups: Dict[str, List[str]]
    assignment: Dict[str, str]
    evaluation_only: List[str]
    counts: Dict[str, Dict[str, int]]
    excluded: List[str] = field(default_factory=list)
    #: Corpus manifest identity the split was drawn from (set when written).
    dataset_manifest_hash: str = ""
    dataset_manifest: str = ""
    #: Hash of the scene_groups mapping the split was drawn from.
    scene_groups_hash: str = ""
    corpus_counts: Dict[str, int] = field(default_factory=dict)

    def semantic_hash(self) -> str:
        """Stable digest of the split's meaning (no timestamps)."""

        payload = {
            "seed": int(self.seed),
            "groups": {
                str(group_id): sorted(str(i) for i in ids)
                for group_id, ids in sorted(self.groups.items())
            },
            "assignment": {
                str(i): str(side) for i, side in sorted(self.assignment.items())
            },
            "evaluation_only": sorted(str(i) for i in self.evaluation_only),
            "excluded": sorted(str(i) for i in self.excluded),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def instances(self, split: str) -> List[str]:
        if split not in _SPLITS:
            raise SplitError(f"unknown split {split!r}")
        return sorted(
            instance_id
            for instance_id, side in self.assignment.items()
            if side == split
        )

    def as_dict(self) -> Dict[str, object]:
        return {
            "artifact": "joint_motion_policy_split",
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "method": (
                "scene_groups.json union-find components (GT IoU >= 0.45) assigned "
                "whole to one side; group order shuffled by seed, cut at 70/15/15 "
                "by instance count"
            ),
            "seed": int(self.seed),
            "fractions": dict(_FRACTIONS),
            "group_count": len(self.groups),
            "instance_count": sum(len(ids) for ids in self.groups.values()),
            "evaluation_only_count": len(self.evaluation_only),
            "excluded_count": len(self.excluded),
            "counts": self.counts,
            "groups": {
                group_id: {
                    "split": self.assignment[ids[0]],
                    "instances": list(ids),
                }
                for group_id, ids in sorted(self.groups.items())
            },
            "splits": {split: self.instances(split) for split in _SPLITS},
            "evaluation_only": list(self.evaluation_only),
            "excluded": list(self.excluded),
            "dataset_manifest": str(self.dataset_manifest),
            "dataset_manifest_hash": str(self.dataset_manifest_hash),
            "scene_groups_hash": str(self.scene_groups_hash),
            "corpus_counts": dict(self.corpus_counts),
            "split_manifest_hash": self.semantic_hash(),
        }


def load_scene_groups(path) -> Dict[str, str]:
    """``instance_id -> group_id`` from the authoritative grouping artifact."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    groups = payload.get("groups")
    if not isinstance(groups, dict) or not groups:
        raise SplitError(f"{path} carries no 'groups' mapping")
    return {str(key): str(value) for key, value in groups.items()}


def scene_groups_hash(groups: Dict[str, str]) -> str:
    """Stable digest of the ``instance_id -> group_id`` mapping."""

    encoded = json.dumps(
        {str(key): str(value) for key, value in sorted(groups.items())},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_split(
    corpus: TaskSetCorpus,
    *,
    scene_groups_path,
    seed: int = 0,
) -> SplitManifest:
    """Assign whole scene groups to train/val/test, never splitting one."""

    scene_groups = load_scene_groups(scene_groups_path)
    groups_digest = scene_groups_hash(scene_groups)
    instance_ids = corpus.instance_ids()
    missing = [instance_id for instance_id in instance_ids if instance_id not in scene_groups]
    if missing:
        raise SplitError(
            f"{len(missing)} corpus instances are absent from the scene grouping: "
            f"{missing[:5]}"
        )

    groups: Dict[str, List[str]] = {}
    for instance_id in instance_ids:
        record = corpus.instances[instance_id]
        if record.empty or record.excluded:
            # Empty instances are legality fixtures; excluded ones are too
            # expensive to load inside a loop. Neither may be a sample, and
            # neither may pull its scene group into a split.
            continue
        groups.setdefault(scene_groups[instance_id], []).append(instance_id)
    if not groups:
        raise SplitError("the corpus holds no non-empty instance")

    # Shuffle the *groups*, then cut by instance count. A single 28-instance
    # group cannot be allowed to decide the split sizes, so the cut points are
    # computed on the running total and the leftover goes to train.
    ordered = sorted(groups)
    random.Random(int(seed)).shuffle(ordered)
    total = sum(len(groups[group_id]) for group_id in ordered)
    targets = {
        "train": _FRACTIONS["train"] * total,
        "val": _FRACTIONS["val"] * total,
        "test": _FRACTIONS["test"] * total,
    }
    assignment: Dict[str, str] = {}
    filled = {split: 0 for split in _SPLITS}
    for group_id in ordered:
        size = len(groups[group_id])
        # Give the group to the split furthest below its target share.
        split = min(
            _SPLITS,
            key=lambda name: (filled[name] + size) / max(targets[name], 1e-9),
        )
        assignment[group_id] = split
        filled[split] += size

    per_instance: Dict[str, str] = {}
    for group_id, ids in groups.items():
        for instance_id in ids:
            per_instance[instance_id] = assignment[group_id]

    # No group may appear on two sides. This is the property the directory split
    # violated, so it is verified rather than assumed.
    for group_id in groups:
        sides = {per_instance[instance_id] for instance_id in groups[group_id]}
        if len(sides) != 1:
            raise SplitError(f"group {group_id} leaked across splits: {sorted(sides)}")

    counts = {}
    for split in _SPLITS:
        ids = [i for i, side in per_instance.items() if side == split]
        counts[split] = {
            "instances": len(ids),
            "groups": sum(1 for g, s in assignment.items() if s == split),
            "largest_group": max(
                (len(groups[g]) for g, s in assignment.items() if s == split),
                default=0,
            ),
            "targets": sum(corpus.instances[i].targets for i in ids),
            "plans": sum(corpus.instances[i].plans for i in ids),
            "units": sum(corpus.instances[i].units for i in ids),
        }

    evaluation_only = sorted(
        instance_id for instance_id in instance_ids if corpus.instances[instance_id].empty
    )
    excluded = sorted(
        instance_id for instance_id in instance_ids if corpus.instances[instance_id].excluded
    )
    return SplitManifest(
        seed=int(seed),
        groups={group_id: sorted(ids) for group_id, ids in groups.items()},
        assignment=per_instance,
        evaluation_only=evaluation_only,
        counts=counts,
        excluded=excluded,
        dataset_manifest_hash=str(getattr(corpus, "manifest_sha256", "")),
        dataset_manifest=str(getattr(corpus, "manifest_path", "")),
        scene_groups_hash=groups_digest,
        corpus_counts=dict(corpus.counts()) if hasattr(corpus, "counts") else {},
    )


def write_split(manifest: SplitManifest, path, *, extra: Optional[dict] = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = manifest.as_dict()
    if extra:
        payload.update(extra)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return path


def load_split(path) -> SplitManifest:
    """Read a written split back, so training does not re-draw it."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    groups = {
        group_id: list(record["instances"])
        for group_id, record in payload["groups"].items()
    }
    assignment: Dict[str, str] = {}
    for group_id, record in payload["groups"].items():
        for instance_id in record["instances"]:
            assignment[instance_id] = str(record["split"])
    return SplitManifest(
        seed=int(payload["seed"]),
        groups=groups,
        assignment=assignment,
        evaluation_only=list(payload.get("evaluation_only", [])),
        counts=dict(payload.get("counts", {})),
        excluded=list(payload.get("excluded", [])),
        dataset_manifest_hash=str(payload.get("dataset_manifest_hash", "")),
        dataset_manifest=str(payload.get("dataset_manifest", "")),
        scene_groups_hash=str(payload.get("scene_groups_hash", "")),
        corpus_counts=dict(payload.get("corpus_counts", {})),
    )
