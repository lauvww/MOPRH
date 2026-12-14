"""Adapter checkpoint format ``morph/joint-motion-policy/1`` only.

A checkpoint carries the trained ``adapter.*`` state, optimizer state, epoch,
model/training configuration, action/feature schema identifiers, base checkpoint
weight digest and dataset manifest identity.  Old adapter formats are kept as
historical result files and are never loaded or migrated: one format is read and
written.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import torch

from ..models.rrnco.checkpoint_loader import CHECKPOINT_SHA256
from ..models.rrnco.network import RrncoJointPolicy
from ..action_space.state_encoder import local_feature_dimensions

CHECKPOINT_FORMAT = "morph/joint-motion-policy/1"
ACTION_SCHEMA = "morph/actions/five-kind/1"
FEATURE_SCHEMA = "morph/static-local-state/2"


class CheckpointCompatibilityError(RuntimeError):
    """The adapter checkpoint does not belong to this base model or schema."""


def adapter_state_dict(policy: RrncoJointPolicy) -> Dict[str, torch.Tensor]:
    return {
        name: tensor.detach().to("cpu").clone()
        for name, tensor in policy.state_dict().items()
        if name.startswith("adapter.")
    }


def adapter_key_set(policy: RrncoJointPolicy) -> List[str]:
    return sorted(name for name in policy.state_dict() if name.startswith("adapter."))


def code_version(repository_root=None) -> str:
    root = Path(repository_root) if repository_root is not None else Path(__file__).resolve().parents[3]
    for args in (("describe", "--always", "--dirty"), ("rev-parse", "HEAD")):
        try:
            value = subprocess.run(
                ["git", *args],
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if value.returncode == 0 and value.stdout.strip():
            return value.stdout.strip()
    return "unknown"


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class CheckpointMetadata:
    base_checkpoint_sha256: str
    model_config: Dict[str, object]
    training_config: Dict[str, object]
    epoch: int
    random_seed: int
    dataset_manifest_hash: str
    code_version: str
    validation_metrics: Dict[str, object]
    action_schema: str = ACTION_SCHEMA
    feature_schema: str = FEATURE_SCHEMA
    adapter_parameter_count: int = 0
    feature_dimensions: Dict[str, int] = None
    best_validation_metrics: Dict[str, object] = None
    best_epoch: int = 0
    best_patience: int = 0
    split_manifest_hash: str = ""
    scene_groups_hash: str = ""

    def as_dict(self) -> Dict[str, object]:
        return {
            "format": CHECKPOINT_FORMAT,
            "action_schema": self.action_schema,
            "feature_schema": self.feature_schema,
            "feature_dimensions": dict(self.feature_dimensions or local_feature_dimensions()),
            "adapter_parameter_count": int(self.adapter_parameter_count),
            "base_checkpoint_sha256": self.base_checkpoint_sha256,
            "model_config": dict(self.model_config),
            "training_config": dict(self.training_config),
            "epoch": int(self.epoch),
            "random_seed": int(self.random_seed),
            "dataset_manifest_hash": self.dataset_manifest_hash,
            "split_manifest_hash": str(self.split_manifest_hash),
            "scene_groups_hash": str(self.scene_groups_hash),
            "code_version": self.code_version,
            "validation_metrics": dict(self.validation_metrics),
            "best_validation_metrics": dict(self.best_validation_metrics or {}),
            "best_epoch": int(self.best_epoch),
            "best_patience": int(self.best_patience),
        }


def save_adapter_checkpoint(
    path,
    policy: RrncoJointPolicy,
    *,
    metadata: CheckpointMetadata,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = adapter_state_dict(policy)
    enriched = metadata.__class__(
        **{
            **metadata.__dict__,
            "adapter_parameter_count": int(
                sum(tensor.numel() for tensor in state.values())
            ),
            "feature_dimensions": local_feature_dimensions(),
        }
    )
    payload = {
        "metadata": enriched.as_dict(),
        "adapter_state_dict": state,
        "adapter_keys": adapter_key_set(policy),
        "adapter_parameter_count": int(
            sum(tensor.numel() for tensor in state.values())
        ),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
    }
    torch.save(payload, path)
    return path


def load_adapter_checkpoint(
    path,
    policy: RrncoJointPolicy,
    *,
    optimizer: Optional[torch.optim.Optimizer] = None,
    expected_base_sha256: str = CHECKPOINT_SHA256,
) -> CheckpointMetadata:
    """Strictly load one ``morph/joint-motion-policy/1`` checkpoint."""

    path = Path(path)
    if not path.is_file():
        raise CheckpointCompatibilityError(f"adapter checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    metadata = dict(payload.get("metadata", {}))
    if metadata.get("format") != CHECKPOINT_FORMAT:
        raise CheckpointCompatibilityError(
            f"{path}: format {metadata.get('format')!r} is not {CHECKPOINT_FORMAT!r}; "
            "old adapter files are historical results and are not migrated"
        )
    if metadata.get("action_schema") != ACTION_SCHEMA or metadata.get(
        "feature_schema"
    ) != FEATURE_SCHEMA:
        raise CheckpointCompatibilityError(
            f"{path}: action/feature schema mismatch: "
            f"{metadata.get('action_schema')!r}/{metadata.get('feature_schema')!r}"
        )
    base = str(metadata.get("base_checkpoint_sha256", ""))
    if base != expected_base_sha256:
        raise CheckpointCompatibilityError(
            f"{path}: trained against base checkpoint {base!r}, but this repository "
            f"pins {expected_base_sha256!r}; the adapter cannot be attached"
        )
    state = payload.get("adapter_state_dict")
    if not isinstance(state, dict) or not state:
        raise CheckpointCompatibilityError(f"{path}: no adapter tensors")
    known = set(adapter_key_set(policy))
    unexpected = sorted(set(state) - known)
    missing = sorted(known - set(state))
    if unexpected or missing:
        raise CheckpointCompatibilityError(
            f"{path}: adapter keys do not match the model "
            f"(missing={missing[:3]}, unexpected={unexpected[:3]})"
        )
    expected_shapes = {name: tuple(tensor.shape) for name, tensor in adapter_state_dict(policy).items()}
    for name, tensor in state.items():
        if tuple(tensor.shape) != expected_shapes[name]:
            raise CheckpointCompatibilityError(
                f"{path}: shape mismatch for {name}: {tuple(tensor.shape)} vs {expected_shapes[name]}"
            )
    merged = dict(policy.state_dict())
    merged.update({name: tensor for name, tensor in state.items()})
    policy.load_state_dict(merged, strict=True)
    if optimizer is not None and payload.get("optimizer_state") is not None:
        optimizer.load_state_dict(payload["optimizer_state"])
    return CheckpointMetadata(
        base_checkpoint_sha256=base,
        model_config=dict(metadata.get("model_config", {})),
        training_config=dict(metadata.get("training_config", {})),
        epoch=int(metadata.get("epoch", 0)),
        random_seed=int(metadata.get("random_seed", 0)),
        dataset_manifest_hash=str(metadata.get("dataset_manifest_hash", "")),
        code_version=str(metadata.get("code_version", "")),
        validation_metrics=dict(metadata.get("validation_metrics", {})),
        action_schema=str(metadata.get("action_schema", ACTION_SCHEMA)),
        feature_schema=str(metadata.get("feature_schema", FEATURE_SCHEMA)),
        adapter_parameter_count=int(metadata.get("adapter_parameter_count", 0)),
        feature_dimensions=dict(metadata.get("feature_dimensions", {}) or {}) or None,
        best_validation_metrics=dict(metadata.get("best_validation_metrics", {}) or {}),
        best_epoch=int(metadata.get("best_epoch", 0)),
        best_patience=int(metadata.get("best_patience", 0)),
        split_manifest_hash=str(metadata.get("split_manifest_hash", "")),
        scene_groups_hash=str(metadata.get("scene_groups_hash", "")),
    )


def adapter_hash(policy: RrncoJointPolicy) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(adapter_state_dict(policy).items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def write_json(path, payload) -> Path:
    from .metrics import json_safe

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(json_safe(payload), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return path
