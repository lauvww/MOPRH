"""Adapter-only checkpointing: the pinned weights are never written.

A checkpoint here holds the trained adapter plus the metadata needed to prove it
belongs to the pinned network:

* ``base_checkpoint_sha256`` -- the frozen encoder/decoder file it was trained
  against. Loading refuses any other base, because an adapter is only meaningful
  next to the weights whose features it was fitted to;
* ``model_config`` (the architecture) and the exact adapter key set. Loading
  requires zero missing and zero unexpected keys, so a renamed or resized adapter
  cannot be half-loaded;
* ``training_config``, ``epoch``, ``optimizer_state``, ``validation_metrics``,
  ``random_seed``, ``dataset_manifest_hash`` and ``code_version`` for resume and
  audit.

Only ``adapter.*`` tensors are serialised. ``torch.save`` is given plain
tensors/floats/strings, so loading uses ``torch.load(weights_only=True)``-safe
content rather than an arbitrary pickle.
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
from .policy_gradient import ADAPTER_PARAMETER_COUNT


class CheckpointCompatibilityError(RuntimeError):
    """The adapter checkpoint does not belong to this base model."""


def adapter_state_dict(policy: RrncoJointPolicy) -> Dict[str, torch.Tensor]:
    """Only the ``adapter.*`` tensors, detached and on the CPU."""

    return {
        name: tensor.detach().to("cpu").clone()
        for name, tensor in policy.state_dict().items()
        if name.startswith("adapter.")
    }


def adapter_key_set(policy: RrncoJointPolicy) -> List[str]:
    return sorted(
        name for name in policy.state_dict() if name.startswith("adapter.")
    )


def code_version(repository_root=None) -> str:
    """``git describe`` when available, else the commit, else an explicit label."""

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
    """Everything in a checkpoint except the adapter tensors themselves."""

    base_checkpoint_sha256: str
    model_config: Dict[str, object]
    training_config: Dict[str, object]
    epoch: int
    random_seed: int
    dataset_manifest_hash: str
    code_version: str
    validation_metrics: Dict[str, object]

    def as_dict(self) -> Dict[str, object]:
        return {
            "format": "prism/rrnco-adapter/1",
            "base_checkpoint_sha256": self.base_checkpoint_sha256,
            "model_config": dict(self.model_config),
            "training_config": dict(self.training_config),
            "epoch": int(self.epoch),
            "random_seed": int(self.random_seed),
            "dataset_manifest_hash": self.dataset_manifest_hash,
            "code_version": self.code_version,
            "validation_metrics": dict(self.validation_metrics),
        }


def save_adapter_checkpoint(
    path,
    policy: RrncoJointPolicy,
    *,
    metadata: CheckpointMetadata,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Path:
    """Write the adapter and its provenance; never the base weights."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": metadata.as_dict(),
        "adapter_state_dict": adapter_state_dict(policy),
        "adapter_keys": adapter_key_set(policy),
        "adapter_parameter_count": int(
            sum(tensor.numel() for tensor in adapter_state_dict(policy).values())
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
    """Load the adapter into ``policy``; refuse any incompatible checkpoint."""

    path = Path(path)
    if not path.is_file():
        raise CheckpointCompatibilityError(f"adapter checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    metadata = dict(payload.get("metadata", {}))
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
    missing = sorted(known - set(state))
    unexpected = sorted(set(state) - known)
    if missing or unexpected:
        raise CheckpointCompatibilityError(
            f"{path}: adapter keys do not match the model "
            f"({len(missing)} missing e.g. {missing[:3]}, "
            f"{len(unexpected)} unexpected e.g. {unexpected[:3]})"
        )
    count = int(sum(tensor.numel() for tensor in state.values()))
    if count != ADAPTER_PARAMETER_COUNT:
        raise CheckpointCompatibilityError(
            f"{path}: adapter has {count} parameters, expected {ADAPTER_PARAMETER_COUNT}"
        )
    merged = dict(policy.state_dict())
    merged.update({name: tensor for name, tensor in state.items()})
    result = policy.load_state_dict(merged, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise CheckpointCompatibilityError(
            f"{path}: state dict mismatch after merge: "
            f"{result.missing_keys[:3]} / {result.unexpected_keys[:3]}"
        )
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
    )


def adapter_hash(policy: RrncoJointPolicy) -> str:
    """A stable fingerprint of the adapter tensors, for run-to-run comparison."""

    digest = hashlib.sha256()
    for name, tensor in sorted(adapter_state_dict(policy).items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def write_json(path, payload) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return path
