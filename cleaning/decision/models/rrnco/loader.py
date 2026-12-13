"""Build the joint policy and load the pinned weights strictly.

The load is two independent proofs, neither of which can be skipped:

* :func:`cleaning.decision.models.rrnco.weights.load_verified_tensors` proves the
  file on disk is the pinned checkpoint (SHA-256, size, manifest, tensor count,
  parameter count);
* :func:`load_policy` proves the mapping is *complete*: the checkpoint's
  ``policy.*`` tensors must equal, key for key, the union of the architecture's
  encoder and decoder parameters. Missing or unexpected keys are an error --
  a partially loaded network would answer with silently random weights.

The adapter's parameters are deliberately absent from that comparison: they are
the new, separately-provenanced part, and they start from their own
initialisation rather than from a checkpoint that never contained them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch

from .checkpoint_loader import CheckpointMetadata, load_checkpoint_metadata
from .network import RrncoArchitecture, RrncoJointPolicy
from .weights import load_verified_tensors

_CHECKPOINT_PREFIX = "policy."


class CheckpointLoadError(RuntimeError):
    """The checkpoint does not match the architecture exactly."""


@dataclass(frozen=True)
class LoadReport:
    """Evidence of a complete, exact load."""

    checkpoint_sha256: str
    checkpoint_tensors: int
    loaded_tensors: int
    missing_keys: int
    unexpected_keys: int
    pretrained_parameters: int
    adapter_parameters: int
    architecture: RrncoArchitecture

    def as_dict(self) -> Dict[str, object]:
        return {
            "checkpoint_sha256": self.checkpoint_sha256,
            "checkpoint_tensors": self.checkpoint_tensors,
            "loaded_tensors": self.loaded_tensors,
            "missing_keys": self.missing_keys,
            "unexpected_keys": self.unexpected_keys,
            "pretrained_parameters": self.pretrained_parameters,
            "adapter_parameters": self.adapter_parameters,
            "architecture": {
                "embed_dim": self.architecture.embed_dim,
                "encoder_layers": self.architecture.encoder_layers,
                "hidden": self.architecture.hidden,
                "heads": self.architecture.heads,
                "sample_size": self.architecture.sample_size,
            },
        }


def load_policy(
    *,
    root=None,
    freeze_pretrained: bool = True,
    metadata: CheckpointMetadata | None = None,
    tensors: Dict[str, torch.Tensor] | None = None,
) -> tuple:
    """Return ``(policy, report)`` with every pretrained tensor loaded exactly."""

    if metadata is None or tensors is None:
        tensors, metadata = load_verified_tensors(root)
    architecture = RrncoArchitecture.from_manifest(metadata.manifest)
    policy = RrncoJointPolicy(architecture, freeze_pretrained=freeze_pretrained)

    stripped = {
        name[len(_CHECKPOINT_PREFIX) :]: value
        for name, value in tensors.items()
        if name.startswith(_CHECKPOINT_PREFIX)
    }
    if not stripped:
        raise CheckpointLoadError("checkpoint contains no 'policy.*' tensors")
    foreign = sorted(
        name for name in tensors if not name.startswith(_CHECKPOINT_PREFIX)
    )
    if foreign:
        raise CheckpointLoadError(
            "checkpoint holds tensors outside the 'policy.' namespace: "
            + ", ".join(foreign[:8])
        )

    expected = {
        name: value
        for name, value in policy.state_dict().items()
        if name.startswith(("encoder.", "decoder."))
    }
    missing = sorted(set(expected) - set(stripped))
    unexpected = sorted(set(stripped) - set(expected))
    if missing or unexpected:
        raise CheckpointLoadError(
            "checkpoint does not match the architecture: "
            f"{len(missing)} missing (e.g. {missing[:4]}), "
            f"{len(unexpected)} unexpected (e.g. {unexpected[:4]})"
        )
    for name, value in stripped.items():
        if tuple(value.shape) != tuple(expected[name].shape):
            raise CheckpointLoadError(
                f"shape mismatch for {name}: checkpoint {tuple(value.shape)} vs "
                f"architecture {tuple(expected[name].shape)}"
            )

    result = policy.load_state_dict(stripped, strict=False)
    if result.unexpected_keys:
        raise CheckpointLoadError(
            "unexpected keys while loading: " + ", ".join(sorted(result.unexpected_keys)[:8])
        )
    adapter_keys = {
        name for name in policy.state_dict() if name.startswith("adapter.")
    }
    if set(result.missing_keys) != adapter_keys:
        raise CheckpointLoadError(
            "loaded state dict left keys unfilled that are not adapter parameters: "
            + ", ".join(sorted(set(result.missing_keys) - adapter_keys)[:8])
        )

    report = LoadReport(
        checkpoint_sha256=metadata.sha256,
        checkpoint_tensors=len(tensors),
        loaded_tensors=len(stripped),
        missing_keys=len(missing),
        unexpected_keys=len(unexpected),
        pretrained_parameters=policy.pretrained_parameter_count(),
        adapter_parameters=policy.adapter_parameter_count(),
        architecture=architecture,
    )
    policy.eval()
    return policy, report


def checkpoint_facts(root=None) -> Dict[str, object]:
    """Metadata-only facts, without building or loading the network."""

    metadata = load_checkpoint_metadata(root)
    return {
        "path": metadata.path,
        "sha256": metadata.sha256,
        "bytes": metadata.byte_size,
        "manifest": metadata.manifest,
    }
