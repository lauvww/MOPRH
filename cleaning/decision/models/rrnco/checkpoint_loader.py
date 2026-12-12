"""Verify the RRNCO checkpoint without importing any training code.

The weights are data. This module only proves that the file present on disk is
the file the project pinned: existence, size and SHA-256, cross-checked
against ``checkpoints/MANIFEST.json``. It never loads tensors, never imports
torch/rl4co/tensordict, and returns read-only metadata.

A missing or mismatched checkpoint is an explicit error. Silently degrading to
"some model" would make an experiment's provenance unknowable.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

CHECKPOINT_SHA256 = "0775f27aeb2abfb80ca19cd6365ce887fb71c2f925da247988f171b1fcff1cd3"
CHECKPOINT_RELATIVE_PATH = Path("checkpoints") / "ATSP" / "epoch_199.ckpt"
MANIFEST_RELATIVE_PATH = Path("checkpoints") / "MANIFEST.json"


@dataclass(frozen=True)
class CheckpointMetadata:
    """Read-only facts about the verified checkpoint."""

    path: str
    sha256: str
    byte_size: int
    manifest: Dict[str, object]


def repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_checkpoint_metadata(root=None) -> CheckpointMetadata:
    """Verify the pinned checkpoint and return its metadata; raise on mismatch."""

    base = Path(root) if root is not None else repo_root()
    checkpoint = base / CHECKPOINT_RELATIVE_PATH
    manifest_path = base / MANIFEST_RELATIVE_PATH
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"RRNCO checkpoint not found: {checkpoint}. The weights are data and are "
            "not regenerable from this repository; restore the pinned file."
        )
    if not manifest_path.is_file():
        raise FileNotFoundError(f"RRNCO checkpoint manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_sha = str(manifest.get("sha256", ""))
    if manifest_sha != CHECKPOINT_SHA256:
        raise ValueError(
            f"MANIFEST.json sha256 {manifest_sha!r} disagrees with the pinned "
            f"{CHECKPOINT_SHA256!r}"
        )
    actual = _sha256(checkpoint)
    if actual != CHECKPOINT_SHA256:
        raise ValueError(
            f"checkpoint sha256 mismatch: {checkpoint} has {actual}, expected {CHECKPOINT_SHA256}"
        )
    byte_size = int(checkpoint.stat().st_size)
    declared_bytes = int(manifest.get("bytes", byte_size))
    if byte_size != declared_bytes:
        raise ValueError(
            f"checkpoint size mismatch: {checkpoint} has {byte_size} bytes, manifest declares {declared_bytes}"
        )
    return CheckpointMetadata(
        path=str(checkpoint),
        sha256=actual,
        byte_size=byte_size,
        manifest=manifest,
    )
