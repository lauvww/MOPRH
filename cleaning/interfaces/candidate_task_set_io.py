"""Save/load a CandidateTaskSet as a linked JSON + NPZ pair.

The JSON records the relative NPZ path, so the pair stays relocatable and a
missing archive is an explicit ``FileNotFoundError`` rather than an empty
geometry that a downstream layer would silently plan over.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from .serializer import candidate_task_set_from_payload, task_payload


def save_candidate_task_set(task_set, json_path, npz_path=None) -> None:
    """Write JSON metadata and the NPZ arrays as one linked artifact pair."""

    json_path = Path(json_path)
    npz_path = Path(npz_path) if npz_path is not None else json_path.with_suffix(".npz")
    payload, arrays = task_payload(task_set)
    payload["geometry_archive"] = os.path.relpath(npz_path, json_path.parent)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_path, **arrays)
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def load_candidate_task_set(json_path, npz_path=None):
    """Read the pair back into the contract; missing geometry raises."""

    json_path = Path(json_path)
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    archive = (
        Path(npz_path)
        if npz_path is not None
        else json_path.parent / str(payload.get("geometry_archive", ""))
    )
    if not archive.is_file():
        raise FileNotFoundError(f"CandidateTaskSet geometry archive not found: {archive}")
    with np.load(archive, allow_pickle=False) as arrays:
        return candidate_task_set_from_payload(payload, {name: arrays[name] for name in arrays.files})
