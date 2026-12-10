"""Reading a learned ordering policy's weights without importing its code.

The ordering policy used by the decision layer was trained in a separate
research project. That project is being retired; only its trained weights
survive. This module therefore reads the checkpoint's tensors directly and
never imports, vendors or references the training code:

* a ``.ckpt`` is a zip archive holding a pickled ``state_dict`` plus raw
  storage blobs;
* the pickled object graph is reconstructed with a restricted unpickler that
  maps every non-builtin class to an inert placeholder, so no training-repo
  module is ever imported and no arbitrary code can run;
* tensors are rebuilt from the blobs with ``torch.frombuffer`` +
  ``as_strided``, preserving the stored shape, stride and offset.

The result is a plain ``{name: Tensor}`` mapping. Everything downstream treats
it as data.
"""

from __future__ import annotations

import collections
import io
import pickle
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch

# Storage classes are only labels in a checkpoint; the dtype says how to read
# the blob. Anything not listed falls back to float32.
_STORAGE_DTYPES = {
    "FloatStorage": torch.float32,
    "DoubleStorage": torch.float64,
    "HalfStorage": torch.float16,
    "LongStorage": torch.int64,
    "IntStorage": torch.int32,
    "ShortStorage": torch.int16,
    "CharStorage": torch.int8,
    "ByteStorage": torch.uint8,
    "BoolStorage": torch.bool,
}


class CheckpointError(RuntimeError):
    """Raised when a checkpoint cannot be read as a plain tensor mapping."""


def _rebuild_tensor_v2(storage, offset, size, stride, *args, **kwargs):
    return torch.as_strided(storage, tuple(size), tuple(stride), int(offset))


# Only these builtins are ever legitimate inside a state_dict pickle. A
# checkpoint needs containers and scalars; it never needs eval/exec/open/
# getattr/__import__. Anything outside this table is rejected, so a hostile
# checkpoint cannot turn "load weights" into "run code".
_SAFE_BUILTINS = {
    "dict": dict,
    "list": list,
    "tuple": tuple,
    "set": set,
    "frozenset": frozenset,
    "int": int,
    "float": float,
    "complex": complex,
    "bool": bool,
    "str": str,
    "bytes": bytes,
    "bytearray": bytearray,
    "slice": slice,
    "range": range,
    "object": object,
}

_SAFE_COLLECTIONS = {
    "OrderedDict": collections.OrderedDict,
    "defaultdict": collections.defaultdict,
    "Counter": collections.Counter,
    "deque": collections.deque,
}


class _CheckpointUnpickler(pickle.Unpickler):
    def __init__(self, handle, archive: zipfile.ZipFile):
        super().__init__(handle)
        self._archive = archive
        self._storages: Dict[str, torch.Tensor] = {}
        self._classes: Dict[str, type] = {}

    def find_class(self, module: str, name: str):
        if name == "_rebuild_tensor_v2":
            return _rebuild_tensor_v2
        if name.endswith("Storage"):
            # Storage types appear only as dtype labels in a persistent id.
            return name
        if module == "collections" and name in _SAFE_COLLECTIONS:
            return _SAFE_COLLECTIONS[name]
        if module in ("builtins", "__builtin__") and name in _SAFE_BUILTINS:
            return _SAFE_BUILTINS[name]
        # Everything else -- including any real training-repo class -- becomes
        # an inert placeholder. It cannot execute and cannot import a module.
        key = module + "." + name
        if key not in self._classes:
            self._classes[key] = _inert_class(key)
        return self._classes[key]

    def persistent_load(self, pid):
        # (kind, storage_type, key, location, numel) as written by torch.save.
        _, storage_type, key, _, numel = pid
        key = str(key)
        if key in self._storages:
            return self._storages[key]
        raw = self._archive.read(f"archive/data/{key}")
        dtype = _STORAGE_DTYPES.get(str(storage_type), torch.float32)
        element_size = torch.tensor([], dtype=dtype).element_size()
        if int(numel) * element_size > len(raw):
            raise CheckpointError(
                f"storage {key} declares {numel} elements of {dtype} but the "
                f"archive holds only {len(raw)} bytes"
            )
        tensor = torch.frombuffer(bytearray(raw), dtype=dtype).clone()
        self._storages[key] = tensor
        return tensor


def _inert_class(qualified_name: str) -> type:
    """Placeholder for a class referenced by a checkpoint.

    Accepts construction with any arguments, records its state, and has no
    methods that do anything: it is data, not behaviour.
    """

    def __init__(self, *args, **kwargs):
        self._args = args
        self._kwargs = kwargs

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)

    return type(
        qualified_name.rsplit(".", 1)[-1] or "Inert",
        (),
        {"__init__": __init__, "__setstate__": __setstate__},
    )


def load_state_dict(checkpoint_path: Path | str) -> Dict[str, torch.Tensor]:
    """Read a checkpoint into a plain ``{tensor_name: tensor}`` mapping."""

    path = Path(checkpoint_path)
    if not path.is_file():
        raise CheckpointError(f"checkpoint not found: {path}")
    try:
        with zipfile.ZipFile(path) as archive:
            payload = archive.read("archive/data.pkl")
            unpickler = _CheckpointUnpickler(io.BytesIO(payload), archive)
            obj = unpickler.load()
    except (zipfile.BadZipFile, KeyError, pickle.UnpicklingError) as exc:
        raise CheckpointError(f"cannot read checkpoint {path}: {exc}") from exc
    if not isinstance(obj, dict) or "state_dict" not in obj:
        raise CheckpointError(
            f"checkpoint {path} has no 'state_dict'; not a training checkpoint"
        )
    state = obj["state_dict"]
    tensors = {
        str(name): value
        for name, value in state.items()
        if isinstance(value, torch.Tensor)
    }
    if not tensors:
        raise CheckpointError(f"checkpoint {path} contains no tensors")
    return tensors


def checkpoint_metadata(checkpoint_path: Path | str) -> Dict[str, object]:
    """Epoch, global step and parameter count, for provenance records."""

    tensors = load_state_dict(checkpoint_path)
    return {
        "path": str(checkpoint_path),
        "tensor_count": len(tensors),
        "parameter_count": int(sum(t.numel() for t in tensors.values())),
    }


def ordered_by_prefix(
    tensors: Dict[str, torch.Tensor], prefix: str
) -> List[Tuple[str, torch.Tensor]]:
    """Tensors under ``prefix``, ordered by their numeric suffix when present."""

    selected = [
        (name, value)
        for name, value in tensors.items()
        if name.startswith(prefix)
    ]

    def _sort_key(item: Tuple[str, torch.Tensor]):
        tail = item[0][len(prefix) :]
        parts = []
        for chunk in tail.strip(".").split("."):
            parts.append((0, int(chunk)) if chunk.isdigit() else (1, chunk))
        return parts

    return sorted(selected, key=_sort_key)
