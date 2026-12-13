"""Read the pinned checkpoint's tensors without importing its training code.

A ``.ckpt`` is a zip archive holding a pickled object graph plus raw storage
blobs. This module rebuilds that graph with a *restricted* unpickler: only
containers, scalars and ``_rebuild_tensor_v2`` are resolved, every other class
becomes an inert placeholder. Nothing from ``rl4co``/``tensordict``/the retired
training project is imported, and a hostile checkpoint cannot turn "read
weights" into "run code".

Strictness, in order:

1. ``checkpoint_loader.load_checkpoint_metadata`` proves the file is the pinned
   one (existence, byte size, SHA-256, manifest cross-check);
2. the manifest's declared tensor count and parameter count must match what the
   archive actually holds;
3. every tensor is rebuilt from a storage blob with its stored size and stride
   validated against the blob's element count -- a corrupt stride cannot make
   ``as_strided`` read outside the buffer.

The result is a plain ``{name: Tensor}`` mapping. Weights are data here.
"""

from __future__ import annotations

import collections
import io
import pickle
import zipfile
from pathlib import Path
from typing import Dict

import torch

from .checkpoint_loader import CheckpointMetadata, load_checkpoint_metadata

#: Storage class names only label a dtype; the blob's dtype says how to read it.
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


class CheckpointWeightsError(RuntimeError):
    """Raised when the pinned checkpoint cannot be read as a tensor mapping."""


class _Inert:
    """Placeholder for a class referenced by the pickle; stores state only."""

    def __init__(self, *args, **kwargs) -> None:
        self._args = args
        self._kwargs = kwargs

    def __setstate__(self, state) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)


def _rebuild_tensor_v2(storage, offset, size, stride, *args, **kwargs):
    """Rebuild one tensor, validating that size/stride stay inside the blob."""

    shape = tuple(int(value) for value in size)
    steps = tuple(int(value) for value in stride)
    if len(shape) != len(steps):
        raise CheckpointWeightsError(
            f"tensor shape {shape} and stride {steps} have different ranks"
        )
    numel = 1
    for extent in shape:
        numel *= max(0, extent)
    if numel == 0:
        return torch.as_strided(storage, shape, steps, int(offset))
    reach = int(offset) + sum((extent - 1) * step for extent, step in zip(shape, steps))
    if reach >= int(storage.numel()):
        raise CheckpointWeightsError(
            f"tensor of shape {shape} stride {steps} offset {offset} reaches element "
            f"{reach} but its storage holds only {int(storage.numel())}"
        )
    return torch.as_strided(storage, shape, steps, int(offset))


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
            # Storage types are dtype labels in a persistent id, never code.
            return name
        if module == "collections" and name in _SAFE_COLLECTIONS:
            return _SAFE_COLLECTIONS[name]
        if module in ("builtins", "__builtin__") and name in _SAFE_BUILTINS:
            return _SAFE_BUILTINS[name]
        key = module + "." + name
        if key not in self._classes:
            self._classes[key] = type(name or "Inert", (_Inert,), {})
        return self._classes[key]

    def persistent_load(self, pid):
        # ``(kind, storage_type, key, location, numel)`` as written by torch.save.
        _, storage_type, key, _, numel = pid
        key = str(key)
        if key in self._storages:
            return self._storages[key]
        try:
            raw = self._archive.read(f"archive/data/{key}")
        except KeyError as exc:
            raise CheckpointWeightsError(
                f"checkpoint archive is missing storage blob {key!r}"
            ) from exc
        dtype = _STORAGE_DTYPES.get(str(storage_type), torch.float32)
        element_size = torch.tensor([], dtype=dtype).element_size()
        if int(numel) * element_size > len(raw):
            raise CheckpointWeightsError(
                f"storage {key} declares {numel} elements of {dtype} but the archive "
                f"holds only {len(raw)} bytes"
            )
        tensor = torch.frombuffer(bytearray(raw), dtype=dtype).clone()
        self._storages[key] = tensor
        return tensor


def read_state_dict(path) -> Dict[str, torch.Tensor]:
    """Read ``path`` into a plain ``{tensor_name: tensor}`` mapping."""

    checkpoint = Path(path)
    if not checkpoint.is_file():
        raise CheckpointWeightsError(f"checkpoint not found: {checkpoint}")
    try:
        with zipfile.ZipFile(checkpoint) as archive:
            payload = archive.read("archive/data.pkl")
            unpickler = _CheckpointUnpickler(io.BytesIO(payload), archive)
            obj = unpickler.load()
    except (zipfile.BadZipFile, KeyError, pickle.UnpicklingError) as exc:
        raise CheckpointWeightsError(f"cannot read checkpoint {checkpoint}: {exc}") from exc
    if not isinstance(obj, dict) or "state_dict" not in obj:
        raise CheckpointWeightsError(f"checkpoint {checkpoint} has no 'state_dict'")
    tensors = {
        str(name): value
        for name, value in obj["state_dict"].items()
        if isinstance(value, torch.Tensor)
    }
    if not tensors:
        raise CheckpointWeightsError(f"checkpoint {checkpoint} contains no tensors")
    return tensors


def load_verified_tensors(root=None):
    """Verify, then read, the pinned checkpoint. Returns ``(tensors, metadata)``.

    Both the tensor count and the parameter count are cross-checked against the
    manifest, so "the file is intact" and "the mapping is complete" are separate
    facts, each proven.
    """

    metadata: CheckpointMetadata = load_checkpoint_metadata(root)
    tensors = read_state_dict(metadata.path)
    declared_tensors = metadata.manifest.get("tensors")
    if declared_tensors is not None and int(declared_tensors) != len(tensors):
        raise CheckpointWeightsError(
            f"checkpoint holds {len(tensors)} tensors but the manifest declares "
            f"{int(declared_tensors)}"
        )
    declared_params = metadata.manifest.get("parameters")
    parameter_count = int(sum(value.numel() for value in tensors.values()))
    if declared_params is not None and int(declared_params) != parameter_count:
        raise CheckpointWeightsError(
            f"checkpoint holds {parameter_count} parameters but the manifest declares "
            f"{int(declared_params)}"
        )
    return tensors, metadata
