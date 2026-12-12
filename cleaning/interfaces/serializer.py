"""JSON metadata + NPZ array encoding for CandidateTaskSet.

The JSON file is the human-readable contract: identifiers, scalars, poses,
descriptors, and a relative path to the geometry archive. The NPZ file holds
every dense array (masks and point sequences) so the geometry is exact and
the JSON stays small.

Which field carries array geometry is declared once here, in
``_POINT_FIELDS`` / ``_ARRAY_FIELDS``, instead of being guessed from the key
name at encode time. A field that is not declared stays JSON and therefore
must be a plain scalar/list structure.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from typing import Any, Dict, List, Mapping

import numpy as np

# Ordered point sequences: encoded as one float array per polyline and read
# back as nested lists, so callers see the same Python structure they wrote.
_POINT_FIELDS = frozenset(
    {
        "path_polylines",
        "anchor_points",
        "boundary",
        "contours",
        "center",
        "start_point",
    }
)

# Dense boolean/float arrays: encoded as ndarrays and read back as ndarrays.
_ARRAY_FIELDS = frozenset({"mask"})


def _array_reference(arrays: Dict[str, np.ndarray], key: str, value: np.ndarray, kind: str) -> dict:
    unique = key or "array"
    suffix = 1
    while unique in arrays:
        unique = f"{key}_{suffix}"
        suffix += 1
    arrays[unique] = np.asarray(value)
    return {"__npz_array__": unique, "__array_kind__": kind}


def _encode(value: Any, arrays: Dict[str, np.ndarray], path: str, field: str = "") -> Any:
    if isinstance(value, np.ndarray):
        kind = "points" if field in _POINT_FIELDS else "array"
        return _array_reference(arrays, path, value, kind)
    if is_dataclass(value) and not isinstance(value, type):
        return {
            str(key): _encode(item, arrays, f"{path}_{key}", str(key))
            for key, item in asdict(value).items()
        }
    if isinstance(value, Mapping):
        return {
            str(key): _encode(item, arrays, f"{path}_{key}", str(key))
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        if field in _POINT_FIELDS and value and _is_point_sequence(value):
            kind = "points"
            return _array_reference(arrays, path, np.asarray(value), kind)
        return [
            _encode(item, arrays, f"{path}_{index}", field)
            for index, item in enumerate(value)
        ]
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"unsupported CandidateTaskSet value {type(value).__name__} at {path}")


def _is_point_sequence(value) -> bool:
    """``[[x, y], ...]`` (a polyline) rather than a list of polylines."""

    first = value[0]
    return (
        isinstance(first, (list, tuple))
        and len(first) == 2
        and all(isinstance(component, (int, float, np.number)) for component in first)
    )


def _decode(value: Any, arrays) -> Any:
    if isinstance(value, Mapping):
        if "__npz_array__" in value:
            name = value["__npz_array__"]
            if name not in arrays:
                raise ValueError(f"NPZ geometry array {name!r} is missing")
            array = np.asarray(arrays[name])
            if value.get("__array_kind__") == "points":
                return array.tolist()
            return np.array(array, copy=True)
        return {str(key): _decode(item, arrays) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode(item, arrays) for item in value]
    return value


def task_payload(task_set) -> dict:
    """JSON-ready payload, filling ``arrays`` with every dense array."""

    arrays: Dict[str, np.ndarray] = {}
    return _encode(task_set, arrays, "task"), arrays


def candidate_task_set_from_payload(payload: dict, arrays=None):
    """Rebuild the full contract (targets -> plans -> units) from its payload."""

    from ..contracts.candidate_task_set import CandidateTaskSet, CoverageConstraint
    from ..contracts.cleaning_task import CleaningTaskRegion
    from ..contracts.geometry_validity import GeometryValidity
    from ..contracts.motion_plan import MotionPlan
    from ..contracts.motion_unit import MotionUnit, Pose

    data = _decode(payload, arrays or {})

    def pose(value):
        return Pose(**value) if value else None

    def validity(value):
        value = value or {}
        return GeometryValidity(
            valid=bool(value.get("valid", True)), reasons=list(value.get("reasons", []))
        )

    targets: List[CleaningTaskRegion] = []
    for target in data["targets"]:
        plans: List[MotionPlan] = []
        for plan in target.get("motion_plans", []):
            units = []
            for unit in plan.get("motion_units", []):
                unit["entry_pose"] = pose(unit.get("entry_pose"))
                unit["exit_pose"] = pose(unit.get("exit_pose"))
                unit["geometry_validity"] = validity(unit.get("geometry_validity"))
                units.append(MotionUnit(**unit))
            plans.append(
                MotionPlan(
                    plan_id=plan["plan_id"],
                    target_id=plan["target_id"],
                    primitive_type=plan["primitive_type"],
                    motion_units=units,
                    execution_role=plan.get("execution_role", "alternative"),
                    alternative_group_id=plan.get("alternative_group_id"),
                    coverage_geometry=plan.get("coverage_geometry"),
                    geometry_validity=validity(plan.get("geometry_validity")),
                    raw_descriptors=plan.get("raw_descriptors", {}),
                )
            )
        targets.append(
            CleaningTaskRegion(
                target_id=target["target_id"],
                region_geometry=target["region_geometry"],
                topology_features=target.get("topology_features", {}),
                coverage_requirement=target.get("coverage_requirement", {}),
                motion_plans=plans,
            )
        )
    constraints = [CoverageConstraint(**item) for item in data.get("coverage_constraints", [])]
    return CandidateTaskSet(
        schema_version=data["schema_version"],
        task_id=data["task_id"],
        coordinate_frame=data["coordinate_frame"],
        coordinate_unit=data.get("coordinate_unit", "px"),
        tool_profile=data.get("tool_profile", {}),
        targets=targets,
        coverage_constraints=constraints,
        metadata=data.get("metadata", {}),
    )
