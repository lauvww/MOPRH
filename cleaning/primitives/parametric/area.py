"""Parametric area-sweep geometry: discrete axes, layouts and start sides.

The frozen kernel's ``lawnmower_candidate`` is one *deterministic* member of a
family: PCA long axis, start on the axis-low side, first strip forward,
serpentine alternation. This module exposes the family, and its first duty is
that the kernel's member is reproducible bit for bit from the parameter record
(``AreaGeometryParameters(sweep_axis_key="pca_long")`` with default fields).

What varies, and why it is real variation rather than relabelling:

* **axis** -- which direction the strips run. The candidates are the PCA long
  axis, the PCA short axis, and each of those rotated by ``±step``; every one is
  *measured* on the eroded workspace with ``_longest_inside_run`` before it is
  offered, so an axis that cannot produce a single strip is never emitted.
* **start_side** -- which side of the normal the strips start from. Reversing
  the tiling reverses the whole program and changes every transfer.
* **travel_direction** -- which way the *first* strip runs. It flips the
  serpentine parity, so pass 0 runs the other way and every connector moves.
* **strip_order** -- ``serpentine`` (alternating, the kernel), ``boustrophedon``
  (every strip the same absolute heading, so each transfer doubles back over
  cleaned ground) and ``longest_first`` (strips by decreasing length, then
  alternating).

All accounting -- footprint, coverage, sweep/transfer lengths, turns,
engagements -- comes from ``utils.candidates._candidate_from_path``, i.e. the
one implementation that already turns a polyline program into a candidate.
Nothing here recomputes coverage.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from utils.candidates import (
    TrajectoryCandidate,
    _candidate_from_path,
    _dominant_axes,
    _extent_along,
    _longest_inside_run,
    _resample,
    _workspace_boundary,
    center_workspace_mask,
)
from utils.primitives import AREA_SWEEP, LAWNMOWER

from .parameters import (
    DEFAULT_AXIS_STEP_DEG,
    AreaGeometryParameters,
    ParametricGeometryError,
    ToolProfile,
)

#: Identity keys of the discrete axis candidates, in a stable enumeration order.
AXIS_KEYS = (
    "pca_long",
    "pca_long_pos{step}",
    "pca_long_neg{step}",
    "pca_short",
    "pca_short_pos{step}",
    "pca_short_neg{step}",
)


@dataclass(frozen=True)
class AxisCandidate:
    """One discrete sweep axis, already measured on a specific workspace."""

    key: str
    angle_deg: float
    axis: Tuple[float, float]
    feasible: bool
    strip_count: int
    reason: str = ""

    def as_dict(self) -> Dict[str, object]:
        return {
            "key": self.key,
            "angle_deg": float(self.angle_deg),
            "axis": [float(self.axis[0]), float(self.axis[1])],
            "feasible": bool(self.feasible),
            "strip_count": int(self.strip_count),
            "reason": self.reason,
        }


def _normalise_degrees(value: float) -> float:
    """Fold an axis angle into ``[0, 180)``; an axis has no direction."""

    return float(value) % 180.0


def _axis_from_degrees(angle_deg: float) -> Tuple[float, float]:
    radians = math.radians(float(angle_deg))
    return (math.cos(radians), math.sin(radians))


def _workspace(region_mask: np.ndarray, tool_profile: ToolProfile) -> np.ndarray:
    """Tool-centered workspace, cached by mask content and calibration.

    Deterministic geometry only: the same mask and tool profile always yield
    the same eroded workspace.  The cache is read-only and bounded.
    """

    return _workspace_cached(
        np.ascontiguousarray(np.asarray(region_mask, dtype=bool)),
        round(float(tool_profile.radius_px), 9),
    )


def _mask_digest(mask: np.ndarray, radius_px: float) -> str:
    digest = hashlib.blake2b(digest_size=8)
    digest.update(str(tuple(mask.shape)).encode("ascii"))
    digest.update(f"{float(radius_px):.9f}".encode("ascii"))
    digest.update(np.ascontiguousarray(mask, dtype=np.uint8).tobytes())
    return digest.hexdigest()


_WORKSPACE_CACHE: Dict[str, np.ndarray] = {}


def _workspace_cached(region_mask: np.ndarray, radius_px: float) -> np.ndarray:
    key = _mask_digest(region_mask, radius_px)
    cached = _WORKSPACE_CACHE.get(key)
    if cached is not None:
        return cached
    value = center_workspace_mask(region_mask, float(radius_px))
    if len(_WORKSPACE_CACHE) >= 8:
        _WORKSPACE_CACHE.pop(next(iter(_WORKSPACE_CACHE)))
    _WORKSPACE_CACHE[key] = value
    return value


def _strip_runs(
    region_mask: np.ndarray,
    tool_profile: ToolProfile,
    axis: Sequence[float],
    *,
    workspace: Optional[np.ndarray] = None,
) -> Tuple[List[List[List[int]]], Dict[str, object]]:
    """The strips for one axis, in axis-low to axis-high order.

    This is the kernel's own strip construction -- equal bands tiling the
    projected extent, one ``_longest_inside_run`` per band center -- with the
    axis passed in instead of read from PCA.
    """

    if workspace is None:
        workspace = _workspace(region_mask, tool_profile)
    if not workspace.any():
        return [], {}
    ys, xs = np.nonzero(workspace)
    center, _, _ = _dominant_axes(workspace)
    normal = (-float(axis[1]), float(axis[0]))
    long_low, long_high = _extent_along(xs, ys, (float(axis[0]), float(axis[1])))
    short_low, short_high = _extent_along(xs, ys, normal)
    span_long = long_high - long_low
    span_short = short_high - short_low
    if span_short <= 0.0 or span_long <= 0.0:
        return [], {}
    spacing = max(1.0, float(tool_profile.spacing_px))
    strip_count = max(1, int(math.ceil(span_short / spacing)))
    band = span_short / strip_count
    center_v = float(center[0] * normal[0] + center[1] * normal[1])
    margin = span_long / 2.0 + float(tool_profile.radius_px)
    strips: List[List[List[int]]] = []
    for index in range(strip_count):
        offset = short_low + band * (index + 0.5) - center_v
        run = _longest_inside_run(workspace, center, (float(axis[0]), float(axis[1])), offset, margin)
        if len(run) >= 2:
            strips.append(run)
    return strips, {
        "strip_count": int(strip_count),
        "band": float(band),
        "span_long": float(span_long),
        "span_short": float(span_short),
        "workspace_center": [float(center[0]), float(center[1])],
    }


def axis_table(workspace: np.ndarray, step_deg: float = DEFAULT_AXIS_STEP_DEG) -> List[tuple]:
    """The six discrete axes, from ONE construction, in stable order.

    ``(key, angle_deg, axis)`` triples. The two principal axes are the PCA
    eigenvectors themselves -- returned as vectors, never re-derived from their
    angle -- while the four rotated axes are built from an angle. This is the only
    place the six axes are constructed, so enumeration and re-resolution cannot
    disagree: a key always maps back to the very vector it was enumerated with,
    which is what makes "rebuild the same polylines" exact instead of approximate.

    An earlier version resolved rotated keys by returning the *base* eigenvector,
    which silently collapsed six axes onto two programs. The single-construction
    rule exists to make that class of bug impossible rather than merely fixed.
    """

    _, long_axis, short_axis = _dominant_axes(workspace)
    base_long = _normalise_degrees(math.degrees(math.atan2(long_axis[1], long_axis[0])))
    base_short = _normalise_degrees(math.degrees(math.atan2(short_axis[1], short_axis[0])))
    step = float(step_deg)
    label = int(step) if float(step).is_integer() else step
    return [
        ("pca_long", base_long, (float(long_axis[0]), float(long_axis[1]))),
        (
            f"pca_long_pos{label}",
            _normalise_degrees(base_long + step),
            _axis_from_degrees(_normalise_degrees(base_long + step)),
        ),
        (
            f"pca_long_neg{label}",
            _normalise_degrees(base_long - step),
            _axis_from_degrees(_normalise_degrees(base_long - step)),
        ),
        ("pca_short", base_short, (float(short_axis[0]), float(short_axis[1]))),
        (
            f"pca_short_pos{label}",
            _normalise_degrees(base_short + step),
            _axis_from_degrees(_normalise_degrees(base_short + step)),
        ),
        (
            f"pca_short_neg{label}",
            _normalise_degrees(base_short - step),
            _axis_from_degrees(_normalise_degrees(base_short - step)),
        ),
    ]


def _angle_gap_deg(first: float, second: float) -> float:
    """Smallest difference between two *axis* angles, in degrees.

    An axis has no direction, so 0 and 180 describe the same axis and the gap must
    be folded into ``[0, 90]``. Without the fold, a shape whose PCA long axis lands
    exactly on the negative x direction (180 deg) would report its own recorded key
    as a mismatch.
    """

    difference = abs(float(first) - float(second)) % 180.0
    return min(difference, 180.0 - difference)


def discrete_axis_candidates(
    region_mask: np.ndarray,
    tool_profile: ToolProfile,
    *,
    step_deg: float = DEFAULT_AXIS_STEP_DEG,
) -> List[AxisCandidate]:
    """Every discrete sweep axis, each measured for feasibility on this mask.

    The order is stable (long, long+step, long-step, short, short+step,
    short-step) so an index into this list is a reproducible action.
    """

    workspace = _workspace(region_mask, tool_profile)
    if not np.asarray(region_mask, dtype=bool).any() or not workspace.any():
        return []
    candidates: List[AxisCandidate] = []
    for key, angle, axis in axis_table(workspace, step_deg):
        strips, _info = _strip_runs(region_mask, tool_profile, axis)
        candidates.append(
            AxisCandidate(
                key=key,
                angle_deg=float(angle),
                axis=axis,
                feasible=bool(strips),
                strip_count=len(strips),
                reason="" if strips else "no strip of at least two points inside the workspace",
            )
        )
    return candidates


def _resolve_axis(
    region_mask: np.ndarray,
    params: AreaGeometryParameters,
    tool_profile: ToolProfile,
) -> Tuple[Tuple[float, float], str]:
    """Turn a parameter record into the exact axis vector it names.

    Resolution goes through :func:`axis_table`, the same construction the
    enumeration used, so a recorded key recovers the identical vector. An
    angle-only record (no key) is the documented fallback.
    """

    workspace = _workspace(region_mask, tool_profile)
    key = str(params.sweep_axis_key)
    if key:
        if not workspace.any():
            raise ParametricGeometryError(
                f"sweep_axis_key {key!r} cannot be resolved: the tool-centered "
                "workspace is empty"
            )
        for name, angle, axis in axis_table(workspace):
            if name == key:
                # An axis has no direction, so the comparison is on the *axis*
                # angle: 0 deg and 180 deg are the same axis and must not be
                # reported as a mismatch.
                if _angle_gap_deg(angle, params.sweep_axis_deg) > 1e-6:
                    raise ParametricGeometryError(
                        f"sweep_axis_key {key!r} names angle {angle:.6f} deg but the "
                        f"record declares {params.sweep_axis_deg:.6f} deg; the two must "
                        "describe the same axis"
                    )
                return axis, key
        raise ParametricGeometryError(
            f"unknown sweep_axis_key {key!r}; expected one of "
            f"{[name for name, _angle, _axis in axis_table(workspace)]}"
        )
    return _axis_from_degrees(params.sweep_axis_deg), ""


def resolve_layout_for_region(
    params: AreaGeometryParameters,
    region_mask: np.ndarray,
    tool_profile: ToolProfile,
    *,
    step_deg: float = DEFAULT_AXIS_STEP_DEG,
) -> AreaGeometryParameters:
    """Re-resolve an area record's *axis* for a different region.

    A `sweep_axis_key` is a fact about one region: "the PCA long axis of *that*
    mask" points somewhere else in a merged region or in a sub-region of a
    decomposition. Applying the record unchanged would either be rejected (the
    angle no longer matches) or, worse, sweep a part across its short direction.

    What carries across regions is the *layout intent* -- which family and rotation
    the axis was chosen from, plus the start side, travel direction and strip
    order. This function keeps the intent and re-derives the angle, which is what
    "sweep each part along its own long axis, starting low, serpentine" means.
    """

    label = int(DEFAULT_AXIS_STEP_DEG) if float(DEFAULT_AXIS_STEP_DEG).is_integer() else DEFAULT_AXIS_STEP_DEG
    key = str(params.sweep_axis_key)
    family = "pca_long"
    rotation = 0.0
    if key:
        if key in ("pca_long", "pca_short"):
            family = key
        else:
            for base in ("pca_long", "pca_short"):
                for sign, label_sign in (("pos", 1.0), ("neg", -1.0)):
                    prefix = f"{base}_{sign}"
                    if key.startswith(prefix):
                        tail = key[len(prefix) :]
                        try:
                            rotation = label_sign * float(tail)
                        except ValueError:
                            continue
                        family = base
                        break
                if family == base and rotation != 0.0:
                    break
    workspace = _workspace(region_mask, tool_profile)
    if not workspace.any():
        raise ParametricGeometryError(
            "cannot re-resolve a sweep axis: the tool-centered workspace is empty"
        )
    table = {name: (angle, axis) for name, angle, axis in axis_table(workspace, step_deg)}
    wanted = family
    if rotation:
        wanted = f"{family}_{'pos' if rotation > 0 else 'neg'}{int(abs(rotation))}"
    if wanted not in table:
        # A rotation off the declared grid is still a legitimate intent; build it
        # from the family's base angle instead of refusing a valid request.
        base_angle, _base_axis = table[family]
        angle = _normalise_degrees(base_angle + rotation)
        return AreaGeometryParameters(
            sweep_axis_deg=float(angle),
            start_side=params.start_side,
            travel_direction=params.travel_direction,
            strip_order=params.strip_order,
            sweep_axis_key="",
        )
    angle, _axis = table[wanted]
    return AreaGeometryParameters(
        sweep_axis_deg=float(angle),
        start_side=params.start_side,
        travel_direction=params.travel_direction,
        strip_order=params.strip_order,
        sweep_axis_key=str(wanted),
    )


def _ordered_strips(
    strips: Sequence[Sequence[Sequence[int]]],
    params: AreaGeometryParameters,
) -> List[List[List[int]]]:
    """Apply start_side, strip_order and travel_direction to the strip list."""

    ordered = [list(strip) for strip in strips]
    if params.start_side == "high":
        ordered = list(reversed(ordered))
    if params.strip_order == "longest_first":
        # Stable: equal-length strips keep their along-axis order.
        ordered = sorted(ordered, key=lambda strip: -len(strip))
    flip = params.travel_direction == "reverse"
    program: List[List[List[int]]] = []
    for index, strip in enumerate(ordered):
        if params.strip_order == "boustrophedon":
            reverse = flip
        else:
            reverse = (index % 2 == 1) != flip
        points = list(reversed(strip)) if reverse else strip
        if program:
            program.append([program[-1][-1], points[0]])
        program.append(points)
    return program


def instantiate_area_plan(
    region_mask: np.ndarray,
    params: AreaGeometryParameters,
    tool_profile: ToolProfile,
) -> TrajectoryCandidate:
    """One area-sweep candidate for one declared parameter record.

    Raises :class:`ParametricGeometryError` when the mask or the parameters
    cannot produce a program: the caller asked for *this* geometry and must
    never silently receive a different one.
    """

    region = np.asarray(region_mask, dtype=bool)
    if not region.any():
        raise ParametricGeometryError("area sweep needs a non-empty region mask")
    workspace = _workspace(region, tool_profile)
    if not workspace.any():
        raise ParametricGeometryError(
            "the tool-centered workspace is empty: the region is narrower than the tool"
        )
    axis, _key = _resolve_axis(region, params, tool_profile)
    strips, info = _strip_runs(region, tool_profile, axis)
    if not strips:
        raise ParametricGeometryError(
            "no strip of at least two points fits this axis; the axis candidate is infeasible"
        )
    program = _ordered_strips(strips, params)
    resampled = [
        _resample(polyline, max(1.0, float(tool_profile.spacing_px) / 2.0))
        for polyline in program
    ]
    if not resampled:
        raise ParametricGeometryError("the strip program came out empty")
    primitive = {
        "primitive_type": AREA_SWEEP,
        "pattern": LAWNMOWER,
        "execution_mode": "continuous",
        "boundary": _workspace_boundary(workspace),
        "strips": [
            {
                "start": [int(strip[0][0]), int(strip[0][1])],
                "end": [int(strip[-1][0]), int(strip[-1][1])],
            }
            for strip in strips
        ],
        "strip_spacing_px": float(tool_profile.spacing_px),
        "strip_spacing_actual_px": float(info["band"]),
        "tool_radius": float(tool_profile.radius_px),
        "sweep_axis": [float(axis[0]), float(axis[1])],
    }
    candidate = _candidate_from_path(
        region,
        candidate_type=AREA_SWEEP,
        pattern=LAWNMOWER,
        # The kernel anchors the program on the first (axis-low) strip start,
        # before any serpentine reordering; keeping that rule here is what lets
        # the default parameters reproduce the kernel candidate exactly.
        anchor_points=[strips[0][0]],
        path_polylines=resampled,
        primitive=primitive,
        radius_px=float(tool_profile.radius_px),
        spacing_px=float(tool_profile.spacing_px),
    )
    if candidate is None:
        raise ParametricGeometryError(
            "the strip program produced no coverage; refusing to emit an empty plan"
        )
    return candidate


def default_area_parameters(
    region_mask: np.ndarray, tool_profile: ToolProfile
) -> AreaGeometryParameters:
    """The kernel's own member of the family, named explicitly.

    ``sweep_axis_key="pca_long"`` with the default sides and order is exactly
    ``utils.candidates.lawnmower_candidate``; the generator test asserts the
    polylines are identical point for point.
    """

    candidates = discrete_axis_candidates(region_mask, tool_profile)
    match = next((item for item in candidates if item.key == "pca_long"), None)
    angle = 0.0 if match is None else match.angle_deg
    return AreaGeometryParameters(
        sweep_axis_deg=float(angle),
        start_side="low",
        travel_direction="forward",
        strip_order="serpentine",
        sweep_axis_key="pca_long",
    )


def axis_strips(
    region_mask: np.ndarray,
    tool_profile: ToolProfile,
    *,
    step_deg: float = DEFAULT_AXIS_STEP_DEG,
) -> List[Tuple[str, float, Tuple[float, float], List[List[List[int]]], str]]:
    """Every discrete axis with its strips, computed from ONE workspace.

    Returns ``(key, angle_deg, axis, strips, reason)`` in the stable axis order.
    """

    workspace = _workspace(region_mask, tool_profile)
    if not workspace.any():
        return []
    rows = []
    for key, angle, axis in axis_table(workspace, step_deg):
        strips, _info = _strip_runs(
            region_mask, tool_profile, axis, workspace=workspace
        )
        rows.append(
            (
                str(key),
                float(angle),
                (float(axis[0]), float(axis[1])),
                strips,
                "" if strips else "no strip of at least two points inside the workspace",
            )
        )
    return rows


def _program_signature(program: Sequence[Sequence[Sequence[int]]]) -> tuple:
    return tuple(
        (int(line[0][0]), int(line[0][1]), int(line[-1][0]), int(line[-1][1]), len(line))
        for line in program
        if line
    )


def area_parameter_records(
    region_mask: np.ndarray,
    tool_profile: ToolProfile,
    *,
    step_deg: float = DEFAULT_AXIS_STEP_DEG,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Feasible area parameter records plus refused axis measurements.

    Layout variants (start side, strip order) are only kept when the resulting
    strip program really differs from the default one; a single-strip region
    therefore offers exactly one record per feasible axis.  ``travel_direction``
    is fixed to ``forward``: the direction of every resulting unit is chosen by
    the ``SELECT_NEXT_UNIT`` action, so the parameter record does not duplicate
    that physical choice.
    """

    records: List[Dict[str, object]] = []
    refused: List[Dict[str, object]] = []
    seen = set()
    rows = axis_strips(region_mask, tool_profile, step_deg=step_deg)
    for key, angle, _axis, strips, reason in rows:
        if not strips:
            refused.append(
                {
                    "family": "area",
                    "parameters": {
                        "kind": "area",
                        "sweep_axis_deg": float(angle),
                        "sweep_axis_key": key,
                        "start_side": "low",
                        "travel_direction": "forward",
                        "strip_order": "serpentine",
                    },
                    "reason": reason,
                }
            )
            continue
        layouts = (
            [("low", "serpentine")]
            if len(strips) == 1
            else [
                (start_side, strip_order)
                for start_side in ("low", "high")
                for strip_order in ("serpentine", "boustrophedon", "longest_first")
            ]
        )
        for start_side, strip_order in layouts:
            params = AreaGeometryParameters(
                sweep_axis_deg=float(angle),
                sweep_axis_key=key,
                start_side=start_side,
                travel_direction="forward",
                strip_order=strip_order,
            )
            program = _ordered_strips(strips, params)
            signature = (key, _program_signature(program))
            if signature in seen:
                continue
            seen.add(signature)
            records.append(params.as_dict())
    return records, refused
