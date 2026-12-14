"""Discrete parameters of the parametric geometry generators.

Every parameter here is a small closed set or a bounded integer: the generators
never accept a continuous angle, a free-form point or an arbitrary polygon. That
is the whole point of the module. The decision layer chooses *among* a
geometry's declared instantiations, so the instantiation itself must be a
discrete, reproducible object -- otherwise "the model generated the geometry"
would mean "the model emitted coordinates", which is neither checkable nor
rebuildable.

Two properties are load-bearing:

* **the default value of every field reproduces the frozen kernel's candidate**.
  ``AreaGeometryParameters`` with ``start_side="low"``,
  ``travel_direction="forward"`` and ``strip_order="serpentine"`` is exactly
  ``utils.candidates.lawnmower_candidate``; the test suite asserts the
  polylines are identical point for point. This is the anchor that stops a
  parametric rewrite from silently changing the geometry the rest of the
  repository already reports.
* **every field is serialisable and restorable**. ``as_dict``/``from_dict``
  round-trip losslessly (tuples become lists and come back), which is what
  makes ``DecisionResult.generated_geometry_reference`` sufficient to rebuild
  a decision's geometry after the fact.

``sweep_axis_deg`` is the declared angle of one discrete axis candidate, and
``sweep_axis_key`` is that candidate's identity (``pca_long``, ``pca_short``,
``pca_long+30``, ...). Resolving by key recovers the PCA eigenvector *bit for
bit*; resolving by angle alone recovers it through ``cos``/``sin``, which agrees
to ~1e-16 and is therefore only used as a fallback. The key is what makes
"rebuild the same polylines" an exact statement rather than an approximate one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Tuple

#: Discrete value sets. A caller passing anything else is refused, never
#: coerced: a silently-corrected parameter would make the audit trail a lie.
AREA_START_SIDES = ("low", "high")
AREA_TRAVEL_DIRECTIONS = ("forward", "reverse")
AREA_STRIP_ORDERS = ("serpentine", "boustrophedon", "longest_first")
CONTOUR_ORIENTATIONS = ("as_found", "ccw", "cw")
CONTOUR_LOOP_ORDERS = ("largest_first", "smallest_first")
BRANCH_ORDER_DIRECTIONS = ("forward", "reverse")
BRANCH_START_ENDS = ("head", "tail")
DECOMPOSITION_MODES = ("whole", "split_by_constriction", "split_by_concavity")

#: Default discrete axis step. The task fixes it; a caller may narrow or widen
#: it, but the resulting candidate set is still enumerated and feasibility
#: tested, never interpolated.
DEFAULT_AXIS_STEP_DEG = 30.0


class ParametricGeometryError(ValueError):
    """A declared parameter set cannot be instantiated on this region.

    Raised instead of falling back to defaults: a decision that asked for a
    geometry and silently received a different one would be unauditable.
    """


@dataclass(frozen=True)
class ToolProfile:
    """The tool calibration one instantiation is generated against."""

    radius_px: float
    spacing_px: float
    turn_threshold_deg: float = 30.0

    def __post_init__(self) -> None:
        if not float(self.radius_px) > 0.0:
            raise ParametricGeometryError(
                f"tool radius must be positive, got {self.radius_px!r}"
            )
        if not float(self.spacing_px) > 0.0:
            raise ParametricGeometryError(
                f"tool spacing must be positive, got {self.spacing_px!r}"
            )

    @classmethod
    def from_dict(cls, payload) -> "ToolProfile":
        return cls(
            radius_px=float(payload["radius_px"]),
            spacing_px=float(payload["spacing_px"]),
            turn_threshold_deg=float(payload.get("turn_threshold_deg", 30.0)),
        )

    @classmethod
    def from_task_set(cls, task_set) -> "ToolProfile":
        """Read the calibration the contract already declares."""

        profile = dict(getattr(task_set, "tool_profile", {}) or {})
        diameter = float(profile.get("effective_coverage_diameter_px", 0.0))
        if not diameter:
            mm = float(profile.get("tool_effective_coverage_diameter_mm", 0.0))
            scale = float(profile.get("deployment_mm_per_px", 0.0))
            if mm and scale:
                diameter = mm / scale
        spacing = float(profile.get("route_spacing_px", 0.0))
        return cls(radius_px=diameter / 2.0, spacing_px=spacing)

    def as_dict(self) -> Dict[str, float]:
        return {
            "radius_px": float(self.radius_px),
            "spacing_px": float(self.spacing_px),
            "turn_threshold_deg": float(self.turn_threshold_deg),
        }


@dataclass(frozen=True)
class PlanKey:
    """Identity of the plan a geometry is instantiated into.

    ``origin_xy`` is the image-pixel position of the region mask's own crop, so
    the generated units globalise into the same frame as every other plan in a
    task set. ``(0, 0)`` means the mask is already in image coordinates.
    """

    target_id: str = "target"
    plan_id: str = ""
    alternative_group_id: Optional[str] = None
    origin_xy: Tuple[int, int] = (0, 0)
    execution_role: str = "required"

    def __post_init__(self) -> None:
        if not str(self.target_id):
            raise ParametricGeometryError("plan key target_id must be non-empty")
        if len(tuple(self.origin_xy)) != 2:
            raise ParametricGeometryError("origin_xy must have two components")

    def as_dict(self) -> Dict[str, Any]:
        return {
            "target_id": str(self.target_id),
            "plan_id": str(self.plan_id),
            "alternative_group_id": (
                None if self.alternative_group_id is None else str(self.alternative_group_id)
            ),
            "origin_xy": [int(self.origin_xy[0]), int(self.origin_xy[1])],
            "execution_role": str(self.execution_role),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PlanKey":
        origin = payload.get("origin_xy", (0, 0))
        group = payload.get("alternative_group_id")
        return cls(
            target_id=str(payload.get("target_id", "target")),
            plan_id=str(payload.get("plan_id", "")),
            alternative_group_id=None if group is None else str(group),
            origin_xy=(int(origin[0]), int(origin[1])),
            execution_role=str(payload.get("execution_role", "required")),
        )


def _check_choice(name: str, value: Any, allowed: Tuple[str, ...]) -> None:
    if value not in allowed:
        raise ParametricGeometryError(
            f"{name} must be one of {list(allowed)}, got {value!r}"
        )


@dataclass(frozen=True)
class AreaGeometryParameters:
    """How an area sweep is laid out over one region.

    ``sweep_axis_deg``
        Declared angle (degrees) of the strip direction. It is one of the
        discrete axis candidates enumerated by
        :func:`cleaning.primitives.parametric.discrete_axis_candidates`, which
        are the PCA long axis, the PCA short axis, and each of those rotated by
        ``±step_deg``. The generator never accepts an arbitrary angle: an angle
        that is not a candidate is an explicit error, and a candidate that
        cannot produce a single feasible strip is rejected by the caller's
        feasibility pass instead of being emitted as a plan with no motion.
    ``sweep_axis_key``
        Identity of the chosen candidate (``pca_long``, ``pca_short_neg30``,
        ...). Restoring by key recovers the eigenvector exactly; an empty key
        means "resolve by angle", which is a documented ~1e-16 approximation.
    ``start_side``
        Which side of the sweep axis the first strip starts on: ``low`` is the
        frozen kernel's behaviour, ``high`` walks the strips the other way.
    ``travel_direction``
        Direction of the *first* strip along the axis: ``forward`` runs from
        the axis-negative end, ``reverse`` from the positive end. The remaining
        strips follow ``strip_order``.
    ``strip_order``
        ``serpentine`` alternates each strip's direction (the kernel's
        U-turn-per-strip program); ``boustrophedon`` keeps every strip heading
        the same way, so the tool returns over already-cleaned ground between
        passes; ``longest_first`` visits strips by decreasing length, then
        alternates. All three produce genuinely different
        ``path_polylines`` -- different point order and different inter-pass
        transfers -- not a relabelling of the same path.
    """

    sweep_axis_deg: float
    start_side: str = "low"
    travel_direction: str = "forward"
    strip_order: str = "serpentine"
    sweep_axis_key: str = ""

    def __post_init__(self) -> None:
        _check_choice("start_side", self.start_side, AREA_START_SIDES)
        _check_choice("travel_direction", self.travel_direction, AREA_TRAVEL_DIRECTIONS)
        _check_choice("strip_order", self.strip_order, AREA_STRIP_ORDERS)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "kind": "area",
            "sweep_axis_deg": float(self.sweep_axis_deg),
            "sweep_axis_key": str(self.sweep_axis_key),
            "start_side": str(self.start_side),
            "travel_direction": str(self.travel_direction),
            "strip_order": str(self.strip_order),
        }


@dataclass(frozen=True)
class ContourGeometryParameters:
    """How a boundary-following plan is ordered.

    ``start_contour_index``
        Which loop runs first. The loops themselves are the kernel's own
        ``cv2.findContours`` set; only their execution order rotates, so the
        plan still follows every boundary it declares.
    ``orientation``
        ``as_found`` keeps OpenCV's winding (the kernel's behaviour); ``ccw``
        and ``cw`` force the loop's winding, defined by the sign of the
        shoelace area. Reversing a loop reverses its ``path_polylines`` and
        changes every connector into it.
    ``start_vertex_offset``
        Vertex index the loop starts on. Rotating the vertex sequence moves
        the entry pose, every point's position in the program and the
        connectors, while keeping the covered set identical.
    ``loop_order``
        ``largest_first`` is the kernel's order; ``smallest_first`` visits the
        smallest loop first.
    """

    start_contour_index: int = 0
    orientation: str = "as_found"
    start_vertex_offset: int = 0
    loop_order: str = "largest_first"

    def __post_init__(self) -> None:
        _check_choice("orientation", self.orientation, CONTOUR_ORIENTATIONS)
        _check_choice("loop_order", self.loop_order, CONTOUR_LOOP_ORDERS)
        if int(self.start_contour_index) < 0:
            raise ParametricGeometryError("start_contour_index must be non-negative")
        if int(self.start_vertex_offset) < 0:
            raise ParametricGeometryError("start_vertex_offset must be non-negative")

    def as_dict(self) -> Dict[str, Any]:
        return {
            "kind": "contour",
            "start_contour_index": int(self.start_contour_index),
            "orientation": str(self.orientation),
            "start_vertex_offset": int(self.start_vertex_offset),
            "loop_order": str(self.loop_order),
        }


@dataclass(frozen=True)
class BranchTraversalParameters:
    """How a skeleton traversal program is ordered.

    The skeleton walk itself belongs to the frozen kernel: re-deriving it here
    would be a second geometry implementation, which is exactly what the
    single-source rule forbids. What is parameterised is the *program* built on
    top of it: which branch runs first, in which order the branches run, and
    which end of each branch the tool enters from.
    """

    start_branch_index: int = 0
    order_direction: str = "forward"
    start_end: str = "head"

    def __post_init__(self) -> None:
        _check_choice("order_direction", self.order_direction, BRANCH_ORDER_DIRECTIONS)
        _check_choice("start_end", self.start_end, BRANCH_START_ENDS)
        if int(self.start_branch_index) < 0:
            raise ParametricGeometryError("start_branch_index must be non-negative")

    def as_dict(self) -> Dict[str, Any]:
        return {
            "kind": "branch",
            "start_branch_index": int(self.start_branch_index),
            "order_direction": str(self.order_direction),
            "start_end": str(self.start_end),
        }


@dataclass(frozen=True)
class DecompositionParameters:
    """How one region is organised into sub-regions before sweeping.

    ``mode``
        ``whole`` sweeps the region in one plan (the unchanged behaviour).
        ``split_by_constriction`` erodes the region at the tool radius, uses the
        surviving components as seeds and grows them back over the region, so a
        neck narrower than the tool separates two parts while every pixel is
        still assigned. ``split_by_concavity`` finds the largest connected
        piece of ``convex_hull - region`` and cuts the region through the
        innermost pixel of that concavity, perpendicular to the indentation.
    ``max_parts``
        Upper bound on parts. The smallest parts are merged into their nearest
        surviving neighbour (by centroid distance), never dropped: dropping one
        would lose dirt the partition promised to cover.
    ``min_part_area_px``
        Parts below this area are merged the same way. Defaults to the
        calibrated minimum executable area (the frozen 200 px), so a part that
        could not legally be a target never becomes one.
    """

    mode: str = "whole"
    max_parts: int = 4
    min_part_area_px: int = 200

    def __post_init__(self) -> None:
        _check_choice("mode", self.mode, DECOMPOSITION_MODES)
        if int(self.max_parts) < 1:
            raise ParametricGeometryError("max_parts must be at least 1")
        if int(self.min_part_area_px) < 0:
            raise ParametricGeometryError("min_part_area_px must be non-negative")

    @property
    def splits(self) -> bool:
        return self.mode != "whole"

    def as_dict(self) -> Dict[str, Any]:
        return {
            "kind": "decomposition",
            "mode": str(self.mode),
            "max_parts": int(self.max_parts),
            "min_part_area_px": int(self.min_part_area_px),
        }


@dataclass(frozen=True)
class MergeParameters:
    """Which targets one plan sweeps together.

    ``merge_group`` lists the ``target_id`` values that share the merged pass
    program. A merge is only produced when the targets' geometric gap is
    smaller than the tool diameter *and* (when an allowed region is supplied)
    every swept point stays inside it; otherwise the caller gets an explicit
    infeasibility reason, never a quietly narrower plan.
    """

    merge_group: Tuple[str, ...]

    def __post_init__(self) -> None:
        group = tuple(str(item) for item in self.merge_group)
        if len(group) < 2:
            raise ParametricGeometryError(
                "a merge group needs at least two target_id values"
            )
        if len(group) != len(set(group)):
            raise ParametricGeometryError("a merge group lists a target_id twice")
        object.__setattr__(self, "merge_group", group)

    def as_dict(self) -> Dict[str, Any]:
        return {"kind": "merge", "merge_group": list(self.merge_group)}


_KIND_TO_CLASS = {
    "area": AreaGeometryParameters,
    "contour": ContourGeometryParameters,
    "branch": BranchTraversalParameters,
    "decomposition": DecompositionParameters,
    "merge": MergeParameters,
}

_FIELD_NAMES = {
    "area": ("sweep_axis_deg", "start_side", "travel_direction", "strip_order", "sweep_axis_key"),
    "contour": ("start_contour_index", "orientation", "start_vertex_offset", "loop_order"),
    "branch": ("start_branch_index", "order_direction", "start_end"),
    "decomposition": ("mode", "max_parts", "min_part_area_px"),
    "merge": ("merge_group",),
}


def parameters_from_dict(payload: Mapping[str, Any]):
    """Restore any parameter record written by ``as_dict``.

    Unknown kinds are an error: a record this module cannot interpret must not
    be "restored" into something else, because the rebuilt geometry would then
    differ from the one the decision was priced on.
    """

    kind = str(payload.get("kind", ""))
    cls = _KIND_TO_CLASS.get(kind)
    if cls is None:
        raise ParametricGeometryError(
            f"unknown parametric geometry kind {kind!r}; expected one of "
            f"{sorted(_KIND_TO_CLASS)}"
        )
    values: Dict[str, Any] = {}
    for name in _FIELD_NAMES[kind]:
        if name not in payload:
            raise ParametricGeometryError(
                f"parametric geometry record {kind!r} lacks field {name!r}"
            )
        value = payload[name]
        if name == "merge_group":
            value = tuple(str(item) for item in value)
        values[name] = value
    return cls(**values)
