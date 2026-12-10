"""Common evaluator for every cleaning trajectory (research plan 2.1 / 6.3 / 8.1).

Every method -- each PRISM arm and every external baseline (BCD, Krupke,
full-surface) -- is scored here, on the same footing, under the same frozen
execution cost model. The evaluator is a pure function: it reads the routes
and masks it is handed, computes numbers and returns them. It never opens a
file and never writes one. Reference geometry (the allowed cleaning region
Omega or a human GT mask) is loaded by the caller and passed in, because the
planning path must never see it.

The measures reported, and the questions they answer:

* ``coverage`` -- tool footprint INTERSECTED WITH THE INPUT MASK, over the
  mask's own area. Recomputed exactly as ``runtime.runner`` recomputes it
  for ``per_image.csv``: the same footprint geometry (a union of
  ``utils.workspace.local_tool_coverage`` disks over the routes'
  ``planned_sweep_segments``), the same accounting segments, the same tool
  radius, the same ``covered / max(1, dirt)`` ratio. It is deliberately NOT
  the planner's self-reported per-route coverage: the physical footprint
  also sweeps neighbouring dirt, so this number is >= the planner's, and the
  two answer different questions. The runner rounds when it records; this
  function returns the unrounded ratio, rounding being a recording concern.
* ``reference_coverage`` / ``spill_pixels`` / ``spill_ratio`` -- the same
  footprint against an optional reference mask (plan 6.3). Spill is
  footprint area outside the reference; without a reference it is undefined
  and reported as ``None`` rather than guessed.
* ``predicted_execution_time_s`` -- priced by the frozen execution cost
  model (``system.cost.ExecutionCostModel``) taken from the same resolved
  settings the planner used, or from an explicitly passed instance. Never a
  method's internal cost function, and never re-declared here.

Degenerate inputs are reported, not judged: an empty route list or an empty
mask yields zeros for ratios with a zero denominator (the runner's
``max(1, dirt)`` guard) while the motion metrics still describe what the
routes did -- a clean scene's wasted motion is data, not an error. A
non-2D mask or a reference of a different shape is a broken input and
raises, per the repo's error-not-verdict discipline.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from PRISM.utils.workspace import local_tool_coverage

from .expand import expand_route


def _as_binary_mask(mask, name: str) -> np.ndarray:
    """Coerce a bool / 0-255 / 0-1 mask to a 2D boolean array."""

    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2D mask, got shape {array.shape}")
    return array > 0


def _segment_points(segment) -> List:
    """Accounting points of one planned sweep segment.

    Route-level ``planned_sweep_segments`` entries are dicts carrying
    ``action_points_xy`` -- the same accounting geometry the planner costed;
    bare point lists are accepted too so external adapters can emit either
    shape (mirrors ``PRISM.system.expand``).
    """

    if isinstance(segment, dict):
        return list(segment.get("action_points_xy") or [])
    return list(segment or [])


def _footprint_mask(shape, segments, radius_px: float) -> np.ndarray:
    """Union of the tool footprints of one route's accounting segments.

    Same-source twin of ``runtime.runner._sweep_mask``: the ``system`` layer
    may not import ``runtime`` (the dependency runs one way only), so the
    footprint geometry is restated here with the identical call into
    ``utils.workspace.local_tool_coverage`` and the identical bbox guard.
    There is deliberately ONE footprint geometry in PRISM; this function and
    the runner's private copy must stay in lockstep, and the golden-mask
    cross-check test pins them together numerically.
    """

    covered = np.zeros(shape, dtype=bool)
    for segment in segments:
        points = _segment_points(segment)
        if not points:
            continue
        bounds, footprint = local_tool_coverage(shape, points, radius_px)
        x1, x2, y1, y2 = bounds
        if x2 <= x1 or y2 <= y1:
            continue
        covered[y1:y2, x1:x2] |= footprint
    return covered


def _route_action_point_count(route) -> int:
    """Encoded action points of one route (a representation-scale metric).

    PRISM routes carry the planner's ``points`` list -- the runner's
    accounting reads exactly that. External adapter routes that carry only
    the accounting segments fall back to summing their segment points, so
    the representation scale of a baseline is still reported.
    """

    points = route.get("points") or []
    if points:
        return len(points)
    return sum(
        len(_segment_points(segment))
        for segment in (route.get("planned_sweep_segments") or [])
    )


def _route_components(route, *, turn_run_px: float) -> Dict[str, float]:
    """Execution-cost components of one route, whatever produced it.

    PRISM routes carry the planner's persisted ``path_motion_breakdown``:
    those components are the single source of truth for what the route costs
    (they are segmentation-independent) and are read directly. Routes from
    external adapters without a decomposition are expanded geometrically
    through the shared expander (``PRISM.system.expand``), with the
    turn-measurement horizon set to the tool radius -- the same scale at
    which the planner measures its own turns.
    """

    breakdown = route.get("path_motion_breakdown")
    if isinstance(breakdown, dict) and breakdown:
        return {
            "sweep_length_px": float(breakdown.get("sweep_length_px", 0.0) or 0.0),
            "transfer_length_px": float(
                breakdown.get("transfer_length_px", 0.0) or 0.0
            ),
            "turn_count": int(breakdown.get("turn_count", 0) or 0),
            "contact_switch_count": int(
                breakdown.get("contact_switch_count", 0) or 0
            ),
        }
    return expand_route(route, turn_run_px=float(turn_run_px)).components()


def evaluate_routes(
    routes: List[Dict],
    mask: np.ndarray,
    settings,
    *,
    reference_mask: Optional[np.ndarray] = None,
    execution_model=None,
) -> Dict:
    """Score one plan's routes under the common evaluation口径.

    ``routes`` are planner or external-baseline route dicts (the shape
    ``PRISM.utils.planner`` exports; external adapters may omit
    ``path_motion_breakdown``, in which case components are expanded
    geometrically). ``mask`` is the planning input (bool or 0-255): the
    coverage denominator and the only geometry the selection algorithm is
    allowed to know. ``settings`` supplies the tool radius
    (``effective_coverage_diameter_px``) and the frozen execution cost model.
    ``reference_mask`` (optional) is the allowed region Omega or a human GT
    mask for the spill / reference-coverage measures. ``execution_model``
    (optional) overrides the model instance; costing constants are never
    hardcoded here.

    Returns a dict with:

    * ``route_count`` / ``action_points`` -- plan size metrics;
    * ``dirt_px`` / ``covered_px`` / ``coverage`` -- footprint ∩ mask over
      Σmask, the runner-identical planning-input measure (``coverage`` uses
      the runner's ``max(1, dirt)`` zero-denominator guard, unrounded);
    * ``footprint_pixels`` -- total tool footprint area swept by the plan;
    * ``reference_px`` / ``reference_coverage`` / ``spill_pixels`` /
      ``spill_ratio`` -- footprint vs the reference mask; ``None`` when no
      reference was given (spill is undefined without one);
    * ``sweep_length_px`` / ``transfer_length_px`` / ``turn_count`` /
      ``contact_switch_count`` -- the four execution-cost components;
    * ``execution_length_px`` -- Σ ``planned_path_length_px`` (the full
      executed行程: sweep + return + inter-segment transfer);
    * ``predicted_execution_time_s`` -- the components priced by the frozen
      execution cost model, summed per route as the runner sums them.
    """

    binary = _as_binary_mask(mask, "mask")
    reference = None
    reference_px: Optional[int] = None
    if reference_mask is not None:
        reference = _as_binary_mask(reference_mask, "reference_mask")
        if reference.shape != binary.shape:
            raise ValueError(
                f"reference_mask shape {reference.shape} does not match "
                f"mask shape {binary.shape}"
            )
        reference_px = int(reference.sum())

    route_list = list(routes) if routes is not None else []
    if execution_model is None:
        from .cost import default_execution_model

        execution_model = default_execution_model(settings)
    model = execution_model
    radius_px = float(settings.effective_coverage_diameter_px) / 2.0

    footprint = np.zeros(binary.shape, dtype=bool)
    action_points = 0
    sweep_length_px = 0.0
    transfer_length_px = 0.0
    turn_count = 0
    contact_switch_count = 0
    execution_length_px = 0.0
    predicted_time_s = 0.0
    for route in route_list:
        footprint |= _footprint_mask(
            binary.shape,
            route.get("planned_sweep_segments") or [],
            radius_px,
        )
        action_points += _route_action_point_count(route)
        execution_length_px += float(route.get("planned_path_length_px", 0.0) or 0.0)
        components = _route_components(route, turn_run_px=radius_px)
        sweep_length_px += float(components["sweep_length_px"])
        transfer_length_px += float(components["transfer_length_px"])
        turn_count += int(components["turn_count"])
        contact_switch_count += int(components["contact_switch_count"])
        # Priced per route and summed, exactly as the runner accumulates
        # its per-image predicted time.
        predicted_time_s += float(
            model.time_s(
                sweep_length_px=float(components["sweep_length_px"]),
                transfer_length_px=float(components["transfer_length_px"]),
                turn_count=int(components["turn_count"]),
                contact_switch_count=int(components["contact_switch_count"]),
            )
        )

    dirt_px = int(binary.sum())
    footprint_px = int(footprint.sum())
    covered_px = int(np.logical_and(binary, footprint).sum())
    result: Dict = {
        "route_count": len(route_list),
        "action_points": int(action_points),
        "dirt_px": dirt_px,
        "covered_px": covered_px,
        "coverage": covered_px / max(1, dirt_px),
        "footprint_pixels": footprint_px,
        "sweep_length_px": float(sweep_length_px),
        "transfer_length_px": float(transfer_length_px),
        "turn_count": int(turn_count),
        "contact_switch_count": int(contact_switch_count),
        "execution_length_px": float(execution_length_px),
        "predicted_execution_time_s": float(predicted_time_s),
        "reference_px": reference_px,
        "reference_coverage": None,
        "spill_pixels": None,
        "spill_ratio": None,
    }
    if reference is not None:
        reference_covered_px = int(np.logical_and(reference, footprint).sum())
        spill_px = footprint_px - reference_covered_px
        result["reference_coverage"] = reference_covered_px / max(1, int(reference_px))
        result["spill_pixels"] = int(spill_px)
        result["spill_ratio"] = spill_px / max(1, footprint_px)
    return result
