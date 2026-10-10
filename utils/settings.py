"""Hardware-aware action-route settings for PRISM downstream export.

``resolve_action_point_settings`` turns a plain config mapping into a frozen
``ActionPointSettings`` describing the calibrated tool footprint, route spacing,
actionable-area threshold and multi-candidate cost weights. Every value is
derived from explicit hardware calibration; retired legacy keys are rejected so
a stale config can never silently change the point protocol.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

ACTION_POINT_SOURCE = "mask_tool_coverage_routes"


def config_get(config: Any, key: str, default: Any = None) -> Any:
    """Read dotted config keys from a nested dict.

    PRISM only ever receives ``yaml.safe_load`` dicts, so this supports the
    ConfigManager dotted-key contract for the dict case only: an exact key hit
    first, then a dotted descent through nested dicts.
    """

    if config is None:
        return default
    if isinstance(config, dict):
        if key in config:
            return config[key]
        current = config
        for part in str(key).split("."):
            if isinstance(current, dict) and part in current:
                current = current[part]
            else:
                return default
        return current
    getter = getattr(config, "get", None)
    if callable(getter):
        try:
            return getter(key, default)
        except TypeError:
            pass
        except Exception:
            return default
    return default


@dataclass(frozen=True)
class ActionPointSettings:
    """Resolved hardware-aware action-route settings for one export run."""

    mode: str
    hardware_profile: str
    tool_effective_coverage_diameter_mm: float
    deployment_mm_per_px: float
    route_overlap_ratio: float
    min_actionable_dirt_area_mm2: float
    route_processing_max_size: int
    trajectory_consolidation_enabled: bool = True
    trajectory_merge_distance_radius_ratio: float = 2.0
    trajectory_merge_max_angle_degrees: float = 30.0
    trajectory_connection_cost_threshold: float = 0.75
    trajectory_merge_violation_weight: float = 8.0
    candidates_enabled: bool = True
    candidate_skeleton_enabled: bool = True
    candidate_contour_enabled: bool = True
    candidate_lawnmower_enabled: bool = True
    candidate_spiral_enabled: bool = True
    candidate_cost_model: str = "normalized_length"
    execution_sweep_speed_mm_s: float = 50.0
    execution_transfer_speed_mm_s: float = 120.0
    execution_turn_time_s: float = 0.4
    execution_contact_switch_time_s: float = 0.25
    candidate_cost_coverage_loss_weight: float = 1.0
    candidate_cost_path_length_weight: float = 0.3
    # Encoded action points are a representation-scale metric, not an
    # execution-complexity driver (plan 2.1): the frozen controller cost
    # prices sweep/transfer/turn/contact-switch time and has no point-count
    # term, and point counts differ by encoding family rather than by
    # execution difficulty. The term stays computed and audited; it just
    # does not steer selection by default. Set it above zero to run the
    # encoding-driven variant as an ablation.
    candidate_cost_action_complexity_weight: float = 0.0
    candidate_cost_overlap_penalty_weight: float = 0.3
    candidate_coverage_sacrifice_tolerance: float = 0.001

    @property
    def effective_coverage_diameter_px(self) -> float:
        return (
            float(self.tool_effective_coverage_diameter_mm)
            / float(self.deployment_mm_per_px)
        )

    @property
    def route_spacing_px(self) -> float:
        return self.effective_coverage_diameter_px * (
            1.0 - float(self.route_overlap_ratio)
        )

    @property
    def candidate_cost_weights(self):
        """Weights of the unified multi-candidate trajectory cost."""

        from .weights import CandidateCostWeights

        return CandidateCostWeights(
            coverage_loss=float(self.candidate_cost_coverage_loss_weight),
            path_length=float(self.candidate_cost_path_length_weight),
            action_complexity=float(self.candidate_cost_action_complexity_weight),
            overlap_penalty=float(self.candidate_cost_overlap_penalty_weight),
        )

    @property
    def uses_execution_time_cost(self) -> bool:
        """Whether candidate selection costs predicted execution time.

        ``normalized_length`` keeps the legacy length-normalized term;
        ``execution_time`` replaces it with the frozen controller-level cost
        model (sweep/transfer/turn/contact-switch time). Coverage loss, the
        coverage hard gate and the deterministic tie-break are identical in
        both modes, so the two modes differ only in what "cheaper" means.
        """

        return str(self.candidate_cost_model) == "execution_time"

    @property
    def execution_cost_model(self):
        """Frozen execution cost model shared with the ``system`` layer."""

        from .weights import ExecutionCostModel

        return ExecutionCostModel(
            sweep_speed_mm_s=float(self.execution_sweep_speed_mm_s),
            transfer_speed_mm_s=float(self.execution_transfer_speed_mm_s),
            turn_time_s=float(self.execution_turn_time_s),
            contact_switch_time_s=float(self.execution_contact_switch_time_s),
            mm_per_px=float(self.deployment_mm_per_px),
        )

    @property
    def route_cluster_gap_px(self) -> float:
        """Maximum gap for sharing one action-route budget.

        Components closer than one center-to-center sampling interval belong to
        the same action neighborhood. A route-only virtual support may bridge
        those fragments for centerline extraction, while exported pixels and
        action-point coordinates remain unchanged.
        """

        return float(self.route_spacing_px)

    @property
    def route_min_component_pixels(self) -> int:
        return max(
            1,
            int(
                math.ceil(
                    float(self.min_actionable_dirt_area_mm2)
                    / (float(self.deployment_mm_per_px) ** 2)
                )
            ),
        )

    @property
    def action_target_core_radius_px(self) -> float:
        """Tool-scaled radius used only to break narrow pixel bridges."""

        equivalent_action_radius = math.sqrt(
            float(self.route_min_component_pixels) / math.pi
        )
        return max(
            1.0,
            equivalent_action_radius,
            0.1 * float(self.effective_coverage_diameter_px) / 2.0,
        )

    def as_dict(self) -> Dict[str, object]:
        return {
            "algorithm": ACTION_POINT_SOURCE,
            "mode": self.mode,
            "hardware_profile": self.hardware_profile,
            "tool_effective_coverage_diameter_mm": float(
                self.tool_effective_coverage_diameter_mm
            ),
            "deployment_mm_per_px": float(self.deployment_mm_per_px),
            "route_overlap_ratio": float(self.route_overlap_ratio),
            "effective_coverage_diameter_px": float(
                self.effective_coverage_diameter_px
            ),
            "route_spacing_px": float(self.route_spacing_px),
            "route_cluster_gap_px": float(self.route_cluster_gap_px),
            "action_target_decomposition": "tool_scaled_core_without_thin_bridges",
            "action_target_core_radius_px": float(
                self.action_target_core_radius_px
            ),
            "min_actionable_dirt_area_mm2": float(
                self.min_actionable_dirt_area_mm2
            ),
            "route_min_component_pixels": int(self.route_min_component_pixels),
            "route_processing_max_size": int(self.route_processing_max_size),
            "trajectory_consolidation": (
                "tool_footprint_safe_merge"
                if self.trajectory_consolidation_enabled
                else "disabled"
            ),
            "trajectory_merge_distance_radius_ratio": float(
                self.trajectory_merge_distance_radius_ratio
            ),
            "trajectory_merge_max_angle_degrees": float(
                self.trajectory_merge_max_angle_degrees
            ),
            "trajectory_connection_cost_threshold": float(
                self.trajectory_connection_cost_threshold
            ),
            "trajectory_merge_violation_weight": float(
                self.trajectory_merge_violation_weight
            ),
            "route_point_budget": "tool_coverage_only_no_fixed_cap",
            "route_planner": "tool_scale_branch_centerline_coverage_gated",
            "route_topology_cleanup": "subfootprint_holes_filled_closed_at_tool_radius",
            "route_order": "ordered_within_each_action_segment",
            "route_scale": "calibrated_deployment_pixels",
            "trajectory_representation": "motion_primitive_program_v1",
            "trajectory_route_length_semantics": "exported_waypoint_sequence_polyline",
            "trajectory_candidate_optimization": (
                "multi_candidate_cost" if self.candidates_enabled else "disabled"
            ),
            "trajectory_candidate_types": (
                ",".join(
                    family
                    for family, enabled in (
                        ("branch_sweep", self.candidate_skeleton_enabled),
                        ("contour_follow", self.candidate_contour_enabled),
                        ("area_sweep", self.candidate_lawnmower_enabled or self.candidate_spiral_enabled),
                    )
                    if enabled
                )
                if self.candidates_enabled
                else "branch_sweep"
            ),
            "candidate_cost_model": str(self.candidate_cost_model),
            "execution_sweep_speed_mm_s": float(self.execution_sweep_speed_mm_s),
            "execution_transfer_speed_mm_s": float(self.execution_transfer_speed_mm_s),
            "execution_turn_time_s": float(self.execution_turn_time_s),
            "execution_contact_switch_time_s": float(
                self.execution_contact_switch_time_s
            ),
            "candidate_cost_coverage_loss_weight": float(
                self.candidate_cost_weights.coverage_loss
            ),
            "candidate_cost_path_length_weight": float(
                self.candidate_cost_weights.path_length
            ),
            "candidate_cost_action_complexity_weight": float(
                self.candidate_cost_weights.action_complexity
            ),
            "candidate_cost_overlap_penalty_weight": float(
                self.candidate_cost_weights.overlap_penalty
            ),
            "candidate_coverage_sacrifice_tolerance": float(
                self.candidate_coverage_sacrifice_tolerance
            ),
        }


def _config_bool(value: object, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    return default


def resolve_action_point_settings(config) -> ActionPointSettings:
    """Resolve deterministic action-route settings from config."""

    mode = str(config_get(config, "action_points.mode", "") or "").strip().lower()
    if mode != "hardware_aware":
        raise ValueError(
            "action_points.mode must be 'hardware_aware' for centerline routes, "
            f"got {mode!r}"
        )
    hardware_profile = str(
        config_get(config, "action_points.hardware_profile", "") or ""
    ).strip()
    if not hardware_profile:
        raise ValueError("action_points.hardware_profile must be explicitly configured")

    retired_keys = (
        "action_points.max_points",
        "action_points.point_separation_fraction",
        "action_points.coverage_spacing_px",
        "action_points.min_internal_clearance_px",
        "action_points.tool_effective_radius_mm",
        "action_points.coverage_overlap_ratio",
        "action_points.min_internal_clearance_ratio",
        "action_points.region_merge_fraction",
        "action_points.route_component_keep_ratio",
        "action_points.route_max_components",
        "action_points.route_point_count",
        "action_points.route_min_component_pixels",
        # Point count follows the calibrated hardware spacing only. A fixed cap
        # silently dropped coverage on large dirt, and end trimming deleted
        # genuine dirt at both route ends.
        "action_points.route_max_points",
        "action_points.route_keep_fraction",
    )
    for key in retired_keys:
        if config_get(config, key, None) is not None:
            raise ValueError(f"retired action-point setting is not supported: {key}")

    def _required_int(key: str, *, minimum: int) -> int:
        value = config_get(config, key, None)
        if value is None:
            raise ValueError(f"{key} must be explicitly configured")
        try:
            parsed = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key} must be an integer >= {minimum}") from exc
        if parsed < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
        return parsed

    def _required_positive_float(key: str) -> float:
        value = config_get(config, key, None)
        if value is None:
            raise ValueError(
                f"{key} must be explicitly calibrated before action-point export"
            )
        try:
            parsed = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key} must be a positive finite number") from exc
        if not np.isfinite(parsed) or parsed <= 0.0:
            raise ValueError(f"{key} must be a positive finite number")
        return parsed

    tool_effective_coverage_diameter_mm = _required_positive_float(
        "action_points.tool_effective_coverage_diameter_mm"
    )
    deployment_mm_per_px = _required_positive_float(
        "action_points.deployment_mm_per_px"
    )
    overlap_value = config_get(config, "action_points.route_overlap_ratio", None)
    if overlap_value is None:
        raise ValueError(
            "action_points.route_overlap_ratio must be explicitly configured"
        )
    try:
        route_overlap_ratio = float(overlap_value)
    except (TypeError, ValueError) as exc:
        raise ValueError("action_points.route_overlap_ratio must be in [0.0, 1.0)") from exc
    if not np.isfinite(route_overlap_ratio) or not 0.0 <= route_overlap_ratio < 1.0:
        raise ValueError("action_points.route_overlap_ratio must be in [0.0, 1.0)")

    min_actionable_dirt_area_mm2 = _required_positive_float(
        "action_points.min_actionable_dirt_area_mm2"
    )
    route_processing_max_size = _required_int(
        "action_points.route_processing_max_size", minimum=64
    )

    def _optional_float(
        key: str,
        default: float,
        *,
        minimum: Optional[float] = None,
        maximum: Optional[float] = None,
    ) -> float:
        value = config_get(config, key, default)
        try:
            parsed = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key} must be a finite number") from exc
        if not np.isfinite(parsed):
            raise ValueError(f"{key} must be a finite number")
        if minimum is not None and parsed < minimum:
            raise ValueError(f"{key} must be >= {minimum}")
        if maximum is not None and parsed >= maximum:
            raise ValueError(f"{key} must be < {maximum}")
        return parsed

    trajectory_consolidation_enabled = _config_bool(
        config_get(
            config, "action_points.trajectory_consolidation_enabled", True
        ),
        True,
    )
    trajectory_merge_distance_radius_ratio = _optional_float(
        "action_points.trajectory_merge_distance_radius_ratio",
        2.0,
        minimum=0.0,
    )
    trajectory_merge_max_angle_degrees = _optional_float(
        "action_points.trajectory_merge_max_angle_degrees",
        30.0,
        minimum=0.0,
        maximum=180.0,
    )
    trajectory_connection_cost_threshold = _optional_float(
        "action_points.trajectory_connection_cost_threshold",
        0.75,
        minimum=0.0,
    )
    trajectory_merge_violation_weight = _optional_float(
        "action_points.trajectory_merge_violation_weight",
        8.0,
        minimum=0.0,
    )

    # Multi-candidate trajectory optimization. Selection is cost-based only;
    # the candidate set is offered to every actionable target.
    candidates_enabled = _config_bool(
        config_get(config, "action_points.candidates_enabled", True), True
    )
    candidate_skeleton_enabled = _config_bool(
        config_get(config, "action_points.candidate_skeleton_enabled", True), True
    )
    candidate_contour_enabled = _config_bool(
        config_get(config, "action_points.candidate_contour_enabled", True), True
    )
    candidate_lawnmower_enabled = _config_bool(
        config_get(config, "action_points.candidate_lawnmower_enabled", True), True
    )
    candidate_spiral_enabled = _config_bool(
        config_get(config, "action_points.candidate_spiral_enabled", True), True
    )
    if candidates_enabled and not any(
        (
            candidate_skeleton_enabled,
            candidate_contour_enabled,
            candidate_lawnmower_enabled,
            candidate_spiral_enabled,
        )
    ):
        raise ValueError(
            "action_points: every candidate family is disabled; enable at "
            "least one of candidate_skeleton_enabled / candidate_contour_enabled "
            "/ candidate_lawnmower_enabled / candidate_spiral_enabled, or set "
            "candidates_enabled=false for the skeleton-only baseline"
        )
    candidate_cost_model = str(
        config_get(config, "action_points.candidate_cost_model", "normalized_length")
    )
    if candidate_cost_model not in ("normalized_length", "execution_time"):
        raise ValueError(
            "action_points.candidate_cost_model must be 'normalized_length' "
            f"or 'execution_time', got {candidate_cost_model!r}"
        )
    execution_sweep_speed_mm_s = _optional_float(
        "action_points.execution_sweep_speed_mm_s",
        50.0,
        minimum=1e-6,
    )
    execution_transfer_speed_mm_s = _optional_float(
        "action_points.execution_transfer_speed_mm_s",
        120.0,
        minimum=1e-6,
    )
    execution_turn_time_s = _optional_float(
        "action_points.execution_turn_time_s",
        0.4,
        minimum=0.0,
    )
    execution_contact_switch_time_s = _optional_float(
        "action_points.execution_contact_switch_time_s",
        0.25,
        minimum=0.0,
    )
    candidate_cost_coverage_loss_weight = _optional_float(
        "action_points.candidate_cost_coverage_loss_weight",
        1.0,
        minimum=0.0,
    )
    candidate_cost_path_length_weight = _optional_float(
        "action_points.candidate_cost_path_length_weight",
        0.3,
        minimum=0.0,
    )
    candidate_cost_action_complexity_weight = _optional_float(
        "action_points.candidate_cost_action_complexity_weight",
        # The dataclass default is the single source of truth for this
        # field's value; the resolver only supplies the validation clamp.
        ActionPointSettings.candidate_cost_action_complexity_weight,
        minimum=0.0,
    )
    candidate_cost_overlap_penalty_weight = _optional_float(
        "action_points.candidate_cost_overlap_penalty_weight",
        0.3,
        minimum=0.0,
    )
    candidate_coverage_sacrifice_tolerance = _optional_float(
        "action_points.candidate_coverage_sacrifice_tolerance",
        0.001,
        minimum=0.0,
        maximum=1.0,
    )

    route_spacing_px = (
        tool_effective_coverage_diameter_mm
        / deployment_mm_per_px
        * (1.0 - route_overlap_ratio)
    )
    if route_spacing_px < 1.0:
        raise ValueError(
            "calibrated action-point route spacing is below one image pixel; "
            "the current integer-pixel protocol cannot represent it"
        )

    return ActionPointSettings(
        mode=mode,
        hardware_profile=hardware_profile,
        tool_effective_coverage_diameter_mm=tool_effective_coverage_diameter_mm,
        deployment_mm_per_px=deployment_mm_per_px,
        route_overlap_ratio=route_overlap_ratio,
        min_actionable_dirt_area_mm2=min_actionable_dirt_area_mm2,
        route_processing_max_size=route_processing_max_size,
        trajectory_consolidation_enabled=trajectory_consolidation_enabled,
        trajectory_merge_distance_radius_ratio=trajectory_merge_distance_radius_ratio,
        trajectory_merge_max_angle_degrees=trajectory_merge_max_angle_degrees,
        trajectory_connection_cost_threshold=trajectory_connection_cost_threshold,
        trajectory_merge_violation_weight=trajectory_merge_violation_weight,
        candidates_enabled=candidates_enabled,
        candidate_skeleton_enabled=candidate_skeleton_enabled,
        candidate_contour_enabled=candidate_contour_enabled,
        candidate_lawnmower_enabled=candidate_lawnmower_enabled,
        candidate_spiral_enabled=candidate_spiral_enabled,
        candidate_cost_model=candidate_cost_model,
        execution_sweep_speed_mm_s=execution_sweep_speed_mm_s,
        execution_transfer_speed_mm_s=execution_transfer_speed_mm_s,
        execution_turn_time_s=execution_turn_time_s,
        execution_contact_switch_time_s=execution_contact_switch_time_s,
        candidate_cost_coverage_loss_weight=candidate_cost_coverage_loss_weight,
        candidate_cost_path_length_weight=candidate_cost_path_length_weight,
        candidate_cost_action_complexity_weight=candidate_cost_action_complexity_weight,
        candidate_cost_overlap_penalty_weight=candidate_cost_overlap_penalty_weight,
        candidate_coverage_sacrifice_tolerance=candidate_coverage_sacrifice_tolerance,
    )
