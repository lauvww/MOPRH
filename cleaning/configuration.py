"""Configuration resolution for the cleaning pipeline.

Every value comes from ``configs/*.yaml``. ``configs/base.yaml`` is the single
source of truth for the calibrated tool profile: there is no second copy and
no inherited legacy base file.
"""

from __future__ import annotations

import math
from pathlib import Path

from utils.settings import resolve_action_point_settings


def config_root() -> Path:
    return Path(__file__).resolve().parents[1] / "configs"


def load_yaml(path: Path, seen=None):
    """Load one YAML file, resolving an optional ``extends:`` chain."""

    import yaml

    seen = set() if seen is None else seen
    path = path.resolve()
    if path in seen:
        raise ValueError(f"circular config extends at {path}")
    seen.add(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = raw.pop("extends", None)
    if not parent:
        return raw
    inherited = load_yaml(path.parent / parent, seen)
    for key, value in raw.items():
        if isinstance(value, dict) and isinstance(inherited.get(key), dict):
            inherited[key] = {**inherited[key], **value}
        else:
            inherited[key] = value
    return inherited


def load_representation_settings(config_dir=None):
    """Resolve representation + candidate-family settings into one profile."""

    directory = Path(config_dir) if config_dir else config_root()
    representation = load_yaml(directory / "representation.yaml")
    primitives = load_yaml(directory / "primitives.yaml")
    action = dict(representation.get("action_points", {}))
    primitive_action = primitives.get("action_points", {})
    action.update(
        {
            key: primitive_action.get(key, action.get(key))
            for key in (
                "trajectory_consolidation_enabled",
                "trajectory_merge_distance_radius_ratio",
                "trajectory_merge_max_angle_degrees",
                "trajectory_connection_cost_threshold",
                "trajectory_merge_violation_weight",
                "candidates_enabled",
                "candidate_skeleton_enabled",
                "candidate_contour_enabled",
                "candidate_lawnmower_enabled",
                "candidate_spiral_enabled",
            )
        }
    )
    return resolve_action_point_settings({"action_points": action})


def resolve_turn_threshold(config) -> float:
    """The one payable-heading-change threshold, in degrees.

    Every turn count in the pipeline is measured against this number: the
    in-pass turns a unit declares, the entry turns a hop declares and the
    per-hop turn cost the transition model charges. Reading it in one place
    keeps a plan's declared turn count and the decision's priced turn count
    from drifting apart when the calibration changes.
    """

    transition = config.get("transition", {}) or {}
    value = transition.get("turn_threshold_degrees")
    if value is None:
        raise ValueError("transition.turn_threshold_degrees must be configured")
    try:
        threshold = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "transition.turn_threshold_degrees must be a finite number"
        ) from exc
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 180.0:
        raise ValueError("transition.turn_threshold_degrees must be in [0, 180]")
    return threshold


def load_turn_threshold_degrees(config_dir=None) -> float:
    """Resolve ``transition.turn_threshold_degrees`` from the config tree."""

    directory = Path(config_dir) if config_dir else config_root()
    return resolve_turn_threshold(load_yaml(directory / "decision.yaml"))


def load_trajectory_settings(config_dir=None):
    """Resolve trajectory-export settings (no cost, no selection)."""

    directory = Path(config_dir) if config_dir else config_root()
    return load_yaml(directory / "trajectory.yaml")
