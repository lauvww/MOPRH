"""Experiment config resolution.

A baseline lives entirely in ``config/config-<id>-*.yaml``: it ``extends``
``base.yaml`` and overrides only what differs. This is the ``experiment as
data`` rule — a new baseline is a new config file plus (at most) a handful of
``settings`` keys, never a new runner or an ``if/else`` branch in the planner.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import List, Optional

import yaml

from PRISM.utils.settings import ActionPointSettings, resolve_action_point_settings


class ConfigError(RuntimeError):
    """Raised when an experiment config cannot be resolved."""


def _deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def find_experiment_config(exp_id: str, config_dir: Path) -> Path:
    """Locate config/config-<exp_id>-*.yaml, erroring on missing/ambiguous."""

    matches = sorted(config_dir.glob(f"config-{exp_id}-*.yaml"))
    if not matches:
        raise ConfigError(
            f"no config for experiment {exp_id!r} in {config_dir} "
            f"(expected config-{exp_id}-*.yaml)"
        )
    if len(matches) > 1:
        raise ConfigError(
            f"ambiguous config for {exp_id!r}: {[m.name for m in matches]}"
        )
    return matches[0]


def _load_with_extends(path: Path, config_dir: Path, _seen: set) -> dict:
    if path in _seen:
        raise ConfigError(f"circular extends at {path}")
    _seen.add(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent_name = raw.pop("extends", None)
    if parent_name:
        parent_path = (config_dir / parent_name).resolve()
        if not parent_path.exists():
            raise ConfigError(f"{path.name} extends missing {parent_name}")
        parent = _load_with_extends(parent_path, config_dir, _seen)
        return _deep_merge(parent, raw)
    return raw


@dataclasses.dataclass
class ResolvedExperiment:
    exp_id: str
    config_path: Path
    title: str
    hypothesis: str
    parent: Optional[str]
    dataset_path: Path
    dataset_splits: List[str]
    dataset_source: dict
    settings: ActionPointSettings
    merged_config: dict


def resolve_experiment(exp_id: str, config_dir: Path) -> ResolvedExperiment:
    """Load, merge and validate one experiment config into settings + dataset."""

    config_path = find_experiment_config(exp_id, config_dir)
    merged = _load_with_extends(config_path, config_dir, set())

    dataset = merged.get("dataset") or {}
    dataset_path = dataset.get("path")
    if not dataset_path:
        raise ConfigError(f"{config_path.name}: dataset.path is required")
    splits = list(dataset.get("splits") or [])
    if not splits:
        raise ConfigError(f"{config_path.name}: dataset.splits is required")

    # A baseline's `settings:` block may only flip existing settings. It is
    # merged back into the flat `action_points:` config and resolved through
    # the single resolver path, so every override gets the same validation
    # (ranges, positivity, spacing floor) as the base calibration. Overriding
    # the resolved dataclass directly would bypass those guards.
    overrides = dict(merged.get("settings") or {})
    if overrides:
        valid = {field.name for field in dataclasses.fields(ActionPointSettings)}
        unknown = set(overrides) - valid
        if unknown:
            raise ConfigError(
                f"unknown settings override keys: {sorted(unknown)}; "
                "a baseline may only flip existing settings, never invent keys"
            )
        flat_action_points = dict(merged.get("action_points") or {})
        flat_action_points.update(overrides)
        merged = {**merged, "action_points": flat_action_points}
    settings = resolve_action_point_settings(merged)

    return ResolvedExperiment(
        exp_id=exp_id,
        config_path=config_path,
        title=str(merged.get("title", exp_id)),
        hypothesis=str(merged.get("hypothesis", "")),
        parent=merged.get("parent"),
        dataset_path=Path(dataset_path),
        dataset_splits=splits,
        dataset_source=dict(dataset.get("source") or {}),
        settings=settings,
        merged_config=merged,
    )
