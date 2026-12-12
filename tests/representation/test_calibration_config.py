"""Calibration is a single source of truth and still resolves to the frozen values.

``configs/base.yaml`` used to inherit from a separate legacy ``config/base.yaml``.
That file is gone, so the calibration is inlined there. This test pins the
resolved numbers, and it pins that there is only one place to read them.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from cleaning.configuration import config_root, load_representation_settings, load_yaml

REPO_ROOT = Path(__file__).resolve().parents[2]

FROZEN = {
    "tool_effective_coverage_diameter_mm": 30.0,
    "deployment_mm_per_px": 0.2,
    "effective_coverage_diameter_px": 150.0,
    "route_min_component_pixels": 200,
    "route_spacing_px": 120.0,
    "route_cluster_gap_px": 120.0,
}


def test_resolved_calibration_matches_the_frozen_values():
    settings = load_representation_settings()
    assert settings.tool_effective_coverage_diameter_mm == pytest.approx(30.0)
    assert settings.deployment_mm_per_px == pytest.approx(0.2)
    assert settings.effective_coverage_diameter_px == pytest.approx(150.0)
    assert settings.route_min_component_pixels == 200
    assert settings.route_spacing_px == pytest.approx(120.0)
    assert settings.route_cluster_gap_px == pytest.approx(120.0)
    # Trajectory merge distance is 2 x tool radius = 150 px.
    merge = (
        settings.effective_coverage_diameter_px
        / 2.0
        * settings.trajectory_merge_distance_radius_ratio
    )
    assert merge == pytest.approx(150.0)
    # 8 mm^2 at 0.2 mm/px is 200 px.
    assert round(settings.min_actionable_dirt_area_mm2 / settings.deployment_mm_per_px ** 2) == 200


def test_the_legacy_config_directory_is_gone():
    assert not (REPO_ROOT / "config").exists(), (
        "the legacy config/ tree was deleted; configs/ must be the only source"
    )


def test_base_yaml_has_no_dangling_extends():
    base = load_yaml(config_root() / "base.yaml")
    assert "extends" not in base
    assert base["action_points"]["tool_effective_coverage_diameter_mm"] == 30.0
    assert base["action_points"]["deployment_mm_per_px"] == 0.2
    assert base["action_points"]["min_actionable_dirt_area_mm2"] == 8.0
    assert base["action_points"]["route_overlap_ratio"] == 0.2
    assert base["action_points"]["route_processing_max_size"] == 1024


def test_domain_configs_only_extend_base():
    for name in ("representation", "primitives", "decision", "trajectory"):
        raw = load_yaml(config_root() / f"{name}.yaml")
        assert raw, f"{name}.yaml resolved to nothing"
    # No file may re-declare a calibration value: one source of truth only.
    base = load_yaml(config_root() / "base.yaml")
    for name in ("representation", "primitives", "decision", "trajectory"):
        text = (config_root() / f"{name}.yaml").read_text(encoding="utf-8")
        for key in (
            "tool_effective_coverage_diameter_mm",
            "deployment_mm_per_px",
            "route_overlap_ratio",
            "min_actionable_dirt_area_mm2",
            "route_processing_max_size",
        ):
            assert key not in text, f"{name}.yaml copies calibration key {key}"
    assert "decision" in base and "transition" in base


def test_trajectory_config_declares_the_export_schema():
    trajectory = load_yaml(config_root() / "trajectory.yaml")
    assert trajectory["trajectory"]["schema_version"] == "cleaning-trajectory/1.0"
    assert trajectory["trajectory"]["include_action_sequences"] is True
