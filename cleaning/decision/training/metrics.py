"""CSV/JSON run records.

``training_history.csv`` has one row per epoch and a fixed column order, so a run
can be diffed and plotted without a schema guess. ``training_summary.json`` holds
the run-level facts (config, hashes, best epoch, final metrics) and is written on
completion *and* on interruption, so a stopped run still explains itself.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

HISTORY_COLUMNS: tuple = (
    "epoch",
    "train_cost",
    "train_cost_std",
    "validation_cost",
    "validation_legal_rate",
    "validation_coverage_min_fraction",
    "sweep_time",
    "turn_time",
    "contact_switch_time",
    "transfer_time",
    "initial_time",
    "feasibility_rate",
    "entropy",
    "usable_groups",
    "optimiser_steps",
    "gradient_norm",
    "adapter_parameter_change",
    "low_diversity_groups",
    "instances",
    "low_diversity_rate",
    "adapter_parameters",
    "epoch_seconds",
    "learning_rate",
    "entropy_coefficient",
    "sampling_temperature",
    "legal_rollouts",
    "illegal_rollouts",
    "organization_diversity",
    "geometry_diversity",
    "mean_duplicate_fraction",
    "action_select_organization",
    "action_select_primitive",
    "action_select_geometry",
    "action_select_next_unit",
    "action_finish",
    "trainable_gradients_nonzero",
)


def write_history(path, rows: Sequence[Dict[str, object]]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(HISTORY_COLUMNS), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in HISTORY_COLUMNS})
    return path


def append_history_row(path, row: Dict[str, object]) -> Path:
    """Append one epoch immediately, so an interrupted run keeps its history."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.is_file() and path.stat().st_size > 0
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(HISTORY_COLUMNS), extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in HISTORY_COLUMNS})
    return path


def json_safe(value):
    """Recursively replace non-finite floats with ``None`` for strict JSON."""

    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if hasattr(value, "item") and callable(value.item):
        try:
            return json_safe(value.item())
        except Exception:
            return value
    return value


def write_summary(path, payload: Dict[str, object]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(json_safe(payload), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return path


def write_csv(path, rows: Iterable[Dict[str, object]], columns: Sequence[str]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in columns})
    return path


def read_history(path) -> List[Dict[str, object]]:
    path = Path(path)
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))
