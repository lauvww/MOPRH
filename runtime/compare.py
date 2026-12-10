"""Cross-run comparison.

`compare_experiments` reads finished runs and prints a point-estimate
difference table (coverage, action points, execution length, repositions,
selection mix), then the paired per-image differences with a grouped
bootstrap 95% interval. It computes no verdict and stamps no PASS/FAIL:
which run is better is read off the table by the analyst.

The interval resamples whole independent groups, not single images: the
plan's statistical unit is the independent task instance. The groups come
from the dataset's ``scene_groups.json`` (manual-GT IoU grouping of the
same pollution instance, built as an offline audit artifact). When a
dataset carries no grouping, the interval degrades to per-image
resampling and says so, instead of inventing a proxy unit.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

_BOOTSTRAP_SEED = 20261009
_BOOTSTRAP_RESAMPLES = 2000


def _latest_run(exp_dir: Path) -> Path:
    """Most recent completed run, by modification time.

    Ordered by mtime, not lexicographically: a named run such as ``full``
    sorts after timestamped ids like ``20260928-120000``, so name order would
    silently report a stale run as "latest". Ties fall back to name order.
    """

    runs = [p for p in (exp_dir / "runs").glob("*") if p.is_dir()]
    if not runs:
        raise FileNotFoundError(f"no runs under {exp_dir}")
    return max(runs, key=lambda p: (p.stat().st_mtime, p.name))


def _load_summary(repo_root: Path, exp_id: str, run_id: Optional[str]) -> dict:
    exp_dir = repo_root / "results" / exp_id
    run_dir = (exp_dir / "runs" / run_id) if run_id else _latest_run(exp_dir)
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"missing summary.json: {summary_path}")
    data = json.loads(summary_path.read_text())
    data["_run_dir"] = str(run_dir)
    return data


# Representation-capacity metrics only. Performance metrics (coverage,
# execution time) come from the decision layer's evaluator, not from the
# representation runner, so comparing representation runs must not pretend
# they are commensurable.
_METRICS = [
    ("corpus_coverage", "coverage", 6),
    ("mean_image_coverage", "mean_img_cov", 6),
    ("action_points", "points", 0),
    ("segments", "segments", 0),
    ("candidate_trajectories", "candidates", 0),
    ("candidates_per_route", "cand_per_route", 3),
    ("pool_reachable_ratio", "pool_reach", 6),
    ("route_internal_breaks", "breaks", 0),
    ("plan_time_s", "plan_time_s", 3),
    ("max_dropped_subthreshold_area_px", "max_subthresh_px", 0),
]

# Per-image paired metrics: (csv column, label, decimals).
_PAIRWISE_METRICS = [
    ("coverage", "coverage", 6),
    ("action_points", "points", 0),
    ("candidate_trajectories", "candidates", 0),
    ("pool_reachable_px", "pool_reach_px", 0),
    ("plan_time_s", "plan_time_s", 3),
]


def _per_image_rows(run_dir: Path) -> Dict[str, dict]:
    path = run_dir / "per_image.csv"
    if not path.exists():
        return {}
    with path.open(newline="") as handle:
        return {row["image_id"]: row for row in csv.DictReader(handle)}


def _scene_groups(run_dir: Path) -> Optional[Dict[str, str]]:
    """Independent task instances recorded for this run's dataset.

    Reads the run's resolved config for the dataset path, then the
    dataset's ``scene_groups.json`` (built offline from manual-GT IoU; see
    the file's own provenance block). Returns ``None`` when the dataset
    carries no grouping, so the caller can degrade honestly instead of
    inventing a resampling unit.
    """

    config_path = run_dir / "config.yaml"
    if not config_path.exists():
        return None
    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError:
        return None
    dataset_path = (config.get("dataset") or {}).get("path")
    if not dataset_path:
        return None
    grouping_path = Path(dataset_path) / "scene_groups.json"
    if not grouping_path.exists():
        return None
    try:
        payload = json.loads(grouping_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    groups = payload.get("groups")
    return groups if isinstance(groups, dict) and groups else None


def _bootstrap_interval(    diffs: Sequence[float],
    groups: Sequence[str],
    *,
    seed: int = _BOOTSTRAP_SEED,
    resamples: int = _BOOTSTRAP_RESAMPLES,
) -> Tuple[float, float]:
    """Percentile interval of the mean paired difference, groups resampled.

    Whole groups are drawn with replacement (cluster bootstrap); every
    image of a drawn group enters the resample, so within-group dependence
    is preserved instead of being silently treated as independent.
    """

    unique = sorted(set(groups))
    if not unique or not diffs:
        return 0.0, 0.0
    indices_by_group = {
        group: [index for index, value in enumerate(groups) if value == group]
        for group in unique
    }
    rng = np.random.default_rng(seed)
    means = np.empty(resamples, dtype=np.float64)
    for draw in range(resamples):
        picked = rng.integers(0, len(unique), size=len(unique))
        sample = [
            index
            for picked_index in picked
            for index in indices_by_group[unique[int(picked_index)]]
        ]
        means[draw] = float(np.mean([diffs[index] for index in sample]))
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def _print_paired_differences(summaries: Dict[str, dict], exp_ids: List[str]) -> None:
    if len(exp_ids) < 2:
        return
    first, last = exp_ids[0], exp_ids[-1]
    rows_first = _per_image_rows(Path(summaries[first]["_run_dir"]))
    rows_last = _per_image_rows(Path(summaries[last]["_run_dir"]))
    shared = sorted(set(rows_first) & set(rows_last))
    if not shared:
        print("paired differences: no shared images between the two runs")
        return

    print(
        f"paired per-image differences ({last} - {first}), "
        f"grouped-bootstrap 95% interval"
    )
    grouping = _scene_groups(Path(summaries[first]["_run_dir"]))
    if grouping is None:
        print(
            "resampling unit: single image (this dataset carries no "
            "scene_groups.json, so the plan's independent-instance unit is "
            "unavailable and the interval is optimistic)"
        )
        groups = [image for image in shared]
    else:
        missing = [image for image in shared if image not in grouping]
        if missing:
            print(
                f"resampling unit: scene group (dataset scene_groups.json); "
                f"{len(missing)} shared images have no group and resample singly"
            )
        else:
            print("resampling unit: scene group (dataset scene_groups.json)")
        groups = [grouping.get(image, image) for image in shared]
    print(
        f"seed={_BOOTSTRAP_SEED}, resamples={_BOOTSTRAP_RESAMPLES}, "
        f"groups={len(set(groups))}"
    )
    header = ["metric", "n", "mean_diff", "ci_low", "ci_high"]
    table: List[List[str]] = []
    for column, label, ndigits in _PAIRWISE_METRICS:
        try:
            diffs = [
                float(rows_last[image][column]) - float(rows_first[image][column])
                for image in shared
            ]
        except (KeyError, ValueError):
            continue
        low, high = _bootstrap_interval(diffs, groups)
        mean = float(np.mean(diffs))
        fmt = lambda value: (  # noqa: E731 - local formatting helper
            f"{value:.{ndigits}f}" if ndigits else f"{int(round(value)):+d}"
        )
        table.append([label, str(len(diffs)), fmt(mean), fmt(low), fmt(high)])
    if not table:
        print("paired differences: no comparable per-image metrics")
        return
    widths = [
        max(len(header[i]), max(len(row[i]) for row in table))
        for i in range(len(header))
    ]
    print("  ".join(header[i].ljust(widths[i]) for i in range(len(header))))
    print("  ".join("-" * widths[i] for i in range(len(header))))
    for row in table:
        print("  ".join(row[i].ljust(widths[i]) for i in range(len(header))))


def compare_experiments(
    *,
    exp_ids: List[str],
    repo_root: Path,
    run_id: Optional[str] = None,
) -> None:
    summaries: Dict[str, dict] = {
        exp_id: _load_summary(repo_root, exp_id, run_id) for exp_id in exp_ids
    }

    header = ["metric"] + exp_ids
    if len(exp_ids) >= 2:
        header.append(f"{exp_ids[-1]}-{exp_ids[0]}")
    rows: List[List[str]] = []
    for key, label, ndigits in _METRICS:
        row = [label]
        values = [float(summaries[e].get(key, 0.0)) for e in exp_ids]
        for value in values:
            row.append(f"{value:.{ndigits}f}" if ndigits else f"{int(value)}")
        if len(exp_ids) >= 2:
            delta = values[-1] - values[0]
            row.append(f"{delta:+.{ndigits}f}" if ndigits else f"{int(delta):+d}")
        rows.append(row)

    widths = [max(len(header[i]), max(len(r[i]) for r in rows)) for i in range(len(header))]
    line = "  ".join(header[i].ljust(widths[i]) for i in range(len(header)))
    print(line)
    print("  ".join("-" * widths[i] for i in range(len(header))))
    for row in rows:
        print("  ".join(row[i].ljust(widths[i]) for i in range(len(header))))

    print()
    for exp_id in exp_ids:
        s = summaries[exp_id]
        print(f"{exp_id}: {s.get('title', '')}  [{s['_run_dir']}]")
        print(
            f"    carried_primitive_counts = "
            f"{s.get('carried_primitive_counts', {})}"
        )
        if s.get("empty_pool_fallback_routes"):
            print(
                f"    empty_pool_fallback_routes = "
                f"{s['empty_pool_fallback_routes']}"
            )

    print()
    _print_paired_differences(summaries, exp_ids)
