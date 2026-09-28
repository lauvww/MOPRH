"""Cross-run comparison.

`compare_experiments` reads finished runs and prints a point-estimate
difference table (coverage, action points, execution length, repositions,
selection mix). It computes no verdict and stamps no PASS/FAIL: which run is
better is read off the table by the analyst.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional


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


_METRICS = [
    ("corpus_coverage", "coverage", 6),
    ("mean_image_coverage", "mean_img_cov", 6),
    ("action_points", "points", 0),
    ("segments", "segments", 0),
    ("route_internal_breaks", "breaks", 0),
    ("execution_length_px", "exec_len", 1),
]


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
        print(f"    selection_counts = {s.get('selection_counts', {})}")
