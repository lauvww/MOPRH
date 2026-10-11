"""Closed-loop result analysis (H3/H4 + 7.4 sensitivity + 7.2 perturbation).

Read-only over results/loop/. Usage:
``python /tmp/opencode/analyze_loop.py``
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

RESULTS = Path("/070054/PRISM/results/loop")
ARMS = ["I1", "I2", "I3", "I4", "X2", "FULL", "A1", "A2", "A3", "A4"]
SENSITIVITY_ARMS = ["FULL", "I2", "A4"]
PERTURB_ARMS = ["A4", "I2", "I3", "I4", "X2", "FULL", "A2", "A3"]
SCENE_GROUPS_PATH = Path("/070054/PRISM/data/mask_64B/scene_groups.json")
LOWER_IS_BETTER = {"final_residual_ratio", "cumulative_time_s", "rounds",
                   "final_true_residual_px", "gt_residual_ratio"}


def latest_run(arm: str) -> Optional[Path]:
    root = RESULTS / arm / "runs"
    if not root.is_dir():
        return None
    finished = [r for r in sorted(root.iterdir()) if (r / "per_image.csv").is_file()]
    return finished[-1] if finished else None


def load(arm: str) -> Optional[List[Dict[str, object]]]:
    run = latest_run(arm)
    if run is None:
        return None
    with (run / "per_image.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _num(rows, key):
    return np.array([float(r[key]) for r in rows if r.get(key) not in ("", None)])


def _arm_summary(rows):
    valid = [r for r in rows if r["stop_reason"] != "empty_input"]
    accepted = sum(1 for r in valid if r["accepted"] == "True")
    errors = sum(1 for r in valid if r["error_completion"] == "True")
    rounds = _num(valid, "rounds")
    time_s = _num(valid, "cumulative_time_s")
    residual_ratio = _num(valid, "final_residual_ratio")
    gt_ratio = _num(valid, "gt_residual_ratio")
    return {
        "n": len(valid),
        "acceptance_rate": accepted / len(valid) if valid else 0.0,
        "error_completions": errors,
        "mean_rounds": float(rounds.mean()) if rounds.size else 0.0,
        "mean_residual_ratio": float(residual_ratio.mean()) if residual_ratio.size else 0.0,
        "mean_gt_residual_ratio": float(gt_ratio.mean()) if gt_ratio.size else 0.0,
        "total_time_s": float(time_s.sum()) if time_s.size else 0.0,
    }


def paired(rows_a, rows_b, key):
    index_a = {r["image_id"]: r for r in rows_a}
    index_b = {r["image_id"]: r for r in rows_b}
    shared = [k for k in index_a if k in index_b]
    diffs = []
    for k in shared:
        va, vb = index_a[k].get(key), index_b[k].get(key)
        if va in ("", None) or vb in ("", None):
            continue
        diffs.append(float(va) - float(vb))
    diffs = np.array(diffs)
    if diffs.size == 0:
        return None
    lower_better = key in LOWER_IS_BETTER
    a_better = (diffs < -1e-9) if lower_better else (diffs > 1e-9)
    b_better = (diffs > 1e-9) if lower_better else (diffs < -1e-9)
    return {
        "n": int(diffs.size),
        "mean": float(diffs.mean()),
        "wins_a": int(a_better.sum()),
        "wins_b": int(b_better.sum()),
        "ties": int((np.abs(diffs) <= 1e-9).sum()),
    }


def _scene_groups() -> Dict[str, str]:
    if not SCENE_GROUPS_PATH.is_file():
        return {}
    payload = json.loads(SCENE_GROUPS_PATH.read_text(encoding="utf-8"))
    groups = payload.get("groups", payload)
    if isinstance(groups, dict):
        return {str(k): str(v) for k, v in groups.items()}
    mapping: Dict[str, str] = {}
    for group_id, members in enumerate(groups):
        for image_id in members:
            mapping[str(image_id)] = str(group_id)
    return mapping


def grouped_bootstrap(rows, key, rounds=2000, seed=20261010):
    groups = _scene_groups()
    valid = [r for r in rows if r["stop_reason"] != "empty_input"]
    if key == "accepted":
        values = {r["image_id"]: (1.0 if r["accepted"] == "True" else 0.0) for r in valid}
    else:
        values = {r["image_id"]: float(r[key]) for r in valid
                  if r.get(key) not in ("", None)}
    if not values:
        return None
    if groups:
        buckets: Dict[str, List[float]] = {}
        for image_id, value in values.items():
            stem = image_id.split("/")[-1]
            buckets.setdefault(groups.get(stem, stem), []).append(value)
        unit_values = [float(np.mean(v)) for v in buckets.values()]
    else:
        unit_values = list(values.values())
    rng = np.random.default_rng(seed)
    n = len(unit_values)
    if n == 0:
        return None
    means = np.array([float(np.mean(rng.choice(unit_values, size=n, replace=True)))
                      for _ in range(rounds)])
    return {
        "point": float(np.mean(unit_values)),
        "lo": float(np.percentile(means, 2.5)),
        "hi": float(np.percentile(means, 97.5)),
        "units": n,
    }


def _arm_recovery(rows):
    valid = [r for r in rows if r["stop_reason"] != "empty_input"]
    failed = [r for r in valid if r.get("execution_failure") == "True"]
    if not failed:
        return 0.0, 0
    recovered = sum(1 for r in failed if r["accepted"] == "True")
    return recovered / len(failed), len(failed)


def report() -> str:
    lines: List[str] = []
    data = {arm: load(arm) for arm in ARMS}
    lines.append("=== 闭环语料结果（主去污模型）===")
    lines.append(f"{'arm':<6}{'n':>5}{'acc%':>8}{'err':>5}{'rounds':>8}"
                 f"{'resid%':>9}{'GT-resid%':>11}{'time_s':>10}")
    for arm in ARMS:
        rows = data.get(arm)
        if rows is None:
            continue
        s = _arm_summary(rows)
        lines.append(f"{arm:<6}{s['n']:>5}{100*s['acceptance_rate']:>7.1f}%"
                     f"{int(s['error_completions']):>5}{s['mean_rounds']:>8.2f}"
                     f"{100*s['mean_residual_ratio']:>8.2f}%"
                     f"{100*s['mean_gt_residual_ratio']:>10.2f}%"
                     f"{s['total_time_s']:>10.0f}")
    for anchor in ("FULL", "I2", "A4"):
        rows = data.get(anchor)
        if rows is None:
            continue
        for arm in ARMS:
            if arm == anchor or data.get(arm) is None:
                continue
            for key, label in (("final_residual_ratio", "残留比"),
                               ("cumulative_time_s", "累计时间"),
                               ("rounds", "轮数")):
                stats = paired(rows, data[arm], key)
                if stats:
                    lines.append(f"  {anchor} vs {arm:<4} {label}: mean diff {stats['mean']:+.4f} "
                                 f"({anchor}胜 {stats['wins_a']} / {arm}胜 {stats['wins_b']} / 平 {stats['ties']})")
        lines.append("")
    lines.append("=== 场景组 bootstrap 95% CI（验收率 / 平均最终残留比）===")
    for arm in ARMS:
        rows = data.get(arm)
        if rows is None:
            continue
        acc = grouped_bootstrap(rows, "accepted")
        res = grouped_bootstrap(rows, "final_residual_ratio")
        if acc and res:
            lines.append(f"{arm:<6} acc={100*acc['point']:.1f}% [{100*acc['lo']:.1f}, {100*acc['hi']:.1f}]  "
                         f"resid={100*res['point']:.2f}% [{100*res['lo']:.2f}, {100*res['hi']:.2f}]  (units={acc['units']})")
    lines.append("")
    lines.append("=== 7.4 去污模型敏感性（关键对比复跑）===")
    for arm in SENSITIVITY_ARMS:
        rows = load(f"{arm}-sensitivity")
        if rows is None:
            continue
        s = _arm_summary(rows)
        lines.append(f"{arm+'-sens':<14} acc={100*s['acceptance_rate']:.1f}% "
                     f"rounds={s['mean_rounds']:.2f} resid={100*s['mean_residual_ratio']:.2f}% "
                     f"time={s['total_time_s']:.0f}s")
    for key in ("final_residual_ratio", "cumulative_time_s"):
        for arm in SENSITIVITY_ARMS:
            base, sens = data.get(arm), load(f"{arm}-sensitivity")
            if base is None or sens is None:
                continue
            stats = paired(sens, base, key)
            if stats:
                lines.append(f"  sensitivity vs primary [{arm}] {key}: mean diff "
                             f"{stats['mean']:+.4f} (sens 胜 {stats['wins_a']} / primary 胜 {stats['wins_b']})")
    return "\n".join(lines)


def report_perturb() -> str:
    lines = ["", "=== 7.2 扰动场景（每轮 70% 执行预算中断）==="]
    lines.append(f"{'arm':<6}{'n':>5}{'acc%':>8}{'resid%':>9}{'GT-res%':>9}"
                 f"{'rounds':>8}{'interrupted':>13}{'recovery%':>11}{'time_s':>10}")
    data = {}
    for arm in PERTURB_ARMS:
        rows = load(f"{arm}-perturb")
        if rows is None:
            continue
        data[arm] = rows
        s = _arm_summary(rows)
        recov, nfail = _arm_recovery(rows)
        lines.append(f"{arm:<6}{s['n']:>5}{100*s['acceptance_rate']:>7.1f}%"
                     f"{100*s['mean_residual_ratio']:>8.2f}%"
                     f"{100*s['mean_gt_residual_ratio']:>8.2f}%"
                     f"{s['mean_rounds']:>8.2f}"
                     f"{nfail:>13}{100*recov:>10.1f}%"
                     f"{s['total_time_s']:>10.0f}")
    for anchor in ("FULL", "I2", "A4"):
        if anchor not in data:
            continue
        for arm in PERTURB_ARMS:
            if arm == anchor or arm not in data:
                continue
            for key, label in (("final_residual_ratio", "残留比"),
                               ("cumulative_time_s", "累计时间")):
                stats = paired(data[anchor], data[arm], key)
                if stats:
                    lines.append(f"  {anchor} vs {arm:<4} {label}: mean diff {stats['mean']:+.4f} "
                                 f"({anchor}胜 {stats['wins_a']} / {arm}胜 {stats['wins_b']} / 平 {stats['ties']})")
    acc_lines = []
    for arm in PERTURB_ARMS:
        if arm in data:
            acc = grouped_bootstrap(data[arm], "accepted")
            if acc:
                acc_lines.append(f"{arm:<6} acc={100*acc['point']:.1f}% [{100*acc['lo']:.1f}, {100*acc['hi']:.1f}]")
    if acc_lines:
        lines.append("")
        lines.extend(acc_lines)
    return "\n".join(lines)


if __name__ == "__main__":
    print(report())
    try:
        print(report_perturb())
    except Exception as exc:
        print(f"perturb section unavailable: {exc}")
