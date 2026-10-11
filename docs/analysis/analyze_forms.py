"""Plan 7.1 per-morphology analysis + 7.3 significance tests.

Per-image morphology labels come from PRISM.system.shape_rules.morphology_bucket
applied to the whole input mask (the analyst-attached taxonomy the plan
requires; thresholds are the ones frozen for I4's rule table). Everything
else is read from archived run artifacts -- no re-planning.

Outputs:
1. bucket table (n per bucket, E00 selection mix per bucket)
2. open-loop H2 per bucket: E00 vs E01/E05/E06 coverage
3. closed-loop per bucket: acceptance + residual (primary, perturbation)
4. 7.3 Wilcoxon signed-rank on scene-group-aggregated paired differences,
   Holm-corrected over the pre-registered comparison family
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

REPO = Path("/070054/PRISM")
MASK_ROOT = REPO / "data" / "mask_64B"


def load_rows(path: Path) -> List[Dict[str, object]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def latest_run(experiment: str, root: Path) -> Optional[Path]:
    base = root / experiment / "runs"
    if not base.is_dir():
        return None
    finished = [r for r in sorted(base.iterdir()) if (r / "per_image.csv").is_file()]
    return finished[-1] if finished else None


def bucket_labels() -> Dict[str, str]:
    """Dominant morphology label per image.

    The bucket function is designed for single targets (the I4 frozen
    taxonomy), so images are labelled at the granularity the planner
    actually works on: every actionable target (the planner's own
    deterministic target formation, E00 settings) is bucketed and the
    image label is the area-weighted dominant bucket.
    """

    import sys
    sys.path.insert(0, "/070054")
    from PIL import Image

    from PRISM.runtime.config_loader import resolve_experiment
    from PRISM.system.shape_rules import morphology_bucket
    from PRISM.utils.skeleton import _route_source_components

    settings = resolve_experiment("E00", REPO / "config").settings
    labels: Dict[str, str] = {}
    for split in ("val", "test"):
        for png in sorted((MASK_ROOT / split).glob("*.png")):
            mask = np.asarray(Image.open(png).convert("L")) > 0
            if not mask.any():
                continue  # empty-input images carry no form
            targets = _route_source_components(mask.astype(np.uint8), settings)
            shares: Dict[str, float] = {}
            for target in targets:
                group = np.asarray(target["group_mask"], dtype=bool)
                if not group.any():
                    continue
                bucket = morphology_bucket(group)
                shares[bucket] = shares.get(bucket, 0.0) + float(group.sum())
            if shares:
                labels[f"{split}/{png.stem}"] = max(shares, key=shares.get)
    return labels


def _groups() -> Dict[str, str]:
    """Stem -> group id (scene groups are the resampling units)."""

    payload = json.loads((MASK_ROOT / "scene_groups.json").read_text(encoding="utf-8"))
    return {str(k).split("/")[-1]: str(v) for k, v in payload["groups"].items()}


def _valid(rows, labels):
    stem_labels = {k.split("/")[-1]: v for k, v in labels.items()}
    out = []
    for r in rows:
        if r["stop_reason"] == "empty_input":
            continue
        stem = str(r["image_id"]).split("/")[-1]
        if stem in stem_labels:
            r = dict(r)
            r["image_id"] = stem
            r["_bucket"] = stem_labels[stem]
            out.append(r)
    return out


def group_diffs(rows_a, rows_b, key, labels, groups):
    """Paired differences aggregated to independent scene-group units."""

    ia = {str(r["image_id"]).split("/")[-1]: r for r in rows_a}
    ib = {str(r["image_id"]).split("/")[-1]: r for r in rows_b}
    per_group: Dict[str, List[float]] = {}
    for k in ia:
        if k not in ib:
            continue
        va, vb = ia[k].get(key), ib[k].get(key)
        if va in ("", None) or vb in ("", None):
            continue
        stem = k.split("/")[-1]
        gid = groups.get(stem, stem)
        per_group.setdefault(gid, []).append(float(va) - float(vb))
    return np.array([float(np.mean(v)) for v in per_group.values()]) if per_group else None


def wilcoxonholm(tests):
    """tests: list of (name, diffs). Holm over the family."""

    from scipy.stats import wilcoxon

    results = []
    raw = []
    for name, diffs in tests:
        if diffs is None or len(diffs) < 6 or np.allclose(diffs, 0.0):
            results.append((name, None, None, None, len(diffs) if diffs is not None else 0))
            continue
        stat, p = wilcoxon(diffs)
        raw.append((name, float(p), diffs))
        results.append((name, float(p), None, None, len(diffs)))
    m = len(raw)
    by_name = {n: p for n, p, _ in raw}
    ordered = sorted(raw, key=lambda t: t[1])
    adjusted = {}
    running = 0.0
    for i, (name, p, _) in enumerate(ordered):
        running = max(running, (m - i) * p)
        adjusted[name] = min(1.0, running)
    out = []
    for name, p, _, _, n in results:
        if p is None:
            out.append((name, None, None, None, n))
        else:
            diffs = next(d for n2, _, d in raw if n2 == name)
            med = float(np.median(diffs))
            out.append((name, p, adjusted[name], med, n))
    return out


def main() -> None:
    labels = bucket_labels()
    groups = _groups()
    from collections import Counter
    print("=== 7.1 形态分桶（192 张有效图，I4 同款冻结口径）===")
    print(Counter(labels.values()))
    print()

    # -- open-loop H2 per bucket ------------------------------------------
    e00 = load_rows(latest_run("E00", REPO / "results") / "per_image.csv")
    e00_by = {r["image_id"]: r for r in e00}
    print("=== H2 开环分层：coverage（E00 vs 单族臂，逐桶均值，配对胜:负）===")
    header = f"{'bucket':<12}{'n':>4} | " + " | ".join(
        f"{name:>18}" for name in ("E00 cov", "vs E01", "vs E05", "vs E06"))
    print(header)
    for bucket in ("compact", "thin", "fragmented", "mixed"):
        ids = [k for k, v in labels.items() if v == bucket]
        e00_cov = [float(e00_by[i]["coverage"]) for i in ids if i in e00_by]
        row = [f"{bucket:<12}{len(ids):>4} | {np.mean(e00_cov):>18.4f}"]
        for other in ("E01", "E05", "E06"):
            run = latest_run(other, REPO / "results")
            rows = {r["image_id"]: r for r in load_rows(run / "per_image.csv")}
            pairs = [(float(e00_by[i]["coverage"]), float(rows[i]["coverage"]))
                     for i in ids if i in e00_by and i in rows]
            if not pairs:
                row.append(f"{'—':>18}")
                continue
            oc = np.mean([p[1] for p in pairs])
            wins = sum(1 for a, b in pairs if a > b + 1e-9)
            losses = sum(1 for a, b in pairs if b > a + 1e-9)
            row.append(f"{oc:>8.4f} ({wins}:{losses})")
        print(" | ".join(row))
    print()

    # -- E00 selection mix per bucket (from I1 loop run round-0) ----------
    i1_run = latest_run("I1", REPO / "results" / "loop")
    i1_round = load_rows(i1_run / "per_round.csv")
    import ast
    stem_labels = {k.split("/")[-1]: v for k, v in labels.items()}
    prim_by_image: Dict[str, Dict[str, int]] = {}
    for r in i1_round:
        if r["round_index"] in ("0", 0):
            stem = str(r["image_id"]).split("/")[-1]
            prim_by_image[stem] = ast.literal_eval(r["primitive_counts"])
    print("=== E00 原语选择分布（逐桶，路线占比%）===")
    print(f"{'bucket':<12}{'branch%':>9}{'contour%':>9}{'area%':>8}{'area_swept%':>12}{'routes':>8}")
    for bucket in ("compact", "thin", "fragmented", "mixed"):
        ids = [k.split("/")[-1] for k, v in labels.items()
               if v == bucket and k.split("/")[-1] in prim_by_image]
        counts = {"branch_sweep": 0, "contour_follow": 0, "area_sweep": 0}
        for i in ids:
            for k, v in prim_by_image[i].items():
                key = k if k in counts else ("area_sweep" if "sweep" in k and k != "branch_sweep" else k)
                counts[key] = counts.get(key, 0) + int(v)
        total = sum(counts.values())
        if not total:
            print(f"{bucket:<12}{'—':>9}")
            continue
        print(f"{bucket:<12}"
              f"{100*counts['branch_sweep']/total:>8.1f}%"
              f"{100*counts['contour_follow']/total:>8.1f}%"
              f"{100*counts['area_sweep']/total:>7.1f}%"
              f"{'':>12}{total:>8}")
    print()

    # -- closed-loop per bucket -------------------------------------------
    for tag, suffix in (("主模型", ""), ("7.2 扰动", "-perturb")):
        print(f"=== 闭环分层（{tag}）：验收% / 残留%（逐桶）===")
        arms = ["A4", "I2", "I3", "I4", "FULL"]
        data = {}
        for arm in arms:
            run = latest_run(arm + suffix, REPO / "results" / "loop")
            if run is None:
                continue
            data[arm] = _valid(load_rows(run / "per_image.csv"), labels)
        print(f"{'bucket':<12}" + "".join(f"{a:>16}" for a in arms))
        for bucket in ("compact", "thin", "fragmented", "mixed"):
            cells = [f"{bucket:<12}"]
            for arm in arms:
                rows = data.get(arm)
                if rows is None:
                    cells.append(f"{'—':>16}")
                    continue
                sub = [r for r in rows if r["_bucket"] == bucket]
                if not sub:
                    cells.append(f"{'—':>16}")
                    continue
                acc = 100 * np.mean([r["accepted"] == "True" for r in sub])
                res = 100 * np.mean([float(r["final_residual_ratio"]) for r in sub])
                cells.append(f"{acc:>6.1f}/{res:>6.2f}")
            print("".join(cells))
        print()

    # -- 7.3 significance tests -------------------------------------------
    print("=== 7.3 Wilcoxon 符号秩（场景组聚合配对差，Holm 校正家族）===")
    loop = REPO / "results" / "loop"
    results_root = REPO / "results"

    def arm_rows(arm):
        run = latest_run(arm, loop)
        return _valid(load_rows(run / "per_image.csv"), labels) if run else None

    def open_rows(exp):
        return {r["image_id"]: r for r in load_rows(
            latest_run(exp, results_root) / "per_image.csv")}

    tests = []
    for other in ("E01", "E05", "E06"):
        a, b = open_rows("E00"), open_rows(other)
        shared = [k for k in a if k in b and k in labels]
        diffs = np.array([float(a[k]["coverage"]) - float(b[k]["coverage"]) for k in shared])
        per_group: Dict[str, List[float]] = {}
        for k, d in zip(shared, diffs):
            gid = groups.get(k.split("/")[-1], k)
            per_group.setdefault(gid, []).append(d)
        g = np.array([np.mean(v) for v in per_group.values()])
        tests.append((f"H2 开环 coverage E00−{other} (n={len(g)})", g))

    i2, a4 = arm_rows("I2"), arm_rows("A4")
    full = arm_rows("FULL")
    for key, label in (("final_residual_ratio", "残留比"),):
        tests.append((f"H3 主模型 {label} I2−A4 (n={len(group_diffs(i2, a4, key, labels, groups))})",
                      group_diffs(i2, a4, key, labels, groups)))
    i2p, a4p = arm_rows("I2-perturb"), arm_rows("A4-perturb")
    tests.append((f"H3 扰动 残留比 I2−A4 (n={len(group_diffs(i2p, a4p, 'final_residual_ratio', labels, groups))})",
                  group_diffs(i2p, a4p, "final_residual_ratio", labels, groups)))
    tests.append((f"H4 主模型 残留比 FULL−I2 (n={len(group_diffs(full, i2, 'final_residual_ratio', labels, groups))})",
                  group_diffs(full, i2, "final_residual_ratio", labels, groups)))
    tests.append((f"H4 主模型 时间 FULL−I2 (n={len(group_diffs(full, i2, 'cumulative_time_s', labels, groups))})",
                  group_diffs(full, i2, "cumulative_time_s", labels, groups)))
    i2s = _valid(load_rows(latest_run("I2-sensitivity", loop) / "per_image.csv"), labels)
    fs = _valid(load_rows(latest_run("FULL-sensitivity", loop) / "per_image.csv"), labels)
    tests.append((f"7.4 敏感性 残留比 FULL−I2 (n={len(group_diffs(fs, i2s, 'final_residual_ratio', labels, groups))})",
                  group_diffs(fs, i2s, "final_residual_ratio", labels, groups)))

    for name, p, p_adj, med, n in wilcoxonholm(tests):
        if p is None:
            print(f"  {name}: 不可检验（组单元不足或差值全零）")
        else:
            print(f"  {name}: p={p:.2e}  Holm p={p_adj:.3f}  组中位差={med:+.5f}  →{'显著' if p_adj < 0.05 else '不显著'}")


if __name__ == "__main__":
    main()
