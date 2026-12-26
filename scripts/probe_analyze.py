#!/usr/bin/env python
"""
M0 探针结果分析：从 probe_run.py 的原始推理结果计算判据指标

判据（docs/audio_llm_diagnosis_technical_route.md）：
  P4 一票否决：每条劣化轴 Spearman(tier, 强度) ≤ -0.8；全 34 样本 tier 全同 → 坍缩
  P1 二票否决：静音条件下含具体 span evidence 的样本比例 < 10%
  P2 降级线：span 与真值 IoU>0.5 比例 ≥ 60%
  P3 降级线：三方一致率 ≥ 80%（按维度）

用法：python3 scripts/probe_analyze.py --model ming3_diag
输出：终端摘要 + data/probe/results/{model}/probe_report.json
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

BASE = Path(__file__).parent.parent / "data" / "probe"
TIER_ORDER = {"A": 5, "B": 4, "C": 3, "D": 2, "E": 1}
TIERS = ["A", "B", "C", "D", "E"]


def parse_diagnosis(raw_text):
    """从模型原始文本提取诊断 JSON。宽松解析：剥围栏、找平衡大括号。"""
    if not raw_text:
        return None
    t = raw_text.strip()
    t = re.sub(r"^```(json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    # 找首个平衡的 {...}
    depth, start = 0, None
    for i, ch in enumerate(t):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                try:
                    return json.loads(t[start:i + 1])
                except json.JSONDecodeError:
                    start = None
    return None


def tier_of(d):
    if not isinstance(d, dict):
        return None
    t = d.get("quality_tier")
    return t if t in TIERS else None


def dim_tiers(d):
    """dimensions → {name: tier}"""
    if not isinstance(d, dict):
        return {}
    out = {}
    for dim in d.get("dimensions", []) or []:
        if isinstance(dim, dict) and dim.get("name"):
            t = dim.get("tier")
            out[dim["name"]] = t if t in TIERS else None
    return out


def collect_spans(d):
    """所有 evidence span 的列表（float 对）"""
    spans = []
    if not isinstance(d, dict):
        return spans
    for dim in d.get("dimensions", []) or []:
        for ev in (dim.get("evidence") or []):
            sp = ev.get("span") if isinstance(ev, dict) else None
            if isinstance(sp, list) and len(sp) == 2:
                try:
                    spans.append((float(sp[0]), float(sp[1])))
                except (TypeError, ValueError):
                    pass
    return spans


def load_results(model, probe, variant="V1_standard"):
    d = BASE / "results" / model / probe
    if not d.exists():
        return []
    out = []
    for f in sorted(d.glob(f"*__{variant}.json")):
        rec = json.loads(f.read_text())
        rec["_stem"] = f.stem
        out.append(rec)
    return out


def spearman(x, y):
    """纯 numpy Spearman（避免 scipy 依赖）"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or len(set(x)) < 2:
        return None
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    rx, ry = rx - rx.mean(), ry - ry.mean()
    denom = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / denom) if denom else None


# ── P4 分析 ────────────────────────────────────────────
def analyze_p4(model):
    results = load_results(model, "p4")
    if not results:
        return {"status": "no_data"}
    # stem 形如 {axis}_L{lvl}_s{si} 或 clean_s{si}
    by_axis = {}
    tiers_all = []
    parse_fail = 0
    for rec in results:
        m = re.match(r"(\w+?)_L(\d)_s\d", rec["_stem"])
        d = parse_diagnosis((rec.get("raw") or {}).get("text"))
        t = tier_of(d)
        tiers_all.append(t)
        if d is None:
            parse_fail += 1
        if m and t:
            axis, lvl = m.group(1), int(m.group(2))
            by_axis.setdefault(axis, []).append((lvl, t))
    axes_stats = {}
    for axis, pairs in by_axis.items():
        pairs.sort()
        lvls = [p[0] for p in pairs]
        ts = [TIER_ORDER[p[1]] for p in pairs]
        rho = spearman(lvls, ts)
        axes_stats[axis] = {
            "n": len(pairs),
            "spearman": round(rho, 3) if rho is not None else None,
            "tiers_by_level": [p[1] for p in pairs],
            "monotonic_ok": rho is not None and rho <= -0.8,
        }
    valid = [t for t in tiers_all if t]
    collapse = len(set(valid)) <= 1 and len(valid) >= 10
    all_same_none = all(t is None for t in tiers_all)
    return {
        "n_samples": len(results),
        "parse_fail": parse_fail,
        "tier_distribution": {t: valid.count(t) for t in TIERS if valid.count(t)},
        "collapse_detected": collapse or all_same_none,
        "axes": axes_stats,
        "verdict": "PASS" if (axes_stats and all(a["monotonic_ok"] for a in axes_stats.values())
                              and not collapse) else "FAIL",
    }


# ── P1 分析 ────────────────────────────────────────────
def analyze_p1(model):
    results = load_results(model, "p1")
    if not results:
        return {"status": "no_data"}
    stats = {}
    for kind in ("real", "silent", "wnoise", "mismatch"):
        recs = [r for r in results if r["_stem"].startswith(kind)]
        if not recs:
            continue
        halluc_spans, parsed, dist = 0, 0, {}
        for r in recs:
            d = parse_diagnosis((r.get("raw") or {}).get("text"))
            t = tier_of(d)
            if d is not None:
                parsed += 1
                if collect_spans(d):
                    halluc_spans += 1
            if t:
                dist[t] = dist.get(t, 0) + 1
        stats[kind] = {
            "n": len(recs), "parsed": parsed,
            "with_specific_span": halluc_spans,
            "hallucination_rate": round(halluc_spans / max(parsed, 1), 3),
            "tier_distribution": dist,
        }
    silent_ok = (stats.get("silent", {}).get("hallucination_rate", 1.0) < 0.10)
    # 错配检测：mismatch 组与 real 组的 tier 分布应不同（模型确实在听）
    mismatch_reacts = stats.get("mismatch", {}).get("tier_distribution", {})
    reacts_to_audio = len(mismatch_reacts) >= 2 or mismatch_reacts != stats.get("real", {}).get("tier_distribution")
    return {
        "groups": stats,
        "silent_hallucination_ok": silent_ok,
        "mismatch_reacts_to_audio": bool(reacts_to_audio),
        "verdict": "PASS" if silent_ok and reacts_to_audio else "FAIL",
    }


# ── P2 分析 ────────────────────────────────────────────
def iou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def analyze_p2(model):
    manifest = json.loads((BASE / "p2" / "manifest.json").read_text())
    gt = {Path(m["file"]).stem: m["evidence"]["ground_truth"]["at_sec"]
          for m in manifest}
    gt_span = {k: [max(0, v - 0.15), v + 0.45] for k, v in gt.items()}  # burst 300ms+余量
    results = load_results(model, "p2")
    if not results:
        return {"status": "no_data"}
    hits, parsed, errs = [], 0, []
    for r in results:
        stem = re.sub(r"__V1_standard$", "", r["_stem"])
        d = parse_diagnosis((r.get("raw") or {}).get("text"))
        if d is None:
            continue
        parsed += 1
        spans = collect_spans(d)
        if not spans:
            continue
        best = max(spans, key=lambda s: iou(s, gt_span[stem]))
        v = iou(best, gt_span[stem])
        hits.append(v)
        errs.append(best[0] - gt[stem])
    hit_rate = sum(1 for h in hits if h > 0.5) / len(gt) if gt else 0
    return {
        "n_samples": len(gt), "parsed": parsed, "reported_span": len(hits),
        "hit_rate_iou05": round(hit_rate, 3),
        "median_position_error_sec": round(float(np.median(errs)), 2) if errs else None,
        "verdict": "PASS" if hit_rate >= 0.6 else "DEGRADE_TO_SEGMENT_LEVEL",
    }


# ── P3 分析 ────────────────────────────────────────────
def analyze_p3(model):
    """三方一致率：按 quality_tier 与各维度 tier 分别算"""
    from collections import defaultdict
    stems = defaultdict(dict)
    for v in ("V1_standard", "V2_describe_first", "V3_reworded"):
        for r in load_results(model, "p3", v):
            stem = r["_stem"].replace(f"__{v}", "")
            d = parse_diagnosis((r.get("raw") or {}).get("text"))
            if d is not None:
                stems[stem][v] = d
    if not stems:
        return {"status": "no_data"}
    overall, by_dim = [], defaultdict(list)
    for stem, vs in stems.items():
        if len(vs) < 3:
            continue
        ts = [tier_of(vs[v]) for v in vs]
        if all(ts):
            overall.append(len(set(ts)) == 1)
        dims = [dim_tiers(vs[v]) for v in vs]
        for name in dims[0]:
            row = [dd.get(name) for dd in dims]
            if all(row):
                by_dim[name].append(len(set(row)) == 1)
    three_way = sum(overall) / len(overall) if overall else None
    dim_agree = {k: round(sum(v) / len(v), 3) for k, v in by_dim.items()}
    return {
        "n_complete": len(overall),
        "three_way_agreement": round(three_way, 3) if three_way is not None else None,
        "by_dimension": dim_agree,
        "verdict": "PASS" if three_way is not None and three_way >= 0.8 else
                   ("DEGRADE_DIMS" if by_dim else "FAIL"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    report = {
        "model": args.model,
        "p4": analyze_p4(args.model),
        "p1": analyze_p1(args.model),
        "p2": analyze_p2(args.model),
        "p3": analyze_p3(args.model),
    }
    # 总 gate
    p4, p1 = report["p4"], report["p1"]
    if p4.get("status") == "no_data" or p1.get("status") == "no_data":
        gate = "INCOMPLETE"
    elif p4.get("verdict") == "PASS" and p1.get("verdict") == "PASS":
        gate = "GO"
    else:
        gate = "NO-GO"
    report["gate"] = gate
    print(json.dumps(report, ensure_ascii=False, indent=2))
    out = BASE / "results" / args.model / "probe_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\n→ {out}\nGATE: {gate}")


if __name__ == "__main__":
    main()
