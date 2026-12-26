#!/usr/bin/env python
"""E-Model 参数拟合：主观 MOS → Ie / Bpl / R→MOS 映射曲线。

流程（docs/quality_access/09、10 号文档阶段4）：
  1. 读 4 个标定实验的全部已完成会话（data/subjective/experiments/*/sessions/*.json）
  2. 应用剔除规则（平台 listener_flags + 隐藏 QC clean 漂移监控）
  3. 按曲线 × 丢包率聚合 MOS（均值 ± 95%CI）
  4. P.833 反变换：MOS → R（G.107 Annex B.4 / Appendix I 的三次方程解析解）
  5. 非线性最小二乘拟合每条曲线的 Ie、Bpl：
        Ie-eff(Ppl) = Ie + (95 − Ie) · Ppl / (Ppl/BurstR + Bpl),  BurstR=1（均匀丢包）
  6. 验收表（10 号文档 §四）

用法：
  .venv/bin/python scripts/fit_emodel_mapping.py [--exclude L1,L2] [--json out.json]
"""

import argparse
import glob
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit, least_squares

ROOT = Path(__file__).resolve().parent.parent
SESS = ROOT / "data" / "subjective" / "experiments"

EXPS = {
    # 第一轮：均匀丢包（BurstR=1）
    "28f4ed2c-3caf-4737-8f8d-58402597ffb6": ("pkt2_b1_z", "2ms包·补零"),
    "c4aabe6b-f88b-4a40-b43f-8c95b3a57c9a": ("pkt10_b1_z", "10ms包·补零"),
    "43b820e4-24a1-42c0-951d-96ffc420ce8f": ("pkt10_b1_d", "10ms包·前移"),
    "dda0a85e-e8f1-4fdf-bc4b-587ded85b136": ("pkt2_b1_d", "2ms包·前移"),
    # 第二轮：突发深度扫描（10ms包·补零·连续丢 N 包）
    "e825eb5d-2df4-45f9-9a44-cb03a3627377": ("pkt10_b2", "深度2包"),
    "d0fff05b-5535-410a-b34d-588dd04c8310": ("pkt10_b4", "深度4包"),
    "2fa41345-6b7b-4113-8786-78ab608b303f": ("pkt10_b8", "深度8包"),
    # 第二轮：突发密度扫描（深度8包窗·ρ=50/25%）
    "5708fbc4-5a98-409e-8fc9-7ec48857ecc1": ("pkt10_b8d50", "密度50%"),
    "c25a02b9-6c29-4d71-aca1-45fc74a356a3": ("pkt10_b8d25", "密度25%"),
    # 第二轮：音乐域（纯mos与第一轮方法一致；两次重建史：去16k语音锚→去全局参考）
    "bfac0e00-55f3-4564-9cb8-b92bf68c9e59": ("music10_z", "音乐·补零"),
    "3372c4e2-e746-49c8-9c34-4c51a151270d": ("music10_d", "音乐·前移"),
}

LOSSES = [0, 0.1, 0.2, 0.5, 1, 2, 5, 10]   # 编码×0.01 后的实际丢包率%


# ── G.107 Annex B：R → MOS 正变换与 MOS → R 反变换 ──────────────
def r_to_mos(R: float) -> float:
    """G.107 B-4（窄带会话口径）。R<=0 → 1.0；R>=100 → 4.5。"""
    if R <= 0:
        return 1.0
    if R >= 100:
        return 4.5
    return 1 + 0.035 * R + R * (R - 60) * (100 - R) * 7e-6


def mos_to_r(mos: float) -> float:
    """P.833 / G.107 Appendix I 反变换：解三次方程
        7e-6·R³ − 0.00112·R² + 0.007·R + (MOS − 1) = 0
    （B-4: MOS = 1 + 0.035R + 7e-6·R(R−60)(100−R) 移项而来）
    取 [0,100] 内的根（B-4 在该区间单调）。"""
    if mos <= 1.0:
        return 0.0
    if mos <= r_to_mos(8.0):   # B-4 在 R≈8 以下极平（MOS≈0.99~1.0），反解歧义，钳到 0
        return 0.0
    if mos >= 4.5:
        return 100.0
    a, b, c, d = 7e-6, -0.00112, 0.007, mos - 1.0
    # 标准三次求根
    p = c / a - b * b / (3 * a * a)
    q = 2 * b ** 3 / (27 * a ** 3) - b * c / (3 * a * a) + d / a
    disc = (q / 2) ** 2 + (p / 3) ** 3
    if disc >= 0:
        sq = math.sqrt(disc)
        r1 = math.cbrt(-q / 2 + sq) + math.cbrt(-q / 2 - sq)
        roots = [r1 - b / (3 * a)]
    else:
        # 三实根，取三角法
        rr = math.sqrt(-(p ** 3) / 27)
        phi = math.acos(max(-1, min(1, -q / (2 * rr))))
        m = 2 * math.sqrt(-p / 3)
        roots = [m * math.cos((phi + 2 * math.pi * k) / 3) - b / (3 * a) for k in range(3)]
    valid = [r for r in roots if -1e-6 <= r <= 100 + 1e-6]
    if not valid:
        return None
    return max(valid)


# ── E-Model 丢包项 ────────────────────────────────────────────
def ie_eff(Ppl, Ie, Bpl, BurstR=1.0):
    return Ie + (95.0 - Ie) * Ppl / (Ppl / BurstR + Bpl)


def fit_curve(losses, mos_means, mos_cis=None):
    """拟合单条曲线的 (Ie, Bpl)。Ro 用 93.2 固定；R = 93.2 − Ie-eff。"""
    # MOS → R
    Rs, Ps = [], []
    for L, m in zip(losses, mos_means):
        R = mos_to_r(m)
        if R is not None:
            Rs.append(R)
            Ps.append(L)
    Rs = np.array(Rs)
    Ps = np.array(Ps)

    def resid(params):
        Ie, Bpl = params
        R_pred = 93.2 - ie_eff(Ps, Ie, abs(Bpl) + 0.1)
        return R_pred - Rs

    sol = least_squares(resid, x0=[5.0, 8.0], bounds=([-20, 0.1], [95, 100]))
    Ie, Bpl = sol.x
    # 参数协方差 → 95%CI
    J = sol.jac
    try:
        cov = np.linalg.inv(J.T @ J) * (np.sum(sol.fun ** 2) / max(1, len(Rs) - 2))
        ci = 1.96 * np.sqrt(np.diag(cov))
    except Exception:
        ci = [float("nan")] * 2
    # 拟合 RMSE（MOS 域）
    kept_means = [m for L, m in zip(losses, mos_means) if L in set(Ps)]
    mos_pred = [r_to_mos(93.2 - ie_eff(L, Ie, abs(Bpl) + 0.1)) for L in Ps]
    rmse = float(np.sqrt(np.mean((np.array(mos_pred) - np.array(kept_means)) ** 2)))
    return {
        "Ie": round(float(Ie), 2), "Ie_ci": round(float(ci[0]), 2),
        "Bpl": round(float(abs(Bpl) + 0.1), 2), "Bpl_ci": round(float(ci[1]), 2),
        "rmse_mos": round(rmse, 3), "n_points": len(Ps),
    }


def load_all(exclude):
    """读全部会话，返回 curve -> loss -> [scores]（含跨听音人）"""
    curves = defaultdict(lambda: defaultdict(list))
    qc_clean = defaultdict(list)  # listener -> [qc scores]
    for exp_id, (curve, _name) in EXPS.items():
        for p in glob.glob(str(SESS / exp_id / "sessions" / "*.json")):
            s = json.load(open(p))
            if not (s.get("ever_completed_at") or s.get("status") == "completed"):
                continue
            lid = s.get("listener_id")
            if lid in exclude:
                continue
            answers = {a["trial_index"]: a for a in s.get("answers", [])}
            for t in s.get("trials", []):
                a = answers.get(t["trial_index"])
                if not a or a.get("score") is None:
                    continue
                lbl = t["conditions"][0]["label"]
                if lbl.startswith("qc"):
                    qc_clean[lid].append(float(a["score"]))
                    continue
                # 兼容三种 condition_id: pkt10_b1_R100 / pkt10_b8d50_R050 / m10_b1_R100 / g711_R500
                m = re.match(r"(?:pkt\d+_b\d+(?:d\d+)?|m\d+_b\d+|g711)_R(\d+)", lbl)
                if not m:
                    continue
                # 编码约定: R后数字 × 0.01 = 丢包率%（R100=1%, R1000=10%）
                L = int(m.group(1)) / 100.0
                curves[curve if not lbl.startswith("g711") else "g711"][L].append(float(a["score"]))
    return curves, qc_clean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude", default="", help="逗号分隔要剔除的 listener_id")
    ap.add_argument("--json", default="", help="结果写出路径")
    args = ap.parse_args()
    exclude = {x.strip() for x in args.exclude.split(",") if x.strip()}

    curves, qc = load_all(exclude)
    n_listeners = len(qc)
    print(f"有效听音人: {n_listeners}（剔除: {sorted(exclude) or '无'}）")
    qc_mean = {k: round(float(np.mean(v)), 2) for k, v in qc.items()}
    print(f"QC 隐藏 clean 人均分: min={min(qc_mean.values())}, max={max(qc_mean.values())}")

    results = {"n_listeners": n_listeners, "excluded": sorted(exclude),
               "curves": {}, "g711": {}, "acceptance": {}}

    # 群体均值表
    print("\n各曲线群体 MOS（均值±95%CI）:")
    for c in ["pkt2_b1_z", "pkt2_b1_d", "pkt10_b1_z", "pkt10_b1_d", "g711"]:
        row = []
        for L in LOSSES:
            v = curves[c].get(L)
            if v:
                m = np.mean(v)
                ci = 1.96 * np.std(v) / math.sqrt(len(v))
                row.append(f"{L}%:{m:.2f}±{ci:.2f}(n={len(v)})")
        print(f"  [{c}]  " + "  ".join(row))

    # 拟合 4 条主曲线
    print("\n拟合结果 (Ro=93.2, BurstR=1):")
    for c in ["pkt2_b1_z", "pkt2_b1_d", "pkt10_b1_z", "pkt10_b1_d"]:
        pts = [(L, np.mean(curves[c][L])) for L in LOSSES if curves[c].get(L)]
        losses = [p[0] for p in pts]
        means = [p[1] for p in pts]
        fit = fit_curve(losses, means)
        results["curves"][c] = fit
        print(f"  {c}: Ie={fit['Ie']}±{fit['Ie_ci']}, Bpl={fit['Bpl']}±{fit['Bpl_ci']}, "
              f"RMSE={fit['rmse_mos']} MOS")

    # 验收判据
    z = results["curves"]
    acc = {}
    # 判据2: Ie(0丢包)≈0 —— 0% 点的 Ie-eff 应≈0
    for c, f in z.items():
        R0 = mos_to_r(np.mean(curves[c][0])) if curves[c].get(0) else None
        acc[f"Ie0_{c}"] = round(93.2 - R0, 2) if R0 is not None else None
    # 判据3: Bpl(补零) < Bpl(丢弃/前移)
    if "pkt2_b1_z" in z and "pkt2_b1_d" in z:
        acc["Bpl_z<d_2ms"] = z["pkt2_b1_z"]["Bpl"] < z["pkt2_b1_d"]["Bpl"]
    if "pkt10_b1_z" in z and "pkt10_b1_d" in z:
        acc["Bpl_z<d_10ms"] = z["pkt10_b1_z"]["Bpl"] < z["pkt10_b1_d"]["Bpl"]
    # 判据1: G.711 锚 Bpl vs 4.3
    g = [(L, np.mean(curves["g711"][L])) for L in [0, 0.5, 1, 2, 5] if curves["g711"].get(L)]
    if len(g) >= 4:
        gf = fit_curve([p[0] for p in g], [p[1] for p in g])
        results["g711"] = gf
        acc["g711_Bpl_vs_4.3"] = {"fitted": gf["Bpl"], "dev_pct": round(abs(gf["Bpl"] - 4.3) / 4.3 * 100, 1)}
    # 判据4: 平均 RMSE
    acc["mean_rmse"] = round(float(np.mean([f["rmse_mos"] for f in z.values()])), 3)
    results["acceptance"] = acc
    print("\n验收判据:")
    print(json.dumps(acc, ensure_ascii=False, indent=2))

    if args.json:
        Path(args.json).write_text(json.dumps(results, ensure_ascii=False, indent=2))
        print(f"\n结果已写入 {args.json}")


if __name__ == "__main__":
    main()
