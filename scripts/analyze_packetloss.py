#!/usr/bin/env python
"""
音频丢包测评结果分析脚本（离线）

聚合两类输入，产出丢包-质量曲线与客-主相关性报告：
  1) 客观结果：/mos 任务导出的 *_results.xlsx（每行一个文件，列含 pesq/utmos/mos_pred/STOI/SISDR）
  2) 主观结果：/subjective 实验汇总 JSON（per_condition[label] = {mean,ci,...}）

两者通过 manifest.csv 的 condition_id 关联：
  - 客观：文件名 R20_random_zerofill__ref_001.wav → condition_id = R20_random_zerofill
  - 主观：实验 stimuli 的 label 设为 condition_id（提交实验时按 manifest 设置）

输出（写入 data/packetloss/analysis/）：
  objective_by_condition.csv   按条件聚合的客观指标（均值±标准差）
  subjective_by_condition.csv  按条件聚合的主观 MOS（来自平台导出）
  correlation.csv              客观指标 vs 主观 MOS 的相关系数/RMSE
  curves_组R.png               PLR→客观+主观曲线
  curves_组M.png               丢包模式→指标曲线
  curves_组P.png               PLC策略→指标曲线
  correlation_scatter.png      客-主散点图
  report.md                    文字结论汇总

用法：
  .venv/bin/python scripts/analyze_packetloss.py \
      --objective data/results/<task_id>_results.xlsx \
      --subjective-subj <subj_exp_id 或 导出的json文件> \
      --subjective-abx  <abx_exp_id 或 json文件>      (可选)

主观输入支持两种形式：
  a) 直接给实验汇总 JSON 文件路径（从 /subjective/experiments/{id}/results 导出）
  b) 给 experiment_id，脚本自动调用平台 API 拉取（需服务在本地运行 + 登录态）

若暂时只有客观结果，可省略 --subjective-*，脚本只产出客观曲线。
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "packetloss" / "manifest.csv"
OUT_DIR = ROOT / "data" / "packetloss" / "analysis"

# 客观 Excel 列名 → 统一指标名
OBJ_COL_MAP = {
    "pesq": "PESQ",
    "utmos": "UTMOS",
    "mos_pred": "NISQA",       # NISQA 的 MOS 预测
    "STOI": "STOI",
    "SISDR": "SI-SDR",
    "final_scores": "FinalScore",
}
OBJ_METRICS = list(OBJ_COL_MAP.values())


# ── 数据加载 ──────────────────────────────────────────
def load_manifest() -> pd.DataFrame:
    if not MANIFEST.exists():
        print(f"[错误] manifest 不存在: {MANIFEST}", file=sys.stderr)
        print("请先运行: .venv/bin/python scripts/inject_packetloss.py", file=sys.stderr)
        sys.exit(1)
    df = pd.read_csv(MANIFEST)
    # 平台导出的客观 Excel 文件名带 .wav 后缀，统一带后缀做关联
    df["file_wav"] = df["file"]
    if not df["file_wav"].iloc[0].endswith(".wav"):
        df["file_wav"] = df["file_wav"] + ".wav"
    return df


def load_objective(xlsx_path: Path) -> pd.DataFrame:
    """读 /mos 导出的 Excel，关联 manifest，返回每行带 condition_id/group 的客观指标表。"""
    if not xlsx_path or not xlsx_path.exists():
        print(f"[警告] 客观结果不存在: {xlsx_path}", file=sys.stderr)
        return pd.DataFrame()
    df = pd.read_excel(xlsx_path)
    # 兼容文件名列名（中文）
    fname_col = "文件名" if "文件名" in df.columns else df.columns[0]
    df = df.rename(columns={fname_col: "file_wav"})
    # 仅保留关心的指标列
    keep = {"file_wav"}
    for c in df.columns:
        if c in OBJ_COL_MAP:
            keep.add(c)
    df = df[[c for c in df.columns if c in keep]].copy()
    df = df.rename(columns=OBJ_COL_MAP)
    man = load_manifest()
    df = df.merge(man[["file_wav", "condition_id", "group", "plr_pct", "mode", "burst_ms", "plc", "src"]],
                  on="file_wav", how="left")
    unmatched = df[df["condition_id"].isna()]
    if len(unmatched):
        print(f"[警告] {len(unmatched)} 条客观结果未匹配到 manifest（文件名不在丢包集）:", file=sys.stderr)
        print("  " + ", ".join(unmatched["file_wav"].head(5).tolist()), file=sys.stderr)
    df = df.dropna(subset=["condition_id"])
    return df


def load_subjective_json(source: str) -> dict:
    """主观结果：接受 JSON 文件路径 或 experiment_id（调平台 API）。"""
    p = Path(source)
    if p.exists() and p.suffix == ".json":
        return json.loads(p.read_text(encoding="utf-8"))
    # 当作 experiment_id，尝试调 API
    return fetch_subjective_via_api(source)


def fetch_subjective_via_api(exp_id: str) -> dict:
    """通过平台 API 拉取主观汇总结果。需服务在本地运行且能用 admin 登录。"""
    import urllib.request, urllib.error
    base = os.environ.get("AUDIOMOS_API", "http://127.0.0.1:8002").rstrip("/")
    # 1) 登录拿 token（凭据从环境变量注入，勿硬编码——2026-12-08 评审修复）
    user = os.environ.get("AUDIOMOS_USER", "")
    pwd = os.environ.get("AUDIOMOS_PASS", "")
    if not pwd:
        print("[错误] 未设置 AUDIOMOS_PASS 环境变量（平台 admin 密码）", file=sys.stderr)
        sys.exit(1)
    login = json.dumps({"username": user, "password": pwd}).encode()
    req = urllib.request.Request(f"{base}/api/auth/login", data=login,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            tok = json.loads(r.read()).get("access_token")
    except Exception as e:
        print(f"[错误] 登录平台失败({base}): {e}", file=sys.stderr)
        print("  可改为直接传入导出的 JSON 文件路径", file=sys.stderr)
        sys.exit(1)
    # 2) 拉结果
    url = f"{base}/api/subjective/experiments/{exp_id}/results"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        print(f"[错误] 拉取主观结果失败: {e}", file=sys.stderr)
        sys.exit(1)


# ── 聚合 ─────────────────────────────────────────────
def aggregate_objective(obj_df: pd.DataFrame) -> pd.DataFrame:
    """按 condition_id 聚合客观指标（均值/标准差/n）。"""
    if obj_df.empty:
        return pd.DataFrame()
    cols = [c for c in OBJ_METRICS if c in obj_df.columns]
    g = obj_df.groupby("condition_id")[cols]
    agg = g.mean()
    std = g.std()
    n = g.size()
    out = agg.copy()
    for c in cols:
        out[c + "_std"] = std[c]
    out["n_files"] = n
    # 附元数据
    meta = obj_df.groupby("condition_id")[["group", "plr_pct", "mode", "burst_ms", "plc"]].first()
    out = out.join(meta)
    return out.reset_index().sort_values(["group", "plr_pct", "mode", "plc"])


def subjective_to_df(subj: dict) -> pd.DataFrame:
    """主观汇总 JSON → 按 condition 的 DataFrame。"""
    per = subj.get("per_condition", {})
    rows = []
    for label, stat in per.items():
        rows.append({
            "condition_id": label,
            "subj_mos": stat.get("mean"),
            "subj_ci": stat.get("ci"),
            "subj_std": stat.get("std"),
            "subj_n": stat.get("n"),
            "subj_median": stat.get("median"),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # 关联 manifest 元数据
    man = load_manifest()
    df = df.merge(man[["condition_id", "group", "plr_pct", "mode", "burst_ms", "plc"]].drop_duplicates(),
                  on="condition_id", how="left")
    return df


# ── 相关性 ───────────────────────────────────────────
def correlation_analysis(obj_agg: pd.DataFrame, subj_df: pd.DataFrame) -> pd.DataFrame:
    """客观指标 vs 主观 MOS 的 Pearson/Spearman/RMSE。按 condition_id 对齐。"""
    from scipy.stats import pearsonr, spearmanr
    if subj_df.empty or obj_agg.empty:
        return pd.DataFrame()
    m = obj_agg.merge(subj_df[["condition_id", "subj_mos"]], on="condition_id", how="inner")
    m = m.dropna(subset=["subj_mos"])
    if len(m) < 3:
        print(f"[提示] 客-主对齐仅 {len(m)} 个条件，相关性统计意义有限", file=sys.stderr)
    rows = []
    truth = m["subj_mos"].values
    for c in OBJ_METRICS:
        if c not in m.columns:
            continue
        x = m[c].values
        mask = ~(np.isnan(x) | np.isnan(truth))
        if mask.sum() < 3:
            continue
        x, y = x[mask], truth[mask]
        try:
            pr, pp = pearsonr(x, y)
            sr, sp = spearmanr(x, y)
        except Exception:
            continue
        rmse = float(np.sqrt(np.mean((x - y) ** 2)))
        rows.append({
            "metric": c, "n": int(mask.sum()),
            "pearson_r": round(pr, 3), "pearson_p": round(pp, 4),
            "spearman_r": round(sr, 3), "spearman_p": round(sp, 4),
            "rmse": round(rmse, 3),
        })
    return pd.DataFrame(rows)


# ── 可视化 ───────────────────────────────────────────
def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "Noto Sans CJK SC",
                                              "SimHei", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    import matplotlib.pyplot as plt
    return plt


def plot_group_r(plt, obj_agg, subj_df, out_path):
    """组R：PLR → 客观指标 + 主观MOS 双轴曲线。"""
    g = obj_agg[obj_agg["group"] == "R"].sort_values("plr_pct")
    if g.empty:
        return
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax2 = ax1.twinx()
    colors = {"PESQ": "#1f77b4", "UTMOS": "#ff7f0e", "NISQA": "#2ca02c", "STOI": "#9467bd"}
    for c in ["PESQ", "UTMOS", "NISQA", "STOI"]:
        if c in g.columns:
            ax1.plot(g["plr_pct"], g[c], "o-", label=c, color=colors.get(c))
    ax1.set_xlabel("丢包率 PLR (%)")
    ax1.set_ylabel("客观指标")
    # 主观 MOS
    if not subj_df.empty:
        s = subj_df[subj_df["group"] == "R"].sort_values("plr_pct")
        if not s.empty:
            ax2.plot(s["plr_pct"], s["subj_mos"], "s--", color="#d62728",
                      label="主观MOS", markersize=8)
            ax2.set_ylabel("主观 MOS", color="#d62728")
    ax1.legend(loc="upper left")
    ax2.legend(loc="upper right")
    ax1.set_title("组R：丢包率 → 质量（客观+主观）")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_group_m(plt, obj_agg, out_path):
    """组M：丢包模式 → STOI/PESQ（看突发对可懂度的额外损伤）。"""
    g = obj_agg[obj_agg["group"] == "M"].copy()
    if g.empty:
        return
    # 按模式排序：random < burst20 < burst60 < burst120
    g["_order"] = g.apply(lambda r: 0 if r["mode"] == "random" else r["burst_ms"], axis=1)
    g = g.sort_values("_order")
    labels = [f"{r['mode']}{r['burst_ms']}" if r["mode"] == "burst" else "random"
              for _, r in g.iterrows()]
    fig, ax = plt.subplots(figsize=(8, 5))
    width = 0.35
    x = np.arange(len(g))
    for i, c in enumerate(["PESQ", "STOI"]):
        if c in g.columns:
            ax.bar(x + (i - 0.5) * width, g[c], width, label=c)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("丢包模式（PLR 固定 2%）")
    ax.set_ylabel("客观指标")
    ax.set_title("组M：丢包模式 → 客观质量")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_group_p(plt, obj_agg, out_path):
    """组P：PLC 策略 → PESQ/SI-SDR。"""
    g = obj_agg[obj_agg["group"] == "P"].sort_values("plc")
    if g.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(g))
    width = 0.35
    for i, c in enumerate(["PESQ", "SI-SDR"]):
        if c in g.columns:
            vals = g[c].astype(float)
            ax.bar(x + (i - 0.5) * width, vals, width, label=c)
    ax.set_xticks(x)
    ax.set_xticklabels(g["plc"])
    ax.set_xlabel("丢包隐藏策略（PLR 3% / 突发 60ms）")
    ax.set_ylabel("客观指标")
    ax.set_title("组P：PLC 策略 → 客观质量")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_correlation_scatter(plt, obj_agg, subj_df, out_path):
    """客-主散点：每个客观指标 vs 主观MOS。"""
    if subj_df.empty or obj_agg.empty:
        return
    m = obj_agg.merge(subj_df[["condition_id", "subj_mos"]], on="condition_id", how="inner")
    m = m.dropna(subset=["subj_mos"])
    metrics = [c for c in ["PESQ", "UTMOS", "NISQA"] if c in m.columns]
    if not metrics:
        return
    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4.5), squeeze=False)
    for ax, c in zip(axes[0], metrics):
        ax.scatter(m[c], m["subj_mos"], s=60)
        # 拟合线
        x, y = m[c].values, m["subj_mos"].values
        mask = ~(np.isnan(x) | np.isnan(y))
        if mask.sum() >= 2:
            z = np.polyfit(x[mask], y[mask], 1)
            xs = np.linspace(x[mask].min(), x[mask].max(), 50)
            ax.plot(xs, np.polyval(z, xs), "--", color="gray")
        ax.set_xlabel(c)
        ax.set_ylabel("主观 MOS")
        ax.set_title(f"{c} vs 主观MOS")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ── ABX 可辨性 ───────────────────────────────────────
def abx_analysis(subj_abx: dict) -> pd.DataFrame:
    """ABX 结果：每个配对（trial_group 或 a_label/b_label）的正确率。
    正确率回落到 ~50% 处即人耳 JND。"""
    if not subj_abx:
        return pd.DataFrame()
    # ABX 汇总在 per_condition 里？实际 ABX 走 _summarize_choices，结构不同
    # 这里兼容两种：若 per_condition 有 choice 正确率则用，否则从 extra 取
    rows = []
    per = subj_abx.get("per_condition", {})
    for label, stat in per.items():
        rows.append({
            "pair": label,
            "accuracy": stat.get("mean"),     # choice 型 mean 通常记为正确率
            "n": stat.get("n"),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("pair")
    return df


# ── 文字报告 ─────────────────────────────────────────
def build_report(obj_agg, subj_df, corr, abx_df) -> str:
    lines = ["# 音频丢包测评结果报告", ""]
    lines.append(f"生成时间相关数据：见 data/packetloss/analysis/")
    lines.append("")

    lines.append("## 1. 客观指标按条件汇总")
    if obj_agg.empty:
        lines.append("（未提供客观结果）")
    else:
        lines.append("详见 objective_by_condition.csv。核心趋势：")
        gr = obj_agg[obj_agg["group"] == "R"].sort_values("plr_pct")
        if not gr.empty and "PESQ" in gr.columns:
            lines.append(f"- 组R：PLR 从 0%→5%，PESQ 从 "
                         f"{gr['PESQ'].iloc[0]:.3f} → {gr['PESQ'].iloc[-1]:.3f}")
    lines.append("")

    lines.append("## 2. 主观 MOS 按条件汇总")
    if subj_df.empty:
        lines.append("（未提供主观结果）")
    else:
        lines.append("详见 subjective_by_condition.csv。")
    lines.append("")

    lines.append("## 3. 客观-主观相关性")
    if corr.empty:
        lines.append("（需同时提供客观与主观结果）")
    else:
        lines.append("详见 correlation.csv。结论性判断：")
        best = corr.loc[corr["pearson_r"].abs().idxmax()] if not corr.empty else None
        if best is not None:
            lines.append(f"- 与主观 MOS 相关性最高的客观指标为 **{best['metric']}**"
                         f"（Pearson r={best['pearson_r']}，Spearman ρ={best['spearman_r']}）")
    lines.append("")

    lines.append("## 4. 人耳可辨性（ABX）")
    if abx_df.empty:
        lines.append("（未提供 ABX 结果）")
    else:
        lines.append("正确率回落到 ~50%（随机水平）的相邻梯度即人耳 JND：")
        lines.append(abx_df.to_markdown(index=False))
    lines.append("")
    return "\n".join(lines)


# ── 主流程 ───────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="音频丢包测评结果分析")
    ap.add_argument("--objective", type=Path, default=None,
                    help="/mos 导出的 *_results.xlsx 路径")
    ap.add_argument("--subjective-subj", default=None,
                    help="主观MOS实验：JSON文件路径 或 experiment_id")
    ap.add_argument("--subjective-abx", default=None,
                    help="ABX实验：JSON文件路径 或 experiment_id（可选）")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt = setup_mpl()

    # 客观
    obj_df = load_objective(args.objective) if args.objective else pd.DataFrame()
    obj_agg = aggregate_objective(obj_df)
    if not obj_agg.empty:
        obj_agg.to_csv(OUT_DIR / "objective_by_condition.csv", index=False)
        print(f"[客观] {len(obj_df)} 条 → {len(obj_agg)} 条件聚合")

    # 主观
    subj_df = pd.DataFrame()
    if args.subjective_subj:
        subj = load_subjective_json(args.subjective_subj)
        subj_df = subjective_to_df(subj)
        if not subj_df.empty:
            subj_df.to_csv(OUT_DIR / "subjective_by_condition.csv", index=False)
            print(f"[主观MOS] {len(subj_df)} 条件")
            icc = (subj.get("extra") or {}).get("icc")
            if icc:
                print(f"  ICC={icc.get('icc')} ({icc.get('form')}, 评级={icc.get('rating')})")

    # ABX
    abx_df = pd.DataFrame()
    if args.subjective_abx:
        abx = load_subjective_json(args.subjective_abx)
        abx_df = abx_analysis(abx)
        if not abx_df.empty:
            abx_df.to_csv(OUT_DIR / "abx_accuracy.csv", index=False)
            print(f"[ABX] {len(abx_df)} 个配对")

    # 相关性
    corr = correlation_analysis(obj_agg, subj_df)
    if not corr.empty:
        corr.to_csv(OUT_DIR / "correlation.csv", index=False)
        print(f"[相关性] {len(corr)} 个指标")
        print(corr.to_string(index=False))

    # 图
    if not obj_agg.empty:
        plot_group_r(plt, obj_agg, subj_df, OUT_DIR / "curves_组R.png")
        plot_group_m(plt, obj_agg, OUT_DIR / "curves_组M.png")
        plot_group_p(plt, obj_agg, OUT_DIR / "curves_组P.png")
        print("[图] 已生成 curves_组R/组M/组P.png")
    if not corr.empty:
        plot_correlation_scatter(plt, obj_agg, subj_df, OUT_DIR / "correlation_scatter.png")
        print("[图] 已生成 correlation_scatter.png")

    # 报告
    report = build_report(obj_agg, subj_df, corr, abx_df)
    (OUT_DIR / "report.md").write_text(report, encoding="utf-8")
    print()
    print(f"报告 → {OUT_DIR / 'report.md'}")
    print(f"全部输出 → {OUT_DIR}")


if __name__ == "__main__":
    main()
