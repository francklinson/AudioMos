"""主观评测 PDF 报表生成。

用 matplotlib 渲染统计图表（PNG，base64 内嵌），组装成美观 HTML，
再用 weasyprint 转为 PDF。中文用系统 Noto Sans CJK SC，无需嵌入字体文件。

报表结构（按实验类型自动取舍）：
  封面/概览 → 统计图表 → 汇总表格 → 逐条明细

仅在导出时调用，不在请求热路径上；matplotlib 用 Agg 后端，线程安全。
"""
import base64
import io
import math
import os
from typing import Optional

# matplotlib 配置必须在 import pyplot 前设置
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcfg_subj_report")
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402

from app.core.logging_config import logger  # noqa: E402

# ── 中文字体 ──
_CJK_FONT_PATH: Optional[str] = None
for _f in fm.fontManager.ttflist:
    if _f.name == "Noto Sans CJK SC":
        _CJK_FONT_PATH = _f.fname
        break
if not _CJK_FONT_PATH:
    # 回退：扫描常见路径
    for _p in fm.findSystemFonts(fontpaths=None, fontext="ttf"):
        if "NotoSansCJK" in _p or "wqy" in _p.lower():
            _CJK_FONT_PATH = _p
            break
_CJK_FP = fm.FontProperties(fname=_CJK_FONT_PATH) if _CJK_FONT_PATH else None
# matplotlib 全局 rcParams，避免每处都传 fontproperties
if _CJK_FP:
    plt.rcParams["font.family"] = _CJK_FP.get_name()
    plt.rcParams["axes.unicode_minus"] = False

# 配色
_COLORS = ["#2563eb", "#16a34a", "#dc2626", "#9333ea", "#ea580c",
           "#0891b2", "#ca8a04", "#475569", "#db2777", "#65a30d"]

# ── 商务深色质感主题 ──
_DARK_BG = "#0f1b2d"       # 画布主背景
_DARK_BG2 = "#16263d"      # 次背景（标题区/渐变末端）
_FG = "#e2e8f0"            # 主文字
_FG_DIM = "#94a3b8"        # 次文字/标签
_GRID = "#ffffff14"        # 网格线（~8% 白）
_SPINE = "#334155"         # 边框
_ACCENT = "#38bdf8"        # 强调色（青）
_WARN = "#fbbf24"          # 误差线/警示色（琥珀）
# 排名渐变：高分亮青绿 → 低分暗红橙
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
_RANK_CMAP = LinearSegmentedColormap.from_list(
    "subj_rank", ["#f87171", "#fbbf24", "#a3e635", "#22d3ee"], N=256)
# 发散渐变：负值红橙 → 0 灰 → 正值青绿
_DIV_CMAP = LinearSegmentedColormap.from_list(
    "subj_div", ["#f87171", "#64748b", "#34d399"], N=256)


def _style_axes(ax, title: str = "", xlabel: str = ""):
    """统一深色主题坐标轴样式。"""
    ax.set_facecolor(_DARK_BG)
    fig = ax.figure
    fig.patch.set_facecolor(_DARK_BG)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(_SPINE)
        ax.spines[spine].set_linewidth(0.8)
    ax.tick_params(colors=_FG_DIM, labelsize=9, length=3)
    if xlabel:
        ax.set_xlabel(xlabel, color=_FG_DIM, fontsize=9)
    ax.grid(axis="x", color=_GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=_ACCENT, fontsize=12, fontweight="bold",
                     pad=12, loc="left")


def _label_box(ax, x, y, text, color=_FG):
    """带半透明圆角底框的数值标注。"""
    ax.text(x, y, text, va="center", ha="left", fontsize=8.5,
            color=color, fontweight="600",
            bbox=dict(boxstyle="round,pad=0.25", fc="#ffffff18",
                      ec="none"))


def _fig_to_b64(fig) -> str:
    """把 matplotlib figure 编码为 base64 PNG 字符串。"""
    with io.BytesIO() as buf:
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor(), edgecolor="none")
        plt.close(fig)
        return base64.b64encode(buf.getvalue()).decode()


def _esc(v) -> str:
    """HTML 转义。"""
    if v is None:
        return ""
    s = str(v)
    return (s.replace("&", "&amp;").replace("<", "&lt;")
             .replace(">", "&gt;").replace('"', "&quot;"))


def _fmt(v, ndigits=3):
    """数值格式化：None→空，float→保留位数。"""
    if v is None or v == "":
        return ""
    if isinstance(v, float):
        if math.isnan(v):
            return ""
        return f"{v:.{ndigits}f}"
    return v


# ════════════════════════════════════════════════════
#  图表
# ════════════════════════════════════════════════════

def _chart_scores(per_condition: dict) -> Optional[str]:
    """各条件得分均值柱状图 + 95%CI 误差线。按均值降序，排名色阶。"""
    items = [(lbl, st) for lbl, st in per_condition.items()
             if isinstance(st, dict) and isinstance(st.get("mean"), (int, float))]
    if not items:
        return None
    items.sort(key=lambda x: x[1]["mean"], reverse=True)
    labels = [x[0] for x in items]
    means = [x[1]["mean"] for x in items]
    ci_low = [x[1]["mean"] - x[1].get("ci_low", x[1]["mean"]) for x in items]
    ci_high = [x[1].get("ci_high", x[1]["mean"]) - x[1]["mean"] for x in items]

    fig, ax = plt.subplots(figsize=(7.6, max(2.8, 0.52 * len(labels) + 1.4)))
    y = range(len(labels))
    # 按均值归一映射排名色阶（最高→亮青，最低→红）
    vmin, vmax = min(means), max(means)
    norm = lambda m: (m - vmin) / (vmax - vmin) if vmax > vmin else 0.7
    colors = [_RANK_CMAP(norm(m)) for m in means]
    bars = ax.barh(list(y), means, color=colors, alpha=0.92,
                   height=0.62, zorder=3, edgecolor="#ffffff20", linewidth=0.6)
    # 95%CI 胶囊式误差线
    ax.errorbar(means, list(y), xerr=[ci_low, ci_high], fmt="none",
                ecolor=_WARN, elinewidth=1.4, capsize=5, capthick=1.4,
                zorder=4, alpha=0.9)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=9, color=_FG)
    ax.invert_yaxis()
    _style_axes(ax, "各条件得分", "均值（含 95% 置信区间）")
    ax.grid(axis="x", color=_GRID, linewidth=0.8, zorder=0)
    # 设置 x 轴范围留出标注空间
    ax.set_xlim(0, max(means) * 1.22 if max(means) > 0 else 1)
    for bar, m in zip(bars, means):
        _label_box(ax, bar.get_width() + max(means) * 0.02,
                   bar.get_y() + bar.get_height() / 2, f"{m:.2f}")
    return _fig_to_b64(fig)


def _chart_detection(per_condition: dict, det: dict) -> Optional[str]:
    """异常检测检出率曲线：丢包率横轴，检出率 + d' 双轴，标 50% 阈值线。"""
    items = [(lbl, st) for lbl, st in per_condition.items()
             if isinstance(st, dict) and st.get("plr") is not None]
    if not items:
        return None
    items.sort(key=lambda x: x[1]["plr"])
    plrs = [x[1]["plr"] for x in items]
    hits = [x[1]["hit_rate"] * 100 for x in items]
    dps = [x[1].get("d_prime", 0) for x in items]

    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    ax.plot(plrs, hits, "o-", color="#dc2626", linewidth=2, markersize=7,
            label="检出率 (%)", zorder=3)
    ax.fill_between(plrs, hits, alpha=0.12, color="#dc2626", zorder=2)
    ax.axhline(50, color=_FG_DIM, linestyle="--", linewidth=1, zorder=1)
    ax.text(plrs[-1], 51, "50% 阈值", fontsize=8, color=_FG_DIM, ha="right")
    ax.set_xlabel("丢包率 (%)", color=_FG, fontsize=9)
    ax.set_ylabel("检出率 (%)", color="#dc2626", fontsize=9)
    ax.set_ylim(0, 105)
    ax.tick_params(axis="y", labelcolor="#dc2626")
    # d' 双轴
    if any(v != 0 for v in dps):
        ax2 = ax.twinx()
        ax2.plot(plrs, dps, "s--", color="#2563eb", linewidth=1.4, markersize=5,
                 label="d'", alpha=0.85)
        ax2.set_ylabel("d' (敏感度)", color="#2563eb", fontsize=9)
        ax2.tick_params(axis="y", labelcolor="#2563eb")
    _style_axes(ax, "丢包率 → 异常检出率", "")
    ax.grid(axis="y", color=_GRID, linewidth=0.8, zorder=0)
    # 合并图例
    lines, labels = ax.get_legend_handles_labels()
    if any(v != 0 for v in dps):
        l2, lab2 = ax2.get_legend_handles_labels()
        lines += l2
        labels += lab2
    ax.legend(lines, labels, loc="lower right", fontsize=8, framealpha=0.9)
    fa = det.get("false_alarm_rate", 0) if det else 0
    ax.text(0.02, 0.96, f"虚警率 {fa:.1%}", transform=ax.transAxes,
            fontsize=8, color=_FG_DIM, va="top")
    return _fig_to_b64(fig)


def _chart_bt(ranking: list) -> Optional[str]:
    """Bradley-Terry 偏好能力排行横向柱状图，正负发散色阶。"""
    if not ranking:
        return None
    labels = [r.get("label", "?") for r in ranking]
    abilities = [r.get("ability", 0) for r in ranking]
    wins = [r.get("wins", 0) for r in ranking]
    losses = [r.get("losses", 0) for r in ranking]

    fig, ax = plt.subplots(figsize=(7.6, max(2.8, 0.52 * len(labels) + 1.4)))
    y = range(len(labels))
    # 发散色阶：按能力值正负映射
    amax = max((abs(a) for a in abilities), default=1) or 1
    colors = [_DIV_CMAP((a / amax + 1) / 2) for a in abilities]
    bars = ax.barh(list(y), abilities, color=colors, alpha=0.92,
                   height=0.62, zorder=3, edgecolor="#ffffff20", linewidth=0.6)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=9, color=_FG)
    ax.invert_yaxis()
    ax.axvline(0, color=_FG_DIM, linewidth=1.0, linestyle="--", zorder=2, alpha=0.7)
    _style_axes(ax, "偏好能力排行（Bradley-Terry）", "偏好能力值（越高越受偏好）")
    ax.grid(axis="x", color=_GRID, linewidth=0.8, zorder=0)
    span = max((abs(a) for a in abilities), default=1) or 1
    ax.set_xlim(-span * 1.35, span * 1.35)
    for i, (a, w, l) in enumerate(zip(abilities, wins, losses)):
        off = span * 0.04
        ha = "left" if a >= 0 else "right"
        _label_box(ax, a + off if a >= 0 else a - off, i,
                   f"{a:.2f}  ({w}胜{l}负)", color=_FG)
    return _fig_to_b64(fig)


def _chart_win_matrix(items: list, matrix: dict) -> Optional[str]:
    """胜率矩阵热力图，深色质感 + 对角线置灰。"""
    if not items:
        return None
    n = len(items)
    data = [[matrix.get(items[i], {}).get(items[j], 0) for j in range(n)]
            for i in range(n)]
    import numpy as np
    arr = np.array(data, dtype=float)
    vmax = arr.max() if arr.size else 1
    if vmax <= 0:
        vmax = 1
    fig, ax = plt.subplots(figsize=(max(4.2, 0.95 * n + 2.2), max(3.8, 0.95 * n + 1.8)))
    fig.patch.set_facecolor(_DARK_BG)
    ax.set_facecolor(_DARK_BG)
    # 自定义深色蓝青色阶
    wm_cmap = LinearSegmentedColormap.from_list(
        "subj_win", ["#0f1b2d", "#1e3a5f", "#2563eb", "#38bdf8", "#67e8f9"], N=256)
    im = ax.imshow(arr, cmap=wm_cmap, aspect="auto", vmin=0, vmax=vmax)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    short = [s if len(s) <= 10 else s[:9] + "…" for s in items]
    ax.set_xticklabels(short, fontsize=8.5, color=_FG_DIM, rotation=45, ha="right")
    ax.set_yticklabels(short, fontsize=8.5, color=_FG)
    ax.set_xlabel("败者", color=_FG_DIM, fontsize=9)
    ax.set_ylabel("胜者", color=_FG_DIM, fontsize=9)
    ax.set_title("胜率矩阵（行胜列的次数）", color=_ACCENT, fontsize=12,
                 fontweight="bold", pad=12, loc="left")
    ax.tick_params(colors=_FG_DIM, length=3)
    for spine in ax.spines.values():
        spine.set_color(_SPINE)
    # 单元格数字；对角线置灰区分
    for i in range(n):
        for j in range(n):
            v = data[i][j]
            if i == j:
                ax.text(j, i, "—", ha="center", va="center", fontsize=8.5,
                        color="#475569")
            else:
                color = _FG if v > vmax * 0.45 else _FG_DIM
                ax.text(j, i, str(v), ha="center", va="center", fontsize=9,
                        color=color, fontweight="600" if v else "normal")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("胜次", color=_FG_DIM, fontsize=9)
    cbar.ax.tick_params(colors=_FG_DIM, labelsize=8)
    cbar.outline.set_edgecolor(_SPINE)
    return _fig_to_b64(fig)


def _chart_listener(per_listener: dict) -> Optional[str]:
    """听音人个人评分均值柱状图 + 95%CI，竖向，青蓝渐变。"""
    items = [(lid, st) for lid, st in per_listener.items()
             if isinstance(st, dict) and isinstance(st.get("mean"), (int, float))]
    if not items:
        return None
    labels = [x[0] for x in items]
    means = [x[1]["mean"] for x in items]
    ci_low = [x[1]["mean"] - x[1].get("ci_low", x[1]["mean"]) for x in items]
    ci_high = [x[1].get("ci_high", x[1]["mean"]) - x[1]["mean"] for x in items]

    n = len(labels)
    # 听音人少则竖向，多则横向
    vertical = n <= 6
    if vertical:
        fig, ax = plt.subplots(figsize=(7.6, max(2.8, 0.7 * n + 1.6)))
        x = range(n)
        bars = ax.bar(list(x), means, color=_ACCENT, alpha=0.85,
                      width=0.55, zorder=3, edgecolor="#ffffff20", linewidth=0.6)
        ax.errorbar(list(x), means, yerr=[ci_low, ci_high], fmt="none",
                    ecolor=_WARN, elinewidth=1.3, capsize=5, capthick=1.3, zorder=4)
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, fontsize=8.5, color=_FG, rotation=20, ha="right")
        _style_axes(ax, "听音人评分尺度", "个人评分均值（含 95% CI）")
        ax.grid(axis="y", color=_GRID, linewidth=0.8, zorder=0)
        ax.set_ylim(0, max(means) * 1.25 if max(means) > 0 else 1)
        for bar, m in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(means) * 0.03,
                    f"{m:.2f}", ha="center", va="bottom", fontsize=8.5,
                    color=_FG, fontweight="600")
    else:
        fig, ax = plt.subplots(figsize=(7.6, max(2.8, 0.5 * n + 1.3)))
        y = range(n)
        bars = ax.barh(list(y), means, color=_ACCENT, alpha=0.85,
                       height=0.62, zorder=3, edgecolor="#ffffff20", linewidth=0.6)
        ax.errorbar(means, list(y), xerr=[ci_low, ci_high], fmt="none",
                    ecolor=_WARN, elinewidth=1.3, capsize=5, capthick=1.3, zorder=4)
        ax.set_yticks(list(y)); ax.set_yticklabels(labels, fontsize=9, color=_FG)
        ax.invert_yaxis()
        _style_axes(ax, "听音人评分尺度", "个人评分均值（含 95% CI）")
        ax.set_xlim(0, max(means) * 1.22 if max(means) > 0 else 1)
        for bar, m in zip(bars, means):
            _label_box(ax, bar.get_width() + max(means) * 0.02,
                       bar.get_y() + bar.get_height() / 2, f"{m:.2f}")
    return _fig_to_b64(fig)


# ════════════════════════════════════════════════════
#  HTML 组装
# ════════════════════════════════════════════════════

_CSS = """
@page { size: A4; margin: 1.6cm 1.4cm; }
body { font-family: "Noto Sans CJK SC", sans-serif; color: #1e293b; font-size: 11px; line-height: 1.55; }
h1 { font-size: 22px; color: #0f172a; border-bottom: 3px solid #2563eb; padding-bottom: 8px; margin: 0 0 6px; }
h2 { font-size: 15px; color: #2563eb; margin: 22px 0 8px; padding-left: 8px; border-left: 4px solid #2563eb; }
.sub { color: #64748b; font-size: 11px; margin: 0 0 14px; }
.cover { text-align: center; padding-top: 40px; page-break-after: always; }
.cover h1 { font-size: 30px; border: none; display: inline-block; padding: 0 0 10px; border-bottom: 3px solid #2563eb; }
.cover .meta { margin-top: 36px; display: inline-block; text-align: left; font-size: 13px; }
.cover .meta div { padding: 6px 0; border-bottom: 1px dashed #e2e8f0; }
.cover .meta b { display: inline-block; width: 110px; color: #64748b; font-weight: 500; }
.cards { display: flex; gap: 10px; margin: 12px 0; }
.card { flex: 1; background: #f1f5f9; border-radius: 8px; padding: 12px; text-align: center; }
.card .num { font-size: 22px; font-weight: 700; color: #2563eb; }
.card .lbl { font-size: 10px; color: #64748b; margin-top: 2px; }
.chart { text-align: center; margin: 10px 0 16px; page-break-inside: avoid; }
.chart img { max-width: 100%; border: 1px solid #e2e8f0; border-radius: 6px; }
table { border-collapse: collapse; width: 100%; margin: 6px 0 14px; font-size: 10px; }
th { background: #2563eb; color: #fff; font-weight: 600; padding: 6px 8px; text-align: left; }
td { border: 1px solid #e2e8f0; padding: 5px 8px; }
tr:nth-child(even) td { background: #f8fafc; }
table.detail { font-size: 9px; }
table.detail th, table.detail td { padding: 3px 5px; }
.note { color: #64748b; font-size: 10px; margin: 4px 0; }
.win-cell-self { background: #e2e8f0 !important; color: #94a3b8; }
"""


def _html_cover(exp: dict, summary: dict) -> str:
    name = _esc(exp.get("name", ""))
    type_label = _type_label(exp.get("type", "mos"))
    meta = [
        ("实验类型", type_label),
        ("创建时间", _esc(exp.get("created_at", ""))),
        ("更新时间", _esc(exp.get("updated_at", ""))),
        ("实验状态", _esc(exp.get("status", ""))),
        ("刺激音频数", len(exp.get("stimuli") or [])),
        ("完成会话数", summary.get("sessions", 0)),
        ("听音人数", summary.get("listeners", 0)),
        ("作答总数", summary.get("total_answers", 0)),
    ]
    meta_html = "".join(f"<div><b>{_esc(k)}</b>{_esc(v)}</div>" for k, v in meta)
    return f"""
    <div class="cover">
      <h1>主观评测报表</h1>
      <div style="font-size:15px;color:#475569;margin-top:8px">{name}</div>
      <div class="meta">{meta_html}</div>
    </div>"""


def _html_stat_cards(summary: dict) -> str:
    cards = [
        (summary.get("sessions", 0), "完成会话"),
        (summary.get("listeners", 0), "听音人"),
        (summary.get("total_answers", 0), "作答总数"),
    ]
    return '<div class="cards">' + "".join(
        f'<div class="card"><div class="num">{n}</div><div class="lbl">{l}</div></div>'
        for n, l in cards) + "</div>"


def _html_table(headers: list, rows: list, cls: str = "") -> str:
    if not rows:
        return '<p class="note">暂无数据</p>'
    th = "".join(f"<th>{_esc(h)}</th>" for h in headers)
    body = ""
    for r in rows:
        body += "<tr>" + "".join(f"<td>{_esc(c)}</td>" for c in r) + "</tr>"
    c = f' class="{cls}"' if cls else ""
    return f"<table{c}><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>"


def _detail_table(rows: list, exp_type: str) -> str:
    """逐条明细表，按类型选列。"""
    if not rows:
        return '<p class="note">暂无作答明细</p>'
    if exp_type in ("mos", "mos_ref", "mushra"):
        headers = ["听音人", "会话", "刺激/条件", "评分", "试次序"]
        body = []
        for r in rows:
            body.append([
                r.get("listener_id", ""),
                str(r.get("session_id", ""))[:8],
                r.get("label") or r.get("a_label") or r.get("stimulus_id", ""),
                _fmt(r.get("score")),
                r.get("trial_index", ""),
            ])
    elif exp_type == "detection":
        headers = ["听音人", "会话", "刺激/条件", "判断", "试次序"]
        body = []
        for r in rows:
            body.append([
                r.get("listener_id", ""),
                str(r.get("session_id", ""))[:8],
                r.get("label") or r.get("stimulus_id", ""),
                r.get("choice", ""),
                r.get("trial_index", ""),
            ])
    else:  # abx / preference
        headers = ["听音人", "会话", "配对(A vs B)", "选择", "是否弃权"]
        body = []
        for r in rows:
            pair = f"{r.get('a_label','?')} vs {r.get('b_label','?')}"
            body.append([
                r.get("listener_id", ""),
                str(r.get("session_id", ""))[:8],
                pair,
                r.get("choice", ""),
                "是" if r.get("is_unforced") else "否",
            ])
    return _html_table(headers, body, cls="detail")


def _type_label(t: str) -> str:
    return {
        "mos": "MOS 评分", "mos_ref": "带参考 MOS",
        "mushra": "MUSHRA", "abx": "偏好比较（ABX）",
        "detection": "异常检测",
    }.get(t, t)


def build_report_pdf(exp: dict, summary: dict, rows: list) -> bytes:
    """组装并生成 PDF 报表，返回字节内容。

    Args:
        exp: 实验元数据 dict（来自 get_experiment）
        summary: compute_results 返回的汇总统计 dict
        rows: get_detail 返回的逐条明细 rows
    """
    from weasyprint import HTML

    exp_type = exp.get("type", "mos")
    extra = summary.get("extra") or {}
    parts = [_html_cover(exp, summary)]

    # ── 概览 + 指标卡片 ──
    parts.append('<h2>实验概览</h2>')
    parts.append(_html_stat_cards(summary))
    cfg = exp.get("config") or {}
    if cfg:
        cfg_str = "，".join(f"{k}={v}" for k, v in cfg.items())
        parts.append(f'<p class="note">配置：{_esc(cfg_str)}</p>')

    if exp_type in ("mos", "mos_ref", "mushra"):
        # ── 各条件得分图表 + 表格 ──
        per_cond = summary.get("per_condition") or {}
        img = _chart_scores(per_cond)
        parts.append('<h2>各条件得分</h2>')
        if img:
            parts.append(f'<div class="chart"><img src="data:image/png;base64,{img}"/></div>')
        cond_rows = []
        for lbl, st in sorted(per_cond.items(),
                              key=lambda x: (x[1].get("mean") or -1) if isinstance(x[1], dict) else -1,
                              reverse=True):
            if not isinstance(st, dict):
                continue
            cond_rows.append([
                lbl, st.get("n", ""), _fmt(st.get("mean")), _fmt(st.get("std")),
                f"{_fmt(st.get('ci_low'))} ~ {_fmt(st.get('ci_high'))}",
                _fmt(st.get("median")), _fmt(st.get("q1")), _fmt(st.get("q3")),
                _fmt(st.get("iqr")), _fmt(st.get("min")), _fmt(st.get("max")),
            ])
        parts.append(_html_table(
            ["条件/音频", "n", "均值", "标准差", "95%CI", "中位数", "Q1", "Q3", "IQR", "最小", "最大"],
            cond_rows))

        # ── 听音人尺度 ──
        per_listener = summary.get("per_listener") or {}
        flagged = {f.get("listener_id") for f in (extra.get("listener_flags") or [])}
        if per_listener:
            parts.append('<h2>听音人评分尺度</h2>')
            limg = _chart_listener(per_listener)
            if limg:
                parts.append(f'<div class="chart"><img src="data:image/png;base64,{limg}"/></div>')
            ll_rows = []
            for lid, st in per_listener.items():
                if not isinstance(st, dict):
                    continue
                mark = " ⚠" if lid in flagged else ""
                ll_rows.append([
                    _esc(lid) + mark, st.get("answers", st.get("n", "")),
                    _fmt(st.get("mean")), _fmt(st.get("std")),
                    f"{_fmt(st.get('ci_low'))} ~ {_fmt(st.get('ci_high'))}",
                    _fmt(st.get("q1")), _fmt(st.get("q3")),
                ])
            parts.append(_html_table(
                ["听音人", "作答数", "均值", "标准差", "95%CI", "Q1", "Q3"], ll_rows))

        # ── 听音人相对一致性 ICC ──
        icc = extra.get("icc")
        if icc:
            parts.append('<h2>听音人相对一致性（ICC）</h2>')
            v = icc.get("icc", 0)
            tip = ("听音人间排序分歧较大，结果可靠性低，建议增加听音人或复核异常者。"
                   if v < 0.5 else "相对一致性中等，结果基本可信，可关注异常听音人。"
                   if v < 0.75 else "听音人相对一致性良好，结果可信。"
                   if v < 0.9 else "听音人高度一致，结果非常可靠。")
            parts.append(_html_table(
                [_esc(icc.get("form", "ICC(C,1)")), "评级", "听音人数", "条件数", "解读"],
                [[_fmt(v), _esc(icc.get("rating", "")), icc.get("n_listeners", ""),
                  icc.get("n_conditions", ""), _esc(tip)]]))

        # ── 异常听音人提示 ──
        lflags = extra.get("listener_flags") or []
        if lflags:
            parts.append('<h2>异常听音人提示</h2>')
            parts.append('<p class="note">以下听音人评分可能异常（整体偏离 / 波动大 / 与群体排序不一致），建议复核其数据。</p>')
            parts.append(_html_table(
                ["听音人", "均值", "标准差", "标记原因"],
                [[_esc(f.get("listener_id", "")), _fmt(f.get("mean")),
                  _fmt(f.get("std")), _esc("；".join(f.get("flags") or []))]
                 for f in lflags]))

        # ── MUSHRA 隐藏参考校验 ──
        if exp_type == "mushra" and extra.get("hidden_reference"):
            hr = extra["hidden_reference"]
            parts.append('<h2>隐藏参考校验</h2>')
            parts.append('<p class="note">隐藏参考得分应接近评分上限，否则该听音人数据可疑。</p>')
            parts.append(_html_table(
                ["n", "均值", "标准差", "95%CI", "最小", "最大"],
                [[hr.get("n", ""), _fmt(hr.get("mean")), _fmt(hr.get("std")),
                  f"{_fmt(hr.get('ci_low'))} ~ {_fmt(hr.get('ci_high'))}",
                  _fmt(hr.get("min")), _fmt(hr.get("max"))]]))

    elif exp_type == "abx":
        # ── 偏好能力排行 ──
        bt = extra.get("bradley_terry") or {}
        ranking = bt.get("ranking") or []
        parts.append('<h2>偏好能力排行</h2>')
        if ranking:
            img = _chart_bt(ranking)
            if img:
                parts.append(f'<div class="chart"><img src="data:image/png;base64,{img}"/></div>')
        parts.append(_html_table(
            ["排名", "音频/条件", "偏好能力值", "胜次", "负次", "对局数"],
            [[i + 1, r.get("label", ""), _fmt(r.get("ability")),
              r.get("wins", ""), r.get("losses", ""), r.get("n", "")]
             for i, r in enumerate(ranking)]))

        # ── 胜率矩阵 ──
        wm = extra.get("win_matrix") or {}
        items = wm.get("items") or []
        matrix = wm.get("matrix") or {}
        if items:
            parts.append('<h2>胜率矩阵</h2>')
            img = _chart_win_matrix(items, matrix)
            if img:
                parts.append(f'<div class="chart"><img src="data:image/png;base64,{img}"/></div>')
            # 表格形式
            header = ["胜者\\败者"] + [s if len(s) <= 8 else s[:7] + "…" for s in items]
            mat_rows = []
            for winner in items:
                row = [winner]
                for loser in items:
                    v = matrix.get(winner, {}).get(loser, 0)
                    row.append(str(v) if v else "·")
                mat_rows.append(row)
            parts.append(_html_table(header, mat_rows))

        # ── 选择分布 ──
        per_cond = summary.get("per_condition") or {}
        overall = extra.get("abx_overall")
        if per_cond or overall:
            parts.append('<h2>选择分布</h2>')
        dist_rows = []
        if overall:
            ot = sum((overall.get("counts") or {}).values()) or 1
            for choice, cnt in (overall.get("counts") or {}).items():
                dist_rows.append(["（全部配对合计）", choice, cnt, f"{cnt/ot:.1%}"])
        for key, st in per_cond.items():
            if not isinstance(st, dict):
                continue
            counts = st.get("counts") or {}
            total = st.get("n") or sum(counts.values()) or 1
            for choice, cnt in counts.items():
                dist_rows.append([key, choice, cnt, f"{cnt/total:.1%}"])
        if dist_rows:
            parts.append(_html_table(["配对", "选项", "计数", "比例"], dist_rows))
        acc = extra.get("abx_accuracy")
        if acc:
            parts.append(
                f'<p class="note">辨别正确率：{acc.get("correct","")}/{acc.get("total","")}'
                f' = {_fmt(acc.get("rate"), 3) if isinstance(acc.get("rate"),float) else acc.get("rate","")}</p>')

    elif exp_type == "detection":
        det = extra.get("detection") or {}
        per_cond = det.get("per_condition") or summary.get("per_condition") or {}
        parts.append('<h2>检出率曲线</h2>')
        img = _chart_detection(per_cond, det)
        if img:
            parts.append(f'<div class="chart"><img src="data:image/png;base64,{img}"/></div>')
        # 按丢包率升序的条件表
        items = sorted(
            [(lbl, st) for lbl, st in per_cond.items() if isinstance(st, dict) and st.get("plr") is not None],
            key=lambda x: x[1].get("plr", 0),
        )
        cond_rows = []
        for lbl, st in items:
            cond_rows.append([
                st.get("plr", ""), lbl, st.get("n", ""), st.get("hits", ""),
                f"{st.get('hit_rate', 0):.1%}", _fmt(st.get("d_prime")),
            ])
        parts.append(_html_table(
            ["丢包率(%)", "条件", "n", "检出数", "检出率", "d'"], cond_rows))
        # 阈值结论
        fa = det.get("false_alarm_rate", 0)
        t50 = det.get("threshold_50") or {}
        td1 = det.get("threshold_d1") or {}
        parts.append(
            f'<p class="note"><b>感知阈值结论</b>：虚警率（0% 丢包误报）= {fa:.1%}。'
            f'50% 检出率阈值（表面感知）≈ {t50.get("plr") if t50.get("plr") is not None else (t50.get("note") or "—")}%；'
            f"d'=1 阈值（稳健工程门限）≈ {td1.get('plr') if td1.get('plr') is not None else (td1.get('note') or '—')}%。</p>")

    # ── 逐条明细 ──
    parts.append('<h2>逐条明细</h2>')
    parts.append('<div style="page-break-before: always"></div>')
    parts.append(_detail_table(rows, exp_type))

    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>{_CSS}</style></head>
    <body>{''.join(parts)}</body></html>"""
    return HTML(string=html).write_pdf()
