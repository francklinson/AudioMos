#!/usr/bin/env python3
"""生成《主客观听音测试与量化模型》方案的流程图 + 甘特图。
输出: 方案流程图与甘特图.png / .svg  (同目录)
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.font_manager import FontProperties

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "方案流程图与甘特图")

# ---------- 字体 ----------
CJK = FontProperties(family="Noto Sans CJK SC")
plt.rcParams["font.family"] = "Noto Sans CJK SC"
plt.rcParams["axes.unicode_minus"] = False

# ---------- 配色 (沿用文件里的语义色, 不引入花哨色) ----------
C_STD   = "#2E5C8A"   # 照抄标准 = 蓝
C_SELF  = "#B5651D"   # 自研      = 橙
C_MEAS  = "#3F7A54"   # 实测      = 绿
C_GREY  = "#5A5A5A"
C_LIGHT = "#F4F6F8"
C_WARN  = "#A33A3A"

W, H = 16.5, 11.0
fig = plt.figure(figsize=(W, H), dpi=170)
fig.patch.set_facecolor("white")

# =====================================================================
# 上半部分: 五个模块的数据流
# =====================================================================
ax = fig.add_axes([0.035, 0.395, 0.93, 0.565])
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")

ax.text(50, 97.5, "主客观听音测试与量化模型 —— 五模块数据流",
        ha="center", va="top", fontsize=19, fontweight="bold",
        color="#1A1A1A", fontproperties=CJK)
ax.text(50, 92.0,
        "蓝色 = 直接照抄标准   橙色 = 必须自研   绿色 = 必须实测标定   红色 = 标准自认的空缺",
        ha="center", va="top", fontsize=10.5, color=C_GREY, fontproperties=CJK)

# 模块定义: (编号, 标题, 副标题, 依据, 颜色, 归属)
MODULES = [
    ("①", "网络注入层", "可控丢包发生器\n位置 / 长度 / 密度",
     "自建真值", C_MEAS, "实测"),
    ("②", "应用层折算", "G.1020 Annex C\n缓冲仿真",
     "G.1020 Annex C", C_STD, "照抄标准"),
    ("③", "丢包事件表", "RTCP-XR Burst/Gap\nGmin / 密度 / Gap",
     "G.1020 Annex B.2.5", C_STD, "照抄标准"),
    ("④", "损伤模型", "PER_eff → Ie,eff → R → DQS",
     "G.107 式7-1 骨架", C_SELF, "自研核心"),
    ("⑤", "主客观评测", "AudioMOS 异常检测\n回标 ④ 的参数",
     "本方案 §3", C_MEAS, "实测标定"),
]

BX, BY, BW, BH = 2.5, 50, 16.4, 29
GAP = (100 - 2 * BX - 5 * BW) / 4

for i, (num, title, sub, src, col, tag) in enumerate(MODULES):
    x = BX + i * (BW + GAP)
    # 卡片
    box = FancyBboxPatch(
        (x, BY), BW, BH,
        boxstyle="round,pad=0.35,rounding_size=1.2",
        linewidth=2.2, edgecolor=col, facecolor=C_LIGHT, zorder=2)
    ax.add_patch(box)
    # 顶部色条
    ax.add_patch(FancyBboxPatch(
        (x, BY + BH - 1.2), BW, 1.2,
        boxstyle="square,pad=0", linewidth=0, facecolor=col, zorder=3))
    # 编号圆
    ax.add_patch(plt.Circle((x + 3.0, BY + BH - 4.6), 2.0,
                            facecolor=col, edgecolor="none", zorder=4))
    ax.text(x + 3.0, BY + BH - 4.6, num, ha="center", va="center",
            fontsize=12, fontweight="bold", color="white", zorder=5,
            fontproperties=CJK)
    ax.text(x + 6.0, BY + BH - 4.6, title, ha="left", va="center",
            fontsize=12.5, fontweight="bold", color=col, zorder=5,
            fontproperties=CJK)
    ax.text(x + BW / 2, BY + BH - 11.5, sub, ha="center", va="top",
            fontsize=10.5, color="#2A2A2A", zorder=5,
            linespacing=1.55, fontproperties=CJK)
    # 依据脚注
    ax.text(x + BW / 2, BY + 1.0, src, ha="center", va="bottom",
            fontsize=8.6, color=C_GREY, style="italic", zorder=5,
            fontproperties=CJK)
    # 归属标签
    ax.text(x + BW / 2, BY - 2.4, tag, ha="center", va="top",
            fontsize=9.6, fontweight="bold", color=col, zorder=5,
            fontproperties=CJK)
    # 箭头
    if i < 4:
        ax.add_patch(FancyArrowPatch(
            (x + BW + 0.4, BY + BH / 2), (x + BW + GAP - 0.4, BY + BH / 2),
            arrowstyle="-|>", mutation_scale=17, linewidth=2.0,
            color=C_GREY, zorder=1))

# --- 双口径回环 (网络层真值 vs 应用层值) ---
ax.add_patch(FancyArrowPatch(
    (BX + BW * 1.5 + GAP, BY - 6.5),
    (BX + BW * 3.5 + GAP * 3, BY - 6.5),
    connectionstyle="arc3,rad=-0.30",
    arrowstyle="-|>", mutation_scale=15, linewidth=1.8,
    color=C_WARN, linestyle=(0, (5, 3)), zorder=1))
ax.text(50, BY - 13.6,
        "双口径：模块①注入的丢包  ≠  模块③听到的丢包；两者之差 = 缓冲耦合项（阶段1 必测）",
        ha="center", va="top", fontsize=10.2, fontweight="bold",
        color=C_WARN, fontproperties=CJK)

# --- 底部: 延迟预算线 (与 ④ 并行) ---
ax.add_patch(FancyBboxPatch(
    (BX, 3.0), 95, 23.0,
    boxstyle="round,pad=0.4,rounding_size=1.0",
    linewidth=1.6, edgecolor=C_STD, facecolor="#EDF2F7", zorder=1))
ax.text(BX + 1.6, 24.1,
        "并行输出：延迟损伤 Id —— 按 G.1020 参数的延迟预算线（不新造量，直接引用标准参数）",
        ha="left", va="top", fontsize=11.2, fontweight="bold",
        color=C_STD, zorder=3, fontproperties=CJK)

DELAY = [
    ("采集/编码", "source delay\n帧长 2/10ms", "显式记录\n帧≠包 §8.5"),
    ("传输(无线)", "IPTD 均值/最小\n+ 抖动分布", "均值/极值\n二选一 §8.1"),
    ("缓冲", "Nominal / Max\nDelay, Rate", "★ 与丢包耦合\nAnnex C"),
    ("解码/PLC", "PLC type\n≥3.75ms §7.4", "与丢包联动\n(伪影)"),
    ("播放/同步", "end system\n同步偏差", "§8.2"),
    ("时钟漂移", "频偏 Δf/f", "★ 667min\n掏空 §7.3"),
]
dw = 95 / len(DELAY)
for i, (name, val, note) in enumerate(DELAY):
    x = BX + i * dw
    if i:
        ax.plot([x, x], [5.5, 21.9], color="#B8C4D0", linewidth=1.0, zorder=2)
    cx = x + dw / 2
    ax.text(cx, 21.1, name, ha="center", va="top", fontsize=10.4,
            fontweight="bold", color="#1F3D5C", zorder=3, fontproperties=CJK)
    ax.text(cx, 16.9, val, ha="center", va="top", fontsize=9.3,
            color="#2A2A2A", linespacing=1.5, zorder=3, fontproperties=CJK)
    ax.text(cx, 11.3, note, ha="center", va="top", fontsize=8.5,
            color=C_GREY, linespacing=1.45, zorder=3, fontproperties=CJK)
ax.text(BX + 95, 4.1,
        "组合口径：有均值 → mean(源)+mean(网)+mean(目的)   ｜   只有极值 → min(源)+min(网)+max(目的)   —— 两者不可混用",
        ha="right", va="bottom", fontsize=9.2, style="italic",
        color=C_STD, zorder=3, fontproperties=CJK)

# =====================================================================
# 下半部分: 甘特图
# =====================================================================
ax2 = fig.add_axes([0.235, 0.045, 0.725, 0.325])
ax2.set_xlim(-1.02, 8.25)
ax2.set_ylim(-0.85, 5.6)
ax2.axis("off")

ax2.text(-1.00, 5.45, "开展节奏 —— 约 8 周（阶段2 与阶段1 并行）",
         ha="left", va="top", fontsize=17, fontweight="bold",
         color="#1A1A1A", fontproperties=CJK)

# 周刻度
ax2.plot([0, 8], [4.72, 4.72], color="#CCCCCC", linewidth=1.2)
for w in range(9):
    ax2.plot([w, w], [4.66, 4.78], color="#CCCCCC", linewidth=1.2)
    ax2.text(w, 4.90, f"W{w}" if w else "起", ha="center", va="bottom",
             fontsize=8.8, color=C_GREY, fontproperties=CJK)

# (标签, 起始周, 时长, 颜色, 验收要点, 车道)
TASKS = [
    ("阶段0 先修数据",      0.0, 1.0, C_MEAS, "盲听虚警率 < 10%；包帧比记录", 0),
    ("  0.1 10ms组虚警重测", 0.0, 1.0, "#8FBF9F", "", 0),
    ("  0.2 包大小复现",     0.25, 0.75, "#8FBF9F", "", 0),
    ("  0.3 包帧比核实",     0.5, 0.5, "#8FBF9F", "", 0),

    ("阶段1 可控注入(主)",   1.0, 4.5, C_SELF, "PER_eff 收敛性 — 最硬的一条", 1),
    ("  A组 丢包率×深度×PLC", 1.0, 3.4, "#E0A96D", "出 α 与 Bpl", 1),
    ("  B组 深度×密度 (决定性)", 4.4, 1.1, "#E0A96D", "出 β；不收敛则换函数形式", 1),
    ("  C组 IBG×PLC",        4.4, 1.1, "#E0A96D", "出 N0 与 Gap 阈值", 1),

    ("阶段2 真实链路挂测",   1.5, 4.0, C_STD, "分位数验收 P50≥90 / P5≥75", 2),
    ("  抓包/事件表/漂移",    1.5, 4.0, "#7FA8CE", "", 2),

    ("阶段3 工具化交付",     5.5, 2.5, "#8A7CA8", "四项交付物", 3),
]

LANE_H = 0.78
for label, start, dur, col, check, lane in TASKS:
    y = 3.75 - lane * LANE_H
    h = 0.50 if not label.startswith("  ") else 0.40
    ax2.add_patch(FancyBboxPatch(
        (start, y), dur, h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=0, facecolor=col, zorder=3))
    ax2.text(start + 0.06, y + h / 2,
             f"{dur:.2f}周".rstrip("0").rstrip(".") + "周" if dur >= 1 else "",
             ha="left", va="center", fontsize=0.1, color="none")
    ax2.text(start - 0.10, y + h / 2, label, ha="right", va="center",
             fontsize=10.2 if not label.startswith("  ") else 9.2,
             fontweight="normal" if label.startswith("  ") else "bold",
             color="#1A1A1A" if not label.startswith("  ") else C_GREY,
             fontproperties=CJK)

# 验收标注
CHECKS = [
    (1.0, "阶段1 起点\n产品形态必须先定", C_WARN, 3.95),
    (5.5, "α/β/N0 独立数据集重标\n(防过拟合)", C_WARN, 2.75),
    (7.5, "挂测≥30min\n长窗分位数", C_STD, 1.85),
]
for x, txt, col, y in CHECKS:
    ax2.plot([x, x], [y - 0.55, 4.72], color=col, linewidth=1.3,
             linestyle=(0, (4, 3)), zorder=2, alpha=0.85)
    ax2.text(x + 0.08, y - 0.62, txt, ha="left", va="top", fontsize=8.8,
             color=col, linespacing=1.4, zorder=4, fontproperties=CJK)

# 关键结论条
ax2.add_patch(FancyBboxPatch(
    (-1.00, -0.78), 9.20, 0.52,
    boxstyle="round,pad=0.05,rounding_size=0.1",
    linewidth=1.3, edgecolor=C_SELF, facecolor="#FBF3E9", zorder=2))
ax2.text(3.6, -0.52,
         "三条硬验收：① PER_eff 收敛  ② 2.8倍交叉验证 (α=1.7→模型2.8 / 实测2.84)  ③ 2.4倍须来自 PLC 独立参数，不能塞进 PER_eff",
         ha="center", va="center", fontsize=9.8, fontweight="bold",
         color=C_SELF, zorder=3, fontproperties=CJK)

fig.savefig(OUT + ".png", facecolor="white", bbox_inches="tight", pad_inches=0.25)
fig.savefig(OUT + ".svg", facecolor="white", bbox_inches="tight", pad_inches=0.25)
print("written:", OUT + ".png")
print("written:", OUT + ".svg")
