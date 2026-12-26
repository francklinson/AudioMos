"""MOS 客观评分 PDF 报表生成。

用 matplotlib 渲染指标分布直方图（PNG，base64 内嵌），组装成 HTML，
再用 weasyprint 转为 PDF。中文用系统 Noto Sans CJK SC，无需嵌入字体文件。

报表结构：
  封面/任务概览 → 综合得分统计 → 指标分布图表 → 完整结果明细表 → 指标说明附录

仅在导出时调用，不在请求热路径上；matplotlib 用 Agg 后端，线程安全。
"""
import base64
import io
import math
import os
from typing import Optional

# matplotlib 配置必须在 import pyplot 前设置
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcfg_mos_report")
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402

from app.core.logging_config import logger  # noqa: E402

# ── 中文字体（复用 subjective_report 已验证的查找逻辑） ──
_CJK_FONT_PATH: Optional[str] = None
for _f in fm.fontManager.ttflist:
    if _f.name == "Noto Sans CJK SC":
        _CJK_FONT_PATH = _f.fname
        break
if not _CJK_FONT_PATH:
    for _p in fm.findSystemFonts(fontpaths=None, fontext="ttf"):
        if "NotoSansCJK" in _p or "wqy" in _p.lower():
            _CJK_FONT_PATH = _p
            break
_CJK_FP = fm.FontProperties(fname=_CJK_FONT_PATH) if _CJK_FONT_PATH else None
if _CJK_FP:
    plt.rcParams["font.family"] = _CJK_FP.get_name()
    plt.rcParams["axes.unicode_minus"] = False

_COLORS = ["#2563eb", "#16a34a", "#dc2626", "#9333ea", "#ea580c",
           "#0891b2", "#ca8a04", "#475569", "#db2777", "#65a30d"]

# 深色主题（与主观报表风格统一）
_DARK_BG = "#0f1b2d"
_FG = "#e2e8f0"
_FG_DIM = "#94a3b8"
_GRID = "#ffffff14"
_SPINE = "#334155"
_ACCENT = "#38bdf8"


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
    ax.grid(axis="y", color=_GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=_ACCENT, fontsize=12, fontweight="bold",
                     pad=12, loc="left")


def _fig_to_b64(fig) -> str:
    with io.BytesIO() as buf:
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor(), edgecolor="none")
        plt.close(fig)
        return base64.b64encode(buf.getvalue()).decode()


def _esc(v) -> str:
    if v is None:
        return ""
    s = str(v)
    return (s.replace("&", "&amp;").replace("<", "&lt;")
             .replace(">", "&gt;").replace('"', "&quot;"))


def _fmt(v, ndigits=3):
    if v is None or v == "":
        return ""
    if isinstance(v, float):
        if math.isnan(v):
            return ""
        return f"{v:.{ndigits}f}"
    return v


def _chart_score_ranking(df, score_col: str, filename_col: str = "文件名") -> Optional[str]:
    """综合得分排名横向条形图：每文件一条，按得分降序，颜色随分值渐变。
    返回 base64 PNG 或 None（无有效得分时）。"""
    import pandas as _pd
    sub = df[[filename_col, score_col]].copy()
    sub[score_col] = _pd.to_numeric(sub[score_col], errors="coerce")
    sub = sub.dropna(subset=[score_col]).sort_values(score_col, ascending=True)  # 升序→底部最高
    if sub.empty:
        return None
    scores = sub[score_col].tolist()
    names = [str(n) for n in sub[filename_col].tolist()]
    # 文件名过长截断
    names = [n if len(n) <= 28 else n[:26] + "…" for n in names]
    n = len(names)
    # 自适应高度：每条 0.32 英寸，最小 3 英寸
    h = max(3.0, n * 0.32)
    fig, ax = plt.subplots(figsize=(9, h))
    _style_axes(ax, title="综合得分排名（高→低）")
    # 颜色按得分归一化映射红→黄→青绿
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("rank", ["#f87171", "#fbbf24", "#34d399"], N=256)
    mn, mx = min(scores), max(scores)
    rng = mx - mn if mx > mn else 1.0
    colors = [cmap((s - mn) / rng) for s in scores]
    y = list(range(n))
    bars = ax.barh(y, scores, color=colors, edgecolor=_DARK_BG, height=0.7, zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8, color=_FG)
    ax.set_xlabel("综合得分", color=_FG_DIM, fontsize=9)
    # 条右侧标注分值
    for yi, s in zip(y, scores):
        ax.text(s, yi, f" {s:.3f}", va="center", ha="left",
                fontsize=7.5, color=_FG, fontweight="600")
    ax.grid(axis="x", color=_GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    # 留出右侧标注空间
    ax.set_xlim(left=max(0, mn - rng * 0.05), right=mx + rng * 0.18)
    return _fig_to_b64(fig)


# ── 指标说明（附录） ──
# 键用显示名（与 metric_name_map 一致）；原始键通过 _display_name 映射后查表
_METRIC_DOCS = {
    "PESQ": ("PESQ", "感知语音质量评估", "−0.5 ~ 4.5", "将测试音频与参考音频对比，模拟人耳感知打分，值越高语音质量越好。"),
    "STOI": ("STOI", "短时客观可懂度", "0 ~ 1", "基于时频包络相关的可懂度指标，值越高语音越清晰可懂。"),
    "SISDR": ("SISDR", "尺度不变信号失真比", "可负值(dB)", "尺度不变的源信号分离质量指标，值越高失真越小。"),
    "WER": ("WER", "词错误率", "0 ~ 1+ (越低越好)", "ASR 转写文本与参考文本的编辑距离，值越低识别越准。"),
    "WCORR": ("WCORR", "词正确率", "0 ~ 1", "ASR 转写中正确词占比，与 WER 互补。"),
    "音色还原度": ("TCF", "音色还原度", "0 ~ 1", "基于说话人嵌入向量余弦相似度评估音色保真度，值越高音色越接近参考。"),
    "DNSMOS": ("DNSMOS", "深度噪声抑制 MOS", "1 ~ 5", "基于深度网络的无参考语音质量预测，含 OVRL/SIG/BAK/P808 子项。"),
    "NISQA": ("NISQA", "神经网络语音质量评估", "1 ~ 5", "无参考语音质量评估，含 mos_pred/noi_pred/dis_pred/col_pred/loud_pred 子项。"),
    "Scoreq": ("Scoreq", "Scoreq 客观评分", "1 ~ 5", "无参考语音质量预测模型评分。"),
    "UTMOS": ("UTMOS", "UTMOS 强预测评分", "1 ~ 5", "基于域适应的无参考 MOS 预测，对强失真更鲁棒。"),
    "DNSMOS-C/NISQA": ("DNSMOS-C", "DNSMOS-C（NISQA 训练集）", "1 ~ 5", "DNSMOS-C 模型在 NISQA 训练集上的客观评分。"),
    "DNSMOS-C/BVCC": ("DNSMOS-C", "DNSMOS-C（BVCC 训练集）", "1 ~ 5", "DNSMOS-C 模型在 BVCC 训练集上的客观评分。"),
    "DNSMOS-C/Tencent": ("DNSMOS-C", "DNSMOS-C（Tencent 训练集）", "1 ~ 5", "DNSMOS-C 模型在 Tencent 训练集上的客观评分。"),
    "DNSMOSPro/NISQA": ("DNSMOSPro", "DNSMOSPro（NISQA 训练集）", "1 ~ 5", "DNSMOSPro 模型在 NISQA 训练集上的客观评分。"),
    "DNSMOSPro/BVCC": ("DNSMOSPro", "DNSMOSPro（BVCC 训练集）", "1 ~ 5", "DNSMOSPro 模型在 BVCC 训练集上的客观评分。"),
    "DNSMOSPro/VCC2018": ("DNSMOSPro", "DNSMOSPro（VCC2018 训练集）", "1 ~ 5", "DNSMOSPro 模型在 VCC2018 训练集上的客观评分。"),
    # ── SAM-Audio Judge ──
    "SAM-Judge总体": ("SAM-Audio Judge", "Judge 总体质量", "1 ~ 5", "Meta SAM-Audio 无参考裁判模型对音频作为『干净语音提取结果』的总体达标程度评分（恒等口径）。"),
    "SAM-Judge保留度": ("SAM-Audio Judge", "Judge 内容保留度", "1 ~ 5", "该保的语音内容有没有保住（recall 维度）。"),
    "SAM-Judge干净度": ("SAM-Audio Judge", "Judge 干净度", "1 ~ 5", "不该有的噪声/干扰有没有去干净（precision 维度）。"),
    "SAM-Judge忠实度": ("SAM-Audio Judge", "Judge 忠实度", "1 ~ 5", "提取结果与文本描述『干净语音』的语义一致程度（faithfulness 维度）。"),
    # ── SNR 成分分析（docs/snr_scoring_deploy_plan_v2.md）──
    "噪底SNR(dB)": ("SNR成分分析", "噪底信噪比", "dB (越高越干净)",
        "VAD 划分语音/非语音帧后，语音帧 RMS 中位数与非语音帧 RMS P10 之比。纯能量统计，无分布漂移风险，可与硬件噪底规格直接比对；只测停顿处稳态底噪，语音期间的非稳态干扰看人声残留SNR。"
        "【档位参考】>25dB 优秀（底噪几乎不可闻）；15~25dB 正常室内水平；8~15dB 偏吵（明显底噪，设备风扇/空调贴近级别）；<8dB 很差（持续嗡鸣/电流声级别）。"
        "【前提】语音帧占比过低（<0.3）时本值不可信，勿单独解读。"),
    "语音帧占比": ("SNR成分分析", "语音帧占比", "0 ~ 1",
        "VAD 判定为语音的帧占比，SNR 成分分析的可信度门槛，建议最先看：≥0.3 各列可信；<0.3 素材缺少语音锚点，噪底SNR不可信，只看人声残留列。"),
    "人声残留SNR(dB)": ("SNR成分分析", "人声残留信噪比", "dB (越高越干净)",
        "音频分离出人声轨道后的残差法测量：人声功率/非人声残差功率。衡量 BGM、其他人声、混响等非人声成分总量。"
        "【档位参考】>30dB 已达分离误差天花板，视作干净；15~30dB 有可感知背景成分但人声主导；5~15dB 显著污染（背景与人声能量差在10倍以内）；<5dB 严重（接近一半能量不是主说话人）。"
        "【定位】与最差1s窗的差值大=污染集中在局部时段，值得回去听那几秒；差值小=全程均匀污染。"),
    "人声残留SNR最差1s窗(dB)": ("SNR成分分析", "最差1s窗残差SNR", "dB",
        "按 1s 窗切片的窗级残差SNR取 P10，定位局部污染（整段均值会被干净段稀释）。与人声残留SNR的差值是污染分布信息：差值>8dB 说明存在明显的局部污染时段。"),
    "残差能量占比(%)": ("SNR成分分析", "残差能量占比", "% (越低越好)",
        "残差能量占混音总能量的百分比，与人声残留SNR互为印证。线性量纲适合跨文件排序与直观汇报：42% 可直接读作『这段录音里接近一半能量不是主说话人』。"),
    "残差归因": ("SNR成分分析", "残差成分鉴定", "文本",
        "残差轨道的音频分类结果（top-3 中文粗类）。低人声残留SNR时先看此列再下结论：音乐=BGM/电视声污染（拾音器场景最典型）；人声=重叠说话（可能并非质量问题，多人对话是正常场景）；噪声/电流声=环境底噪，与噪底SNR交叉印证；其他=降噪残留/非稳态成分。"
        "【注意】残差能量占比很低（<1%）时残差本身就是分离误差，归因分数无意义，勿解读。"),
    # ── 音乐质量指标 ──
    "ViSQOL": ("ViSQOL", "虚拟语音质量客观侦听器", "0 ~ 5", "Google 全参考音频质量指标（Audio 模式），基于频谱时间相似度打分，对频响/编码类损伤最敏感。"),
    "PEAQb": ("PEAQb", "感知音频评估（基本版）", "−4 ~ 0 (ODG)", "全参考音频质量指标，输出客观失真分级 ODG，动态范围宽；深损伤档可能无数值输出（显示为空）。"),
    "旋律F0偏差": ("旋律F0偏差", "帧级基频偏差 p90", "半音 (越低越好)", "SwiftF0 帧级 F0 提取后与参考对齐计算基频偏差的 90 分位（半音），衡量旋律存活度，仅对有声片段有效。"),
    "有声帧占比": ("有声帧占比", "双侧重叠有声帧比例", "0 ~ 1", "参考与被测均有可信 F0 的帧占比，过低说明素材基本无人声/旋律，F0 偏差指标不适用。"),
    "AudioBox-PQ": ("AudioBox-PQ", "Audiobox Aesthetics 感知质量", "1 ~ 10", "Meta 无参考多维美学评估的感知质量轴，对压缩/轻削波敏感，可商用许可。"),
    "AudioBox-CU": ("AudioBox-CU", "Audiobox Aesthetics 有用性", "1 ~ 10", "Meta 无参考多维美学评估的内容有用性轴，与音质相关性弱，作参考列。"),
        "带宽压损(Hz)": ("PEAQ损伤明细", "带宽压损", "Hz (越低越好)", "PEAQ MOV：参考带宽减被测带宽，正值说明被测高频带宽被压缩。"),
    "噪声掩蔽比": ("PEAQ损伤明细", "总噪声掩蔽比 NMR", "dB (越低越好)", "PEAQ MOV：噪声超出掩蔽阈的平均量，衡量可闻噪声。"),
    "调制差": ("PEAQ损伤明细", "平均调制差 ModDiff1", "越低越好", "PEAQ MOV：时间包络调制差异，反映瞬态/动态失真。"),
    "失真块占比": ("PEAQ损伤明细", "平均失真块 ADB", "越低越好", "PEAQ MOV：严重失真块的局部占比。"),
    "谐波结构误差": ("PEAQ损伤明细", "谐波结构误差 EHS", "越低越好", "PEAQ MOV：谐波结构差异，反映音色结构变化。"),
    "噪声响度": ("PEAQ损伤明细", "RMS 噪声响度", "sone (越低越好)", "PEAQ MOV：响度域的噪声强度。"),
    "SE连贯性": ("SongEval", "连贯性 Coherence", "约 0 ~ 10", "SongEval 五维无参考评分之一，衡量音乐结构连贯程度。"),
    "SE音乐性": ("SongEval", "音乐性 Musicality", "约 0 ~ 10", "SongEval 五维无参考评分之一，衡量音乐表现力。"),
    "SE记忆度": ("SongEval", "记忆度 Memorability", "约 0 ~ 10", "SongEval 五维无参考评分之一，衡量旋律可记忆程度。"),
    "SE清晰度": ("SongEval", "清晰度 Clarity", "约 0 ~ 10", "SongEval 五维无参考评分之一，衡量音乐清晰程度。"),
    "SE自然度": ("SongEval", "自然度 Naturalness", "约 0 ~ 10", "SongEval 五维无参考评分之一，衡量音乐自然程度。"),
    "低频带SISDR": ("多分频带", "低频带 SISDR (<250Hz)", "可负值(dB)", "低频带分带失真比，定位低频不足/低频浑浊类损伤。"),
    "中频带SISDR": ("多分频带", "中频带 SISDR (250-2kHz)", "可负值(dB)", "中频带分带失真比，人声/主旋律核心频段。"),
    "高频带SISDR": ("多分频带", "高频带 SISDR (>2kHz)", "可负值(dB)", "高频带分带失真比，定位高频发闷/细节丢失类损伤。"),
    "音符命中率": ("音符级诊断", "音符命中率", "0 ~ 1", "GAME 转谱 + DualDTW 对齐后，(命中+替换)/(命中+替换+漏失)，衡量旋律存活度。"),
    "音高偏差": ("音符级诊断", "音高偏差率", "0 ~ 1 (越低越好)", "1 − pitch_score/100，上游按音分误差加权的音准得分残差。"),
    "节奏偏差": ("音符级诊断", "节奏偏差率", "0 ~ 1 (越低越好)", "1 − rhythm_score/100，上游按起音/时值误差加权的节奏得分残差。"),
    "匹配方式": ("参考匹配", "参考匹配方式", "文本", "same_name_aligned=同名+指纹定位对齐；fingerprint_aligned=指纹内容匹配；same_name_raw=同名直用未对齐。"),
    "命中参考": ("参考匹配", "命中的参考文件", "文件名", "指纹/同名匹配命中的整曲参考文件名。"),
    "参考内偏移(s)": ("参考匹配", "录音起点在整曲参考中的位置", "秒", "0 表示从头对齐；配合指纹定位可知录音对应整曲哪一段。"),
    "对齐质量": ("参考匹配", "对齐质量", "0 ~ 1", "对齐产物与被测的逐样本余弦相似度；低于 0.3 视为假匹配已被拒绝（此时无参考列空）。"),
    "综合得分": ("综合得分", "加权综合评分", "依权重", "按 config.yaml 权重对各指标加权汇总的最终得分。"),
    "final_scores": ("综合得分", "加权综合评分", "依权重", "按 config.yaml 权重对各指标加权汇总的最终得分。"),
}

# 原始结果键名 → 显示名（与 mos.py metric_name_map 一致）
_RAW_NAME_MAP = {
    "pesq": "PESQ", "stoi": "STOI", "sisdr": "SISDR",
    "wer": "WER", "wcorr": "WCORR", "tcf": "音色还原度",
    "dnsmos": "DNSMOS", "nisqa": "NISQA", "scoreq": "Scoreq", "utmos": "UTMOS",
    "dnsmosc_nisqa": "DNSMOS-C/NISQA", "dnsmosc_bvcc": "DNSMOS-C/BVCC",
    "dnsmosc_tencent": "DNSMOS-C/Tencent",
    "dnsmospro_nisqa": "DNSMOSPro/NISQA", "dnsmospro_bvcc": "DNSMOSPro/BVCC",
    "dnsmospro_vcc2018": "DNSMOSPro/VCC2018",
    # SAM-Audio Judge 结果键（Excel 列是原始键）
    "judge_overall": "SAM-Judge总体", "judge_recall": "SAM-Judge保留度",
    "judge_precision": "SAM-Judge干净度", "judge_faithfulness": "SAM-Judge忠实度",
    # SNR 成分分析结果键
    "noise_floor_snr": "噪底SNR(dB)", "speech_ratio": "语音帧占比",
    "vocals_resid_snr": "人声残留SNR(dB)", "vocals_resid_snr_p10": "人声残留SNR最差1s窗(dB)",
    "resid_energy_share": "残差能量占比(%)", "residual_attribution": "残差归因",
    # 音乐质量指标原始键
    "visqol": "ViSQOL", "peaq_odg": "PEAQb",
    "mf0_dev_p90": "旋律F0偏差", "mf0_voiced_ratio": "有声帧占比",
    "ab_pq": "AudioBox-PQ", "ab_cu": "AudioBox-CU",
        "peaq_mov_bandwidth": "带宽压损(Hz)", "peaq_mov_nmr": "噪声掩蔽比",
    "peaq_mov_moddiff": "调制差", "peaq_mov_adb": "失真块占比",
    "peaq_mov_ehs": "谐波结构误差", "peaq_mov_noise_loud": "噪声响度",
    "se_coherence": "SE连贯性", "se_musicality": "SE音乐性",
    "se_memorability": "SE记忆度", "se_clarity": "SE清晰度",
    "se_naturalness": "SE自然度",
    "band_low_sisdr": "低频带SISDR", "band_mid_sisdr": "中频带SISDR",
    "band_high_sisdr": "高频带SISDR",
    "note_f1": "音符命中率", "note_pitch_dev": "音高偏差",
    "note_rhythm_dev": "节奏偏差",
    "final_scores": "综合得分",
}


def _display_name(col: str) -> str:
    """原始列名转显示名；已知显示名原样返回。"""
    return _RAW_NAME_MAP.get(col, col)


def _html_cover(task: dict, stats: dict) -> str:
    meta = [
        ("任务 ID", task.get("task_id", "")),
        ("文件数", task.get("file_count", "")),
        ("创建时间", _fmt_dt(task.get("created_at"))),
        ("完成时间", _fmt_dt(task.get("updated_at"))),
        ("评分用户", task.get("user", "")),
        ("所选指标", task.get("metrics_text", "")),
    ]
    meta_html = "".join(f"<div><b>{_esc(k)}</b>{_esc(v)}</div>" for k, v in meta)
    return f"""
    <div class="cover">
      <h1>MOS 客观评分报表</h1>
      <div style="font-size:15px;color:#475569;margin-top:8px">{_esc(task.get('task_id','')[:8])}</div>
      <div class="meta">{meta_html}</div>
    </div>"""


def _fmt_dt(s) -> str:
    if not s:
        return ""
    # ISO 字符串取前 19 位即 yyyy-mm-ddTHH:MM:SS，替换 T 为空格
    s = str(s)
    return s[:19].replace("T", " ") if len(s) >= 19 else s


def _html_stat_cards(stats: dict) -> str:
    cards = [
        (stats.get("avg", "-"), "综合得分均值"),
        (stats.get("max", "-"), "最高分"),
        (stats.get("min", "-"), "最低分"),
        (stats.get("std", "-"), "标准差"),
    ]
    return '<div class="cards">' + "".join(
        f'<div class="card"><div class="num">{_fmt(n)}</div><div class="lbl">{l}</div></div>'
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


def _heat_color(mn: float, mx: float, v: float) -> str:
    """按 [mn,mx] 归一化 v，返回低分红→中性→高分绿的 CSS 背景色。"""
    if v is None or isinstance(v, float) and math.isnan(v):
        return ""
    rng = mx - mn if mx > mn else 1.0
    t = (v - mn) / rng
    if t <= 0.5:
        k = t / 0.5
        r = round(254 - (254 - 248) * k)
        g = round(226 - (226 - 250) * k)
        b = round(226 - (226 - 252) * k)
    else:
        k = (t - 0.5) / 0.5
        r = round(248 - (248 - 220) * k)
        g = round(250 - (250 - 252) * k)
        b = round(252 - (252 - 231) * k)
    return f"background-color:rgb({r},{g},{b})"


def _html_metric_summary(df) -> str:
    """各数值指标的统计汇总表：均值/标准差/最小/中位/最大/样本数。"""
    import pandas as _pd
    if df is None or df.empty:
        return '<p class="note">暂无数据</p>'
    headers = ["指标", "均值", "标准差", "最小值", "中位数", "最大值", "样本数"]
    rows = []
    for c in df.columns:
        if c in ("文件名", "file", "final_scores", "综合得分"):
            continue
        nums = _pd.to_numeric(df[c], errors="coerce").dropna()
        if nums.empty:
            continue
        rows.append([
            _display_name(c),
            f"{nums.mean():.3f}",
            f"{nums.std():.3f}",
            f"{nums.min():.3f}",
            f"{nums.median():.3f}",
            f"{nums.max():.3f}",
            int(nums.count()),
        ])
    if not rows:
        return '<p class="note">暂无数值指标</p>'
    return _html_table(headers, rows)


# 明细表每组最多指标列数。文件名列每张子表都重复以便对照。
# 全量指标可达 25 列，单表 + nowrap 会横向溢出 A4 横向页宽，故按组拆分。
DETAIL_MAX_METRIC_COLS = 12


def _html_detail_table(df) -> str:
    """逐文件逐指标明细表，横向页面小字号，数值列按 min/max 红绿色阶着色。

    指标列数超过每组上限时按组拆成多张子表，文件名列在每张子表重复。
    """
    import pandas as _pd
    if df is None or df.empty:
        return '<p class="note">暂无结果数据</p>'
    raw_cols = list(df.columns)
    # 预计算每数值列的 min/max
    col_stats = {}
    for c in raw_cols:
        if c in ("文件名", "file"):
            continue
        nums = _pd.to_numeric(df[c], errors="coerce").dropna()
        if not nums.empty:
            col_stats[c] = (float(nums.min()), float(nums.max()))

    def _cell(c, v):
        if isinstance(v, float):
            if math.isnan(v):
                txt = "-"
                style = ""
            else:
                txt = f"{v:.4f}"
                st = col_stats.get(c)
                style = f' style="{_heat_color(st[0], st[1], v)}"' if st else ""
        elif v is None:
            txt, style = "-", ""
        else:
            txt, style = v, ""
        return f"<td{style}>{_esc(txt)}</td>"

    # 按组拆列：文件名列恒在首位，其余指标列按上限分组
    file_col = next((c for c in raw_cols if c in ("文件名", "file")), None)
    metric_cols = [c for c in raw_cols if c != file_col]
    groups = []
    for i in range(0, len(metric_cols), DETAIL_MAX_METRIC_COLS):
        g = metric_cols[i:i + DETAIL_MAX_METRIC_COLS]
        groups.append(([file_col] if file_col else []) + g)
    if not groups:  # 只有文件名列
        groups = [[file_col]]

    total_groups = len(groups)
    html = ""
    for gi, cols in enumerate(groups):
        headers = [_display_name(c) for c in cols]
        body = ""
        for _, row in df.iterrows():
            body += "<tr>" + "".join(_cell(c, row[c]) for c in cols) + "</tr>"
        th = "".join(f"<th>{_esc(h)}</th>" for h in headers)
        if total_groups > 1:
            html += (f'<p class="note">指标 {gi + 1}/{total_groups}'
                     f'（第 {gi * DETAIL_MAX_METRIC_COLS + 1}-'
                     f'{min((gi + 1) * DETAIL_MAX_METRIC_COLS, len(metric_cols))} 项，共 {len(metric_cols)} 项）</p>')
        html += f'<table class="detail"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>'
    return html


def _html_appendix(metric_keys: list) -> str:
    """指标说明附录，只列出本任务涉及的指标。"""
    seen = []
    for k in metric_keys:
        name = _display_name(k)
        if name in ("文件名", "file"):
            continue
        doc = _METRIC_DOCS.get(name)
        if doc and name not in [d[0] for d in seen]:
            seen.append((name,) + doc)
    if not seen:
        return ""
    headers = ["指标", "缩写", "全称", "取值范围", "说明"]
    rows = [(k, abbr, full, rng, desc) for k, abbr, full, rng, desc in seen]
    return f'<h2>指标说明</h2>' + _html_table(headers, rows)


_CSS = """
@page { size: A4 landscape; margin: 1.4cm 1.2cm; }
@page :first { size: A4 portrait; }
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
.chart img { max-width: 95%; border: 1px solid #e2e8f0; border-radius: 6px; }
.chart.rank img { max-height: 24cm; }
table { border-collapse: collapse; width: 100%; margin: 6px 0 14px; font-size: 10px; }
th { background: #2563eb; color: #fff; font-weight: 600; padding: 6px 8px; text-align: left; }
td { border: 1px solid #e2e8f0; padding: 5px 8px; }
tr:nth-child(even) td { background: #f8fafc; }
table.detail { font-size: 8px; }
table.detail th, table.detail td { padding: 3px 5px; white-space: nowrap; }
.note { color: #64748b; font-size: 10px; margin: 4px 0; }
"""


def build_mos_report_pdf(task: dict, df) -> bytes:
    """生成 MOS 结果 PDF 报表。

    Args:
        task: 任务元数据 dict，含 task_id/created_at/updated_at/user/selected_metrics
              及 file_count/metrics_text（由调用方补全）。
        df: 结果 DataFrame（从 Excel 读入），列为指标名。

    Returns:
        PDF bytes。
    """
    from weasyprint import HTML

    parts = []

    # ── 综合得分统计 ──
    stats = {}
    score_col = None
    if df is not None and not df.empty:
        import pandas as _pd
        # 综合得分列名可能是 final_scores（原始键）或 综合得分（显示名）
        for cand in ("final_scores", "综合得分"):
            if cand in df.columns:
                score_col = cand
                break
        if score_col:
            scores = _pd.to_numeric(df[score_col], errors="coerce").dropna()
            if not scores.empty:
                stats = {
                    "avg": round(float(scores.mean()), 3),
                    "min": round(float(scores.min()), 3),
                    "max": round(float(scores.max()), 3),
                    "std": round(float(scores.std()), 3),
                }

    parts.append(_html_cover(task, stats))

    # 概览统计卡片
    if stats:
        parts.append('<h2>综合得分统计</h2>')
        parts.append(_html_stat_cards(stats))

    # ── 综合得分排名条形图 ──
    if df is not None and not df.empty and score_col:
        filename_col = "文件名" if "文件名" in df.columns else ("file" if "file" in df.columns else df.columns[0])
        img = _chart_score_ranking(df, score_col, filename_col)
        if img:
            parts.append('<h2>综合得分排名</h2>')
            parts.append(f'<div class="chart rank"><img src="data:image/png;base64,{img}"></div>')

    # ── 各指标统计汇总表 ──
    if df is not None and not df.empty:
        parts.append('<h2>指标统计汇总</h2>')
        parts.append(_html_metric_summary(df))

    # ── 完整结果明细表 ──
    parts.append('<h2>完整结果明细</h2>')
    parts.append(_html_detail_table(df))

    # ── 指标说明附录 ──
    metric_keys = list(df.columns) if df is not None else []
    appendix = _html_appendix(metric_keys)
    if appendix:
        parts.append(appendix)

    html = (f"<!DOCTYPE html><html><head><meta charset=\"utf-8\">"
            f"<style>{_CSS}</style></head><body>{''.join(parts)}</body></html>")
    return HTML(string=html).write_pdf()
