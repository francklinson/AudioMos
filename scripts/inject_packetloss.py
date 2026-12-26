#!/usr/bin/env python
"""
音频丢包注入脚本（离线，不接入服务）

研究目标：无线音箱在多少【丢包率】下用户能感知异常 → 反控无线质量门限。

场景建模：
  无线音箱两种包配置：一个包 = 2ms 音频，或一个包 = 10ms 音频。
  本轮测【均匀丢包】：丢包事件彼此孤立（每次只丢一个包），缺口大小 = 包大小。
  此模型下「丢包率」=「缺失占比」（每次丢一个包大小的连续块，散布在全段），
  横轴直接对应可控制的无线丢包率。

  连续丢包（突发）另作一个实验，不在本脚本范围。

两种包配置 × 两种 PLC（丢包补偿）方案 = 4 条曲线：
  1) 2ms 包 / 补0       pkt2   孤立丢包，缺口 2ms 填静音（时长不变）
  2) 2ms 包 / 直接丢弃  pkt2   孤立丢包，缺口 2ms 跳过前移（时长缩短）
  3) 10ms 包 / 补0      pkt10  孤立丢包，缺口 10ms 填静音（时长不变）
  4) 10ms 包 / 直接丢弃 pkt10  孤立丢包，缺口 10ms 跳过前移（时长缩短）

PLC 方案：
  zerofill（补0）      丢包处填静音 → 听感「咔哒/断裂/静音缺口」，时长不变
  discard（直接丢弃）  丢包处跳过、后续前移 → 听感「时间压缩/波形跳变咔哒」，时长缩短

丢包率档位：0 / 0.05 / 0.1 / 0.2 / 0.5 / 1 / 3 / 5 %
  含 0%（clean，测虚警率）。低段细分 0.05~1% 感知临界区 + 3%/5% 退化锚点。
  缺口数 = round(总时长 × 丢包率 / 包大小)，均匀随机散布、不重叠。
  大包(10ms)在极低丢包率(<0.1%)时缺口数取整为 1 → 反映「大包低丢包率要么丢一个
  要么不丢」的量化特性，符合真实。
  0% 丢包两种 PLC 相同，只生成一份。

语料来源：data/ref/ 下指定音频（混合人声 16kHz + 音乐 48kHz，各自原始采样率保留）
输出：    data/packetloss/clean/   clean 副本
          data/packetloss/lossy/   丢包注入后音频
          data/packetloss/manifest.csv   条件清单

采样率策略：每素材用其【原始采样率】处理，不降采样（音乐 48k 保留高频）。
  包大小按时间定义，样本数 = round(sr × pkt_ms / 1000)，随采样率变。

命名规范：<cond>_<plc>__<src>.wav，condition_id = pkt<pkt_ms>_R<丢包率编码>，plc: z=补0/d=直接丢弃
  例：pkt10_R050_z__ref_001.wav   = 10ms包 / 丢包率0.5% / 补0 / ref_001
      pkt10_R050_d__ref_001.wav   = 10ms包 / 丢包率0.5% / 直接丢弃 / ref_001
      pkt10_R000__ref_001.wav     = 10ms包 / 0% clean（两种 PLC 共用）

用法：
  .venv/bin/python scripts/inject_packetloss.py                          # 默认 ref_001~004，两种PLC
  .venv/bin/python scripts/inject_packetloss.py --plc zerofill           # 仅补0
  .venv/bin/python scripts/inject_packetloss.py --refs ref_001.wav 渡口.wav ...
  .venv/bin/python scripts/inject_packetloss.py --seed 42                # 固定种子可复现
"""
import argparse
import csv
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

# ── 路径 ──────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
REF_DIR = ROOT / "data" / "ref"
OUT_DIR = ROOT / "data" / "packetloss"
CLEAN_DIR = OUT_DIR / "clean"
LOSSY_DIR = OUT_DIR / "lossy"
MANIFEST = OUT_DIR / "manifest.csv"

# ── 实验设计 ──────────────────────────────────────────
# 包大小（ms）：每种包配置一条曲线。对应无线音箱两种实现。
PKT_SIZES_MS = [2, 10]
# 丢包率（%）：横轴。含 0% 测虚警。均匀丢包下丢包率=缺失占比。
# 低段加密以测准感知阈值（实测阈值落 0.02~0.04%），高段聚焦实际可感知区间。
LOSS_RATES = [0.0, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
# 突发深度（连续丢几个包）：深度1=均匀丢包，>1=突发丢包。
# 缺口大小 = 突发深度 × 包大小。突发深度越大→缺口越大越疏。
BURST_DEPTHS = [1, 2, 4, 8]
# 突发窗内丢包密度（%）：G.1020 B.2.3 要求的维度。100%=整窗连续丢（与历史数据兼容），
# <100%=窗长不变、窗内按 ρ 概率逐包丢——区分「连续大洞」与「窗内散布」两种突发质感。
# 第二轮突发实验用，默认仅 100。
DENSITIES = [100]


def _build_conditions():
    """生成 (pkt_ms, loss_pct) 全组合（默认突发深度1=均匀）。
    condition_id 用 pkt 前缀区分曲线。"""
    conds = []
    for pkt in PKT_SIZES_MS:
        for rate in LOSS_RATES:
            conds.append((pkt, rate))
    return conds


CONDITIONS = _build_conditions()  # [(pkt_ms, loss_pct), ...]


def rate_tag(rate: float) -> str:
    """丢包率编码（%×100 取整，宽3位，字符串排序自然有序）：
    0%->R000, 0.05%->R005, 0.5%->R050, 1%->R100, 5%->R500"""
    code = int(round(rate * 100))
    return f"R{code:03d}"


def pkt_tag(pkt_ms: int) -> str:
    return f"pkt{pkt_ms}"


def burst_tag(burst_depth: int) -> str:
    """突发深度编码：深度1=b1(均匀), 深度2=b2, 深度4=b4, 深度8=b8"""
    return f"b{burst_depth}"


def condition_id(pkt_ms: int, rate: float, burst_depth: int = 1) -> str:
    """pkt10_b4_R050 = 10ms包 / 突发深度4 / 丢包率0.5%。
    同一曲线内按丢包率区分，不同曲线靠 pkt+burst 前缀。深度1省略 b1。"""
    bt = burst_tag(burst_depth) if burst_depth > 1 else "b1"
    return f"{pkt_tag(pkt_ms)}_{bt}_{rate_tag(rate)}"


def select_gap_starts(n_samples: int, gap_samples: int, loss_pct: float, rng):
    """返回缺口起始样本索引列表（缺口不重叠）。

    均匀丢包：缺口数 = round(总时长 × 丢包率 / 包大小) = round(n × pct / (100×gap))
    定数抽样：先定缺口数再均匀放置，保证每个文件的实际丢包率一致、可复现。
    低丢包率下缺口数取整可能为 0 → 无缺失（=clean）。"""
    if loss_pct <= 0 or n_samples == 0 or gap_samples <= 0:
        return []

    total_missing = n_samples * loss_pct / 100.0
    n_gaps = int(round(total_missing / gap_samples))
    if n_gaps <= 0:
        return []

    n_gaps = min(n_gaps, n_samples // gap_samples)  # 不超过能放下的数量
    if n_gaps <= 0:
        return []

    # 区间划分法：把信号分成 n_gaps 个等宽槽，每槽内随机放一个缺口，天然不重叠。
    slot_width = n_samples / n_gaps
    starts = []
    for i in range(n_gaps):
        slot_start = int(i * slot_width)
        slot_end = int((i + 1) * slot_width) - gap_samples
        if slot_end < slot_start:
            slot_end = slot_start
        s = int(rng.integers(slot_start, slot_end + 1))
        starts.append(min(s, n_samples - gap_samples))
    return starts


def apply_gaps_zerofill(sig: np.ndarray, gap_samples: int, starts: list) -> np.ndarray:
    """PLC=补0：对信号置零若干缺口（每个 gap_samples 样本）。时长不变，听感是静音缺口。"""
    out = sig.copy()
    for s in starts:
        out[s:s + gap_samples] = 0.0
    return out


def apply_gaps_discard(sig: np.ndarray, gap_samples: int, starts: list) -> np.ndarray:
    """PLC=直接丢弃：删除丢包位置的样本，后续样本前移。时长缩短（缩短量=丢包率×时长），
    听感是时间压缩 + 波形在断点处跳变（咔哒）。"""
    if not starts:
        return sig
    mask = np.ones(len(sig), dtype=bool)
    for s in starts:
        mask[s:s + gap_samples] = False
    return sig[mask]


def apply_density_gaps(sig: np.ndarray, pkt_samples: int, burst_len_pkts: int,
                       density_pct: float, starts: list, rng,
                       plc: str = "zerofill") -> np.ndarray:
    """密度维注入（G.1020 B.2.5 burst density）：突发窗长 = burst_len_pkts 个包，
    窗起点由 select_gap_starts 确定，窗内每个包按 density_pct 概率独立丢。
    ρ=100 时退化为整窗连续丢（与历史数据兼容）。

    与 apply_gaps_* 的区别：不是每窗一个完整缺口，而是窗内按 ρ 散布丢——
    「窗长 8 包 ρ=50%」的听感（4 个 1 包小洞挤在一起）≠「深度 4 连续丢」。
    这正是 G.1020 B.2.3 警告的：只按连续丢失长度刻画突发，会漏掉长周期高密度窗的效应。
    """
    if not starts or density_pct <= 0 or pkt_samples <= 0:
        return sig
    if density_pct >= 100:
        # 整窗连续丢：直接复用整窗缺口逻辑
        gap = pkt_samples * burst_len_pkts
        if plc == "discard":
            return apply_gaps_discard(sig, gap, starts)
        return apply_gaps_zerofill(sig, gap, starts)
    if plc == "discard":
        mask = np.ones(len(sig), dtype=bool)
        for s in starts:
            for k in range(burst_len_pkts):
                if rng.random() * 100.0 < density_pct:
                    a = s + k * pkt_samples
                    mask[a:min(a + pkt_samples, len(sig))] = False
        return sig[mask]
    out = sig.copy()
    for s in starts:
        for k in range(burst_len_pkts):
            if rng.random() * 100.0 < density_pct:
                a = s + k * pkt_samples
                out[a:min(a + pkt_samples, len(sig))] = 0.0
    return out


def process_one(clean_path: Path, pkt_ms: int, loss_pct: float, rng,
                plc: str = "zerofill", burst_depth: int = 1):
    """读 clean，按包大小×突发深度×丢包率×PLC 注入丢包，返回 (受损信号, 采样率)。
    用素材【原始采样率】处理，不降采样。包大小按时间定义，样本数随采样率变。
    burst_depth: 连续丢几个包，缺口大小 = burst_depth × pkt_ms。深度1=均匀丢包。
    plc: 'zerofill'=补0(时长不变) / 'discard'=直接丢弃(时长缩短)。"""
    sig, sr = sf.read(str(clean_path), dtype="float32")
    if sig.ndim > 1:
        sig = sig.mean(axis=1)   # 多声道→单声道

    pkt_samples = max(1, int(round(sr * pkt_ms / 1000.0)))  # 16k/2ms→32, 48k/10ms→480
    gap_samples = pkt_samples * burst_depth  # 突发：缺口 = 深度 × 包大小
    starts = select_gap_starts(len(sig), gap_samples, loss_pct, rng)
    if not starts:
        return sig, sr
    if plc == "discard":
        out = apply_gaps_discard(sig, gap_samples, starts)
    else:  # zerofill
        out = apply_gaps_zerofill(sig, gap_samples, starts)
    return out, sr


def main():
    ap = argparse.ArgumentParser(description="音频丢包注入（2ms/10ms包 × 突发深度 × 丢包率 × PLC）")
    ap.add_argument("--pkt", type=int, nargs="*", default=None,
                    help="只生成指定包大小(ms)，默认 2 和 10")
    ap.add_argument("--burst", type=int, nargs="*", default=None,
                    help="只生成指定突发深度(连续丢几包)，默认全档 [1,2,4,8]；1=均匀丢包")
    ap.add_argument("--plc", choices=["zerofill", "discard", "both"], default="both",
                    help="PLC方案：zerofill=补0 / discard=直接丢弃 / both=两种都生成（默认）")
    ap.add_argument("--seed", type=int, default=20260816, help="随机种子（可复现）")
    ap.add_argument("--refs", nargs="*", default=None,
                    help="指定语料文件名（默认 ref_001~004）")
    args = ap.parse_args()

    if not REF_DIR.exists():
        print(f"[错误] 参考音频目录不存在: {REF_DIR}", file=sys.stderr)
        sys.exit(1)

    refs = args.refs or [f"ref_00{i}.wav" for i in range(1, 5)]
    ref_paths = [REF_DIR / r for r in refs]
    for p in ref_paths:
        if not p.exists():
            print(f"[错误] 语料不存在: {p}", file=sys.stderr)
            sys.exit(1)

    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    LOSSY_DIR.mkdir(parents=True, exist_ok=True)

    # 复制 clean 到统一入口（0% 丢包即 clean，所有曲线的 0% 相同）
    for p in ref_paths:
        shutil.copy2(p, CLEAN_DIR / p.name)

    # 过滤包大小、突发深度与 PLC 方案
    pkts = args.pkt if args.pkt else PKT_SIZES_MS
    bursts = args.burst if args.burst else BURST_DEPTHS
    plcs = ["zerofill", "discard"] if args.plc == "both" else [args.plc]

    plc_short = {"zerofill": "z", "discard": "d"}  # 文件名缩写：z=补0, d=直接丢弃

    rows = []
    generated = set()
    for plc in plcs:
        for pkt_ms in pkts:
            for burst_depth in bursts:
                for rate in LOSS_RATES:
                    cid = condition_id(pkt_ms, rate, burst_depth)
                    for rp in ref_paths:
                        # 0% 丢包所有曲线相同，只生成一份（首次出现时）
                        if rate == 0.0:
                            zero_key = (pkt_ms, rp.name, "clean")
                            if zero_key in generated:
                                continue
                            generated.add(zero_key)
                        else:
                            key = (cid, plc, rp.name)
                            if key in generated:
                                continue
                            generated.add(key)

                        # 2026-11-21 评审修复（P0-7）：hash() 对 str/tuple 有
                        # PYTHONHASHSEED 随机化，跨进程不可复现（同 --seed 三次
                        # 跑出三套丢包位置）。改用 crc32 派生稳定种子，
                        # 与 gen_calibration_materials.stable_rng() 同口径。
                        from zlib import crc32 as _crc32
                        _key = "|".join(str(x) for x in (cid, plc, rp.name))
                        rng = np.random.default_rng(args.seed + _crc32(_key.encode()) % (2**32))
                        # 0% 丢包直接用 clean（不注入），其余按 PLC+突发 注入；均保留原始采样率
                        if rate == 0.0:
                            out_sig, out_sr = sf.read(str(rp), dtype="float32")
                            if out_sig.ndim > 1:
                                out_sig = out_sig.mean(axis=1)
                        else:
                            out_sig, out_sr = process_one(rp, pkt_ms, rate, rng, plc, burst_depth)
                        # 文件名：0% 不加 plc/burst 后缀（所有曲线共用）；非0% 加 plc 缩写
                        if rate == 0.0:
                            out_name = f"{cid}__{rp.stem}.wav"
                        else:
                            out_name = f"{cid}_{plc_short[plc]}__{rp.stem}.wav"
                        out_path = LOSSY_DIR / out_name
                        sf.write(str(out_path), out_sig, out_sr, subtype="PCM_16")

                        rows.append({
                            "file": out_name,
                            "src": rp.name,
                            "condition_id": cid,
                            "pkt_ms": pkt_ms,
                            "burst_depth": burst_depth,
                            "loss_pct": rate,
                            "plc": plc,
                            "is_clean": rate == 0.0,
                        })
                        plc_label = "补0" if plc == "zerofill" else "直接丢弃"
                        burst_label = "均匀" if burst_depth == 1 else f"突发{burst_depth}包"
                        gap_ms = burst_depth * pkt_ms
                        tag = f"{pkt_ms}ms包/{burst_label}(缺口{gap_ms}ms)/{plc_label}" + (f" 丢包率{rate}%" if rate > 0 else " [clean]")
                        print(f"[生成] {out_name}  ({tag})")

    # 写 manifest
    with open(MANIFEST, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "src", "condition_id",
                                          "pkt_ms", "burst_depth", "loss_pct", "plc", "is_clean"])
        w.writeheader()
        w.writerows(rows)

    n_conds = len({r["condition_id"] for r in rows})
    print()
    print(f"完成：clean {len(refs)} 条 → {CLEAN_DIR}")
    print(f"      lossy {len(rows)} 条（{n_conds} 条件）→ {LOSSY_DIR}")
    print(f"      manifest → {MANIFEST}")
    print()
    print("下一步：用 scripts/create_subjective_experiments.py 创建 detection 实验")
    print("  （4 条曲线：2ms包/10ms包 × 补0/直接丢弃，各含 0% clean 测虚警）")


if __name__ == "__main__":
    main()
