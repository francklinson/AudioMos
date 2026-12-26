#!/usr/bin/env python
"""
第二轮素材生成：音乐域(48k全带) + 突发密度维 ρ（离线，不接入服务）

承接 docs/quality_access/09/10 号文档的第二轮规划。三个缺口的素材：

缺口1 音乐域参数：48k 全带音乐语料注入
  无线同事确认固件 PLC = 补零 + 前移两种，与第一轮四格矩阵一致。
  音乐域预期映射曲线与语音不同（静音洞在音乐里更显眼），单独标定。
  配置：pkt(10ms) × plc(补0/丢弃) × rates(0/0.1/0.5/1/2/5/10%) × 3 音乐语料
  语料从 48k 音乐池选 3 条（渡口/加州旅馆/青藏高原），音乐试次耗时长，
  档位从 8 减到 7、语料从 4 减到 3（21 条/曲线，控制单次会话时长）。

缺口2 突发密度维：语音域，固定 10ms/补0（第二轮决定性实验）
  按 G.1020 B.2.5 burst density 定义，突发窗长 L 包、窗内按 ρ 概率丢包：
    组B：深度(2/4/8) × ρ(100%)    —— 与历史突发素材对齐 + 补 clean
    组C：深度8 × ρ(50/25%)        —— 密度维（G.1020 B.2.3 点名要求）
    外加：IBG 维（100/500/1000/2000/5000ms 突发间隔）素材暂不生成，
    等无线侧给实测丢包迹后按迹生成（GE 模型接口，见缺口3说明）。

缺口3 GE 丢包迹接口：暂不生成素材，但本脚本提供 trace 注入函数
  apply_packet_trace()——无线侧给出丢包迹（每包收/丢序列）后，
  直接按迹注入，绕过 select_gap_starts 的均匀假设。
  这样他们的 NTIA GE 模型合成的迹、实测迹，都能走同一条注入路径。

输出：
  data/packetloss/lossy/                      音频文件（与已有素材同目录）
  data/packetloss/round2_manifest.csv         第二轮清单（含 density 列）
  列：file,src,condition_id,pkt_ms,burst_depth,loss_pct,density,plc,is_clean,family,curve_id

用法：
  .venv/bin/python scripts/gen_round2_materials.py            # 全部生成
  .venv/bin/python scripts/gen_round2_materials.py --dry-run  # 只打印计划
"""
import argparse
import csv
import sys
from pathlib import Path
from zlib import crc32

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inject_packetloss import (  # noqa: E402
    REF_DIR, LOSSY_DIR, rate_tag, select_gap_starts,
    apply_density_gaps, apply_gaps_zerofill, apply_gaps_discard,
)

ROOT = Path(__file__).resolve().parent.parent
R2_MANIFEST = ROOT / "data" / "packetloss" / "round2_manifest.csv"

SEED = 20261101

# ── 缺口1 音乐域 ─────────────────────────────────────────
MUSIC_REFS = ["渡口.wav", "加州旅馆.wav", "青藏高原.wav"]
MUSIC_RATES = [0.0, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
MUSIC_CURVES = [(10, "zerofill", "music10_z"), (10, "discard", "music10_d")]

# ── 缺口2 突发密度维（语音域，10ms/补0）────────────────────
BurstS_REFS = ["ref_001.wav", "ref_002.wav", "ref_003.wav", "ref_004.wav"]
BurstS_PKT, BURSTS_PLC = 10, "zerofill"
# 组B：纯深度扫描（ρ=100%），档位与第一轮对齐 + 补 clean
DEPTH_RATES = [0.0, 0.1, 0.5, 1.0, 2.0]
DEPTH_CURVES = [2, 4, 8]
# 组C：密度扫描（深度8，ρ<100%）——G.1020 B.2.3 的决定性对比
DENSITY_RATES = [0.5, 1.0, 2.0]           # ρ<100% 时低丢包率难做准，取实用段
DENSITIES = [50.0, 25.0]


def stable_rng(*key_parts) -> np.random.Generator:
    key = "|".join(str(k) for k in key_parts)
    return np.random.default_rng(SEED + crc32(key.encode()) % (2**32))


# ── 缺口3 GE 丢包迹注入接口 ───────────────────────────────
def apply_packet_trace(sig: np.ndarray, pkt_ms: int, sr: int,
                       trace: list, plc: str = "zerofill") -> np.ndarray:
    """按外部丢包迹注入。trace 为 0/1 序列（1=丢），每元素对应一个包。

    这是给无线侧的接口：NTIA GE 模型合成迹 / 空口实测迹，转成 0/1 序列
    后直接注入，与 select_gap_starts 的均匀假设无关。
    迹长不足处以 0（收到）补齐，超出部分截断。
    """
    pkt = max(1, int(round(sr * pkt_ms / 1000.0)))
    n_pkts = (len(sig) + pkt - 1) // pkt
    t = np.zeros(n_pkts, dtype=bool)
    t[:min(len(trace), n_pkts)] = np.asarray(trace[:n_pkts], dtype=bool)
    mask = np.ones(len(sig), dtype=bool)
    for i, lost in enumerate(t):
        if not lost:
            continue
        a = i * pkt
        if plc == "discard":
            mask[a:min(a + pkt, len(sig))] = False
        # zerofill 天然是 0，无需操作
    if plc == "discard":
        return sig[mask]
    out = sig.copy()
    for i, lost in enumerate(t):
        if lost:
            a = i * pkt
            out[a:min(a + pkt, len(sig))] = 0.0
    return out


# ── 生成逻辑 ─────────────────────────────────────────────
def inject(src: Path, pkt_ms: int, loss_pct: float, plc: str,
           burst_depth: int = 1, density: float = 100.0, rng=None):
    """统一注入入口：density=100 走原有路径（保历史兼容），<100 走密度维。"""
    sig, sr = sf.read(str(src), dtype="float32")
    if sig.ndim > 1:
        sig = sig.mean(axis=1)
    if loss_pct <= 0:
        return sig, sr
    pkt = max(1, int(round(sr * pkt_ms / 1000.0)))
    gap = pkt * burst_depth
    if density >= 100.0:
        starts = select_gap_starts(len(sig), gap, loss_pct, rng)
        if plc == "discard":
            return apply_gaps_discard(sig, gap, starts), sr
        return apply_gaps_zerofill(sig, gap, starts), sr
    # 密度维：窗数按 ρ 补偿（等效丢包率 = loss_pct / (density/100)），
    # 窗内期望丢包量 = 窗数 × 窗长 × ρ = 目标丢包量
    eff_rate = loss_pct / (density / 100.0)
    starts = select_gap_starts(len(sig), gap, eff_rate, rng)
    out = apply_density_gaps(sig, pkt, burst_depth, density, starts, rng, plc)
    return out, sr


def gen_music(dry: bool) -> list[dict]:
    """缺口1：音乐域 48k 注入。"""
    rows = []
    for pkt_ms, plc, curve_id in MUSIC_CURVES:
        for rate in MUSIC_RATES:
            for ref in MUSIC_REFS:
                cid = f"m{pkt_ms}_b1_{rate_tag(rate)}" if rate > 0 else f"m{pkt_ms}_b1_R000"
                suffix = {"zerofill": "z", "discard": "d"}[plc] if rate > 0 else ""
                stem = f"{cid}{('_' + suffix) if suffix else ''}__{Path(ref).stem}"
                out_name = f"{stem}.wav"
                rows.append({
                    "file": out_name, "src": ref, "condition_id": cid,
                    "pkt_ms": pkt_ms, "burst_depth": 1, "loss_pct": rate,
                    "density": 100.0, "plc": plc, "is_clean": rate == 0.0,
                    "family": "music", "curve_id": curve_id,
                })
                if dry:
                    print(f"[计划] {out_name}")
                    continue
                rng = stable_rng(cid, plc, ref)
                out_sig, out_sr = inject(REF_DIR / ref, pkt_ms, rate, plc, 1, 100.0, rng)
                sf.write(str(LOSSY_DIR / out_name), out_sig, out_sr, subtype="PCM_16")
                print(f"[生成] {out_name}")
    return rows


def gen_bursts(dry: bool) -> list[dict]:
    """缺口2：突发深度扫描（组B）+ 密度扫描（组C），语音域 10ms/补0。"""
    rows = []
    # 组B：深度扫描，补 clean（吸取 detection ④⑤⑥ 无 clean 的教训）
    for depth in DEPTH_CURVES:
        for rate in DEPTH_RATES:
            for ref in BurstS_REFS:
                cid = f"pkt10_b{depth}_{rate_tag(rate)}" if rate > 0 else "pkt10_b1_R000"
                out_name = (f"{cid}_z__{Path(ref).stem}.wav" if rate > 0
                            else f"{cid}__{Path(ref).stem}.wav")
                rows.append({
                    "file": out_name, "src": ref, "condition_id": cid,
                    "pkt_ms": 10, "burst_depth": depth, "loss_pct": rate,
                    "density": 100.0, "plc": "zerofill", "is_clean": rate == 0.0,
                    "family": "bursts", "curve_id": f"b{depth}",
                })
                if dry:
                    print(f"[计划] {out_name}  (深度{depth} {rate}%)")
                    continue
                if rate == 0.0:
                    continue  # clean 已有，不重生成（行保留供实验脚本引用）
                rng = stable_rng(cid, "zerofill", ref)
                out_sig, out_sr = inject(REF_DIR / ref, 10, rate, "zerofill", depth, 100.0, rng)
                sf.write(str(LOSSY_DIR / out_name), out_sig, out_sr, subtype="PCM_16")
                print(f"[生成] {out_name}  (深度{depth} {rate}%)")
    # 组C：密度扫描（深度8，ρ=50/25）——与深度8 ρ=100 形成「同丢包率不同质感」对比
    for density in DENSITIES:
        for rate in DENSITY_RATES:
            for ref in BurstS_REFS:
                cid = f"pkt10_b8d{int(density)}_{rate_tag(rate)}"
                out_name = f"{cid}_z__{Path(ref).stem}.wav"
                rows.append({
                    "file": out_name, "src": ref, "condition_id": cid,
                    "pkt_ms": 10, "burst_depth": 8, "loss_pct": rate,
                    "density": density, "plc": "zerofill", "is_clean": False,
                    "family": "bursts", "curve_id": f"b8d{int(density)}",
                })
                if dry:
                    print(f"[计划] {out_name}  (深度8 ρ={int(density)}% {rate}%)")
                    continue
                rng = stable_rng(cid, "zerofill", ref)
                out_sig, out_sr = inject(REF_DIR / ref, 10, rate, "zerofill", 8, density, rng)
                sf.write(str(LOSSY_DIR / out_name), out_sig, out_sr, subtype="PCM_16")
                print(f"[生成] {out_name}  (深度8 ρ={int(density)}% {rate}%)")
    return rows


def main():
    ap = argparse.ArgumentParser(description="第二轮素材生成（音乐域 + 突发密度维）")
    ap.add_argument("--dry-run", action="store", dest="dry", nargs="?", const=True, default=False)
    args = ap.parse_args()
    dry = bool(args.dry)

    if not dry:
        LOSSY_DIR.mkdir(parents=True, exist_ok=True)

    rows = gen_music(dry) + gen_bursts(dry)

    if dry:
        print(f"\n共 {len(rows)} 条（不写文件）")
        return

    with open(R2_MANIFEST, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "file", "src", "condition_id", "pkt_ms", "burst_depth", "loss_pct",
            "density", "plc", "is_clean", "family", "curve_id"])
        w.writeheader()
        w.writerows(rows)
    print(f"\n第二轮清单已写 {R2_MANIFEST.relative_to(ROOT)}  共 {len(rows)} 条")


if __name__ == "__main__":
    main()
