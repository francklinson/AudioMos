#!/usr/bin/env python
"""
标定实验材料生成（离线，不接入服务）

承接 docs/quality_access/09、10 号文档的实验矩阵，产出两类材料：

A 族扩档：均匀丢包 5% / 10%（现有 manifest 只到 2%，MOS 标定需覆盖全动态范围）
  pkt(2/10ms) × plc(补0/丢弃) × refs(ref_001~004) × rates(5,10%) = 32 个文件
  复用 inject_packetloss.py 的注入函数，保证缺口行为与已有 0~2% 档一致。
  注意：原脚本 rng 种子用 hash()（进程随机），本脚本改用 crc32 稳定种子，
  新文件跨进程可复现（旧文件不重生成，不受影响）。

B 族锚：G.711 标准条件（Ie=0, Bpl=4.3 已知，G.113 Table I.4）
  链路仿真：16k 语料 → 降采样 8k → A-law 编解码 → 10ms 包随机丢包补0（无PLC）
            → 升采样回 16k 播放（模拟窄带通话经宽带终端播放）
  rates: 0%(G.711直通) / 0.5 / 1 / 2 / 5% × refs(ref_001,002) = 10 个文件
  用途：整个标定流程（注入→听音→拟合）在这些已知条件上自校验。

隐藏 QC：不生成新文件，创建实验时把 clean 文件以 qc_clean_a/b 标签重复收录，
  测听音人自身一致性（材料清单里登记，便于实验脚本统一读取）。

输出：
  data/packetloss/lossy/            扩档与锚音频（与已有素材同目录）
  data/packetloss/calibration_manifest.csv   标定实验专用清单
    列：file, src, condition_id, pkt_ms, burst_depth, loss_pct, plc,
        is_clean, family(curve|anchor|qc), curve_id(pkt10_z 等，共享行留空)

用法：
  .venv/bin/python scripts/gen_calibration_materials.py            # 全部生成
  .venv/bin/python scripts/gen_calibration_materials.py --dry-run  # 只打印计划
"""
import argparse
import csv
import sys
from pathlib import Path
from zlib import crc32

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inject_packetloss import (  # noqa: E402
    REF_DIR, LOSSY_DIR, rate_tag, condition_id, select_gap_starts,
)

ROOT = Path(__file__).resolve().parent.parent
CAL_MANIFEST = ROOT / "data" / "packetloss" / "calibration_manifest.csv"

# ── 标定实验设计常量（与 10 号文档 §2.1 对应）──────────────
# A 族曲线：MOS 标定用 8 档（0.01/0.05 低于感知阈值无意义，弃用）
CAL_RATES = [0.0, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
NEW_RATES = [5.0, 10.0]                       # 本次新注入的档位
CURVE_REFS = ["ref_001.wav", "ref_002.wav", "ref_003.wav", "ref_004.wav"]
CURVES = [                                     # (pkt_ms, plc, curve_id)
    (2, "zerofill", "pkt2_z"),
    (10, "zerofill", "pkt10_z"),
    (10, "discard", "pkt10_d"),
    (2, "discard", "pkt2_d"),
]
# B 族锚：G.711 + 10ms 包 + 随机丢包 + 无PLC(补0) —— Ie=0, Bpl=4.3
ANCHOR_RATES = [0.0, 0.5, 1.0, 2.0, 5.0]
ANCHOR_REFS = ["ref_001.wav", "ref_002.wav"]
G711_PKT_MS = 10

SEED = 20261030
PLC_SHORT = {"zerofill": "z", "discard": "d"}


def stable_rng(*key_parts) -> np.random.Generator:
    """按 key 字符串 crc32 派生稳定种子（跨进程可复现，替代原脚本的 hash()）。"""
    key = "|".join(str(k) for k in key_parts)
    return np.random.default_rng(SEED + crc32(key.encode()) % (2**32))


# ── G.711 A-law 编解码（纯 Python，13-bit 线性 ↔ 8-bit 压扩）─────
def alaw_encode(pcm16: np.ndarray) -> np.ndarray:
    """int16 → A-law 字节。逐样本查公式，向量无法化的部分用查找表加速。"""
    mag = np.abs(pcm16.astype(np.int32)) >> 3          # 13-bit 幅值 0..4095
    sign = (pcm16 < 0).astype(np.int32) << 7
    chord = np.zeros_like(mag)
    step = np.zeros_like(mag)
    seg0 = mag < 32
    step[seg0] = mag[seg0] >> 1
    rest = ~seg0
    # chord = bit_length(mag)-5, step = (mag >> (chord-1)) & 0xF
    bl = np.zeros_like(mag)
    m = mag[rest]
    for _ in range(13):                               # 位长计算（最多13次循环）
        bl[rest] += (m > 0).astype(np.int32)
        m = m >> 1
    chord[rest] = np.maximum(bl[rest] - 5, 1)
    step[rest] = (mag[rest] >> (chord[rest] - 1)) & 0xF
    return ((sign | (chord << 4) | step) ^ 0x55).astype(np.uint8)


def alaw_decode(alaw: np.ndarray) -> np.ndarray:
    """A-law 字节 → int16。"""
    b = alaw.astype(np.int32) ^ 0x55
    sign = np.where(b >= 128, -1, 1)
    chord = (b >> 4) & 0x7
    step = b & 0xF
    mag = np.where(chord == 0,
                   (step << 1) + 1,
                   ((step << 1) + 33) << (chord - 1)) << 3   # 回 16-bit 幅度
    return (sign * mag).astype(np.int16)


def g711_anchor(src: Path, loss_pct: float, rng) -> tuple[np.ndarray, int]:
    """G.711 锚链路：16k→8k→A-law 往返→(可选)10ms包随机丢包补0→回16k。"""
    sig, sr = sf.read(str(src), dtype="float32")
    if sig.ndim > 1:
        sig = sig.mean(axis=1)
    assert sr == 16000, f"锚语料须为16k，{src.name} 为 {sr}"

    s8k = resample_poly(sig, 1, 2)                     # 16k → 8k
    pcm16 = np.clip(np.round(s8k * 32767.0), -32768, 32767).astype(np.int16)
    decoded = alaw_decode(alaw_encode(pcm16))          # G.711 直通损伤

    if loss_pct > 0:
        pkt = max(1, int(round(8000 * G711_PKT_MS / 1000)))   # 10ms = 80 样本
        starts = select_gap_starts(len(decoded), pkt, loss_pct, rng)
        for s in starts:
            decoded[s:s + pkt] = 0                     # 无 PLC = 补静音

    back = resample_poly(decoded.astype(np.float32) / 32768.0, 2, 1)  # 回 16k
    return back, 16000


# ── 材料生成 ─────────────────────────────────────────────
def gen_curve_extension(dry: bool) -> list[dict]:
    """A 族扩档：5%/10% 注入（0~2% 已有文件不重生成）。"""
    from inject_packetloss import process_one
    rows = []
    for pkt_ms, plc, curve_id in CURVES:
        for rate in NEW_RATES:
            cid = condition_id(pkt_ms, rate)
            for ref in CURVE_REFS:
                out_name = f"{cid}_{PLC_SHORT[plc]}__{Path(ref).stem}.wav"
                rows.append({
                    "file": out_name, "src": ref, "condition_id": cid,
                    "pkt_ms": pkt_ms, "burst_depth": 1, "loss_pct": rate,
                    "plc": plc, "is_clean": False,
                    "family": "curve", "curve_id": curve_id,
                })
                if dry:
                    print(f"[计划] {out_name}")
                    continue
                rng = stable_rng(cid, plc, ref)
                out_sig, out_sr = process_one(REF_DIR / ref, pkt_ms, rate, rng, plc, 1)
                sf.write(str(LOSSY_DIR / out_name), out_sig, out_sr, subtype="PCM_16")
                print(f"[生成] {out_name}")
    return rows


def gen_anchors(dry: bool) -> list[dict]:
    """B 族锚：G.711 直通 + 随机丢包（已知 Ie/Bpl，自校验用）。"""
    rows = []
    for rate in ANCHOR_RATES:
        cid = f"g711_{rate_tag(rate)}"
        for ref in ANCHOR_REFS:
            out_name = f"{cid}__{Path(ref).stem}.wav"
            rows.append({
                "file": out_name, "src": ref, "condition_id": cid,
                "pkt_ms": G711_PKT_MS, "burst_depth": 1, "loss_pct": rate,
                "plc": "zerofill", "is_clean": rate == 0.0,
                "family": "anchor", "curve_id": "",
            })
            if dry:
                print(f"[计划] {out_name}  (G.711 {'直通' if rate == 0 else f'{rate}%丢包'}锚)")
                continue
            rng = stable_rng(cid, "g711", ref)
            out_sig, out_sr = g711_anchor(REF_DIR / ref, rate, rng)
            sf.write(str(LOSSY_DIR / out_name), out_sig, out_sr, subtype="PCM_16")
            print(f"[生成] {out_name}  (G.711 {'直通' if rate == 0 else f'{rate}%丢包'}锚)")
    return rows


def existing_curve_rows() -> list[dict]:
    """A 族已有档（0~2%）：从主 manifest 摘出标定要用的行，附 curve_id。"""
    main_manifest = LOSSY_DIR.parent / "manifest.csv"
    want = {(p, plc): cid for p, plc, cid in
            [(c[0], c[1], condition_id(c[0], r)) for c in CURVES for r in CAL_RATES if r not in NEW_RATES]
            for _ in [0]}
    # 上面推导太绕，直接显式构造：非0%档按 (condition_id, plc) 匹配；
    # 0% clean 与 PLC 无关（同一文件），两条同 pkt 曲线都收录。
    want = {}
    want_clean = {}
    for pkt_ms, plc, curve_id in CURVES:
        for rate in CAL_RATES:
            if rate in NEW_RATES:
                continue
            if rate == 0.0:
                want_clean.setdefault(condition_id(pkt_ms, rate), []).append((curve_id, plc))
            else:
                want[(condition_id(pkt_ms, rate), plc)] = curve_id
    rows, seen = [], set()
    with open(main_manifest, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["src"] not in CURVE_REFS:
                continue
            key = (r["condition_id"], r["plc"])
            base = {
                "file": r["file"], "src": r["src"], "condition_id": r["condition_id"],
                "pkt_ms": r["pkt_ms"], "burst_depth": r["burst_depth"],
                "loss_pct": r["loss_pct"], "plc": r["plc"],
                "is_clean": r["is_clean"],
            }
            if key in want:
                rows.append({**base, "family": "curve", "curve_id": want[key]})
            elif r["is_clean"] == "True" and r["condition_id"] in want_clean:
                # clean 文件给同 pkt 的两条曲线各登记一次（不同 curve_id，同文件名）
                for curve_id, _plc in want_clean[r["condition_id"]]:
                    dedup = (r["file"], curve_id)
                    if dedup in seen:
                        continue
                    seen.add(dedup)
                    rows.append({**base, "family": "curve", "curve_id": curve_id})
    return rows


def qc_rows() -> list[dict]:
    """隐藏 QC：clean 文件重复收录（实验脚本按 qc_clean_a/b 标签建 stimuli）。"""
    rows = []
    for tag, ref in [("a", "ref_001.wav"), ("b", "ref_002.wav")]:
        cid = f"pkt10_b1_R000"                    # 复用已有 clean 文件
        rows.append({
            "file": f"{cid}__{Path(ref).stem}.wav", "src": ref,
            "condition_id": f"qc_clean_{tag}", "pkt_ms": 10, "burst_depth": 1,
            "loss_pct": 0.0, "plc": "zerofill", "is_clean": True,
            "family": "qc", "curve_id": "",
        })
    return rows


def main():
    ap = argparse.ArgumentParser(description="标定实验材料生成（扩档 + G.711 锚）")
    ap.add_argument("--dry-run", action="store_true", help="只打印计划不写文件")
    args = ap.parse_args()

    if not args.dry_run:
        LOSSY_DIR.mkdir(parents=True, exist_ok=True)

    rows = existing_curve_rows() + gen_curve_extension(args.dry_run) \
        + gen_anchors(args.dry_run) + qc_rows()

    if args.dry_run:
        print(f"\n共 {len(rows)} 条（不写文件）")
        return

    with open(CAL_MANIFEST, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "file", "src", "condition_id", "pkt_ms", "burst_depth", "loss_pct",
            "plc", "is_clean", "family", "curve_id"])
        w.writeheader()
        w.writerows(rows)
    print(f"\n标定清单已写 {CAL_MANIFEST.relative_to(ROOT)}  共 {len(rows)} 条")


if __name__ == "__main__":
    main()
