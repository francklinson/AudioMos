#!/usr/bin/env python3
"""
音箱音质评估主观实验：19 段高质量素材 × 21 档劣化条件 全量生成。

与丢包实验不同，本轮覆盖音箱链路的典型损伤家族：
  0  干净对照                          (1 档)
  A  频响缺陷   低通/高通/谐振峰        (3+2+1 档)
  B  过载失真   硬削波                 (3 档)
  C  传输损伤   随机丢包/掉音          (3+1 档)
  D  编码劣化   低码率编码             (3 档)
  E  噪声       加性粉噪               (3 档)
  F  动态失真   过度压限               (1 档)

产物：
  data/subjective/speaker_eval/stimuli/   399 个 wav 试次文件
  data/subjective/speaker_eval/manifest.csv

约定（对接主观平台）：
  - 文件名 {cond_id}__{mat_id}.wav；label=cond_id；group=损伤家族
  - 全部统一响度 -23 LUFS 等效（RMS 目标），避免按音量打分
  - 48kHz/44.1kHz 原样保留，单声道 16bit 输出（平台播放兼容）

用法：
  python3 scripts/degrade_speaker_materials.py            # 全量
  python3 scripts/degrade_speaker_materials.py --only A1  # 单条件调试
"""
import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "subjective" / "source_materials"
OUT = ROOT / "data" / "subjective" / "speaker_eval" / "stimuli"
MANIFEST = ROOT / "data" / "subjective" / "speaker_eval" / "manifest.csv"

# RMS 对齐目标（全条件统一，防止听音人按响度打分）
TARGET_RMS_DB = -20.0


def load(path):
    x, sr = sf.read(str(path), dtype="float64")
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x, sr


def rms_db(x):
    return 20 * np.log10(np.sqrt(np.mean(x**2)) + 1e-12)


def normalize_rms(x, target_db=TARGET_RMS_DB):
    cur = rms_db(x)
    if cur < -60:  # 近静音，不硬拉
        return x
    gain = 10 ** ((target_db - cur) / 20)
    return x * gain


def mat_id_of(path: Path) -> str:
    """素材短名：'中频4--渡口 女声' -> '渡口女声'（去类别前缀/空格）。"""
    stem = path.stem
    if "--" in stem:
        stem = stem.split("--", 1)[1]
    return stem.replace(" ", "")


# ---------------- 劣化算子 ----------------

def deg_clean(x, sr):
    return x


def lowpass(x, sr, fc):
    sos = signal.butter(8, fc, "lp", fs=sr, output="sos")
    return signal.sosfilt(sos, x)


def highpass(x, sr, fc):
    sos = signal.butter(4, fc, "hp", fs=sr, output="sos")
    return signal.sosfilt(sos, x)


def resonant_peak(x, sr, f0, gain_db, q):
    """谐振峰：模拟箱体共振（单峰抬升）。"""
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / sr
    alpha = np.sin(w0) / (2 * q)
    b0 = 1 + alpha * A
    b1 = -2 * np.cos(w0)
    b2 = 1 - alpha * A
    a0 = 1 + alpha / A
    a1 = -2 * np.cos(w0)
    a2 = 1 - alpha / A
    b = np.array([b0, b1, b2]) / a0
    a = np.array([1, a1 / a0, a2 / a0])
    return signal.lfilter(b, a, x)


def hard_clip(x, sr, level_pct):
    """level_pct=3 → 削掉峰值 3% 以上部分（相对满幅按幅度比例削）。"""
    peak = np.max(np.abs(x))
    thresh = peak * (1 - level_pct / 100)
    # level_pct 语义：削波比例（样本占比过小），这里用阈值百分比更直观：
    # 直接按峰值幅度百分比设阈值
    thresh = peak * level_pct / 100
    y = np.clip(x, -thresh, thresh)
    return y / (np.max(np.abs(y)) + 1e-12)  # 削后回满幅，保持响度


def packet_loss(x, sr, rate_pct, fill="zero"):
    """随机孤立丢包，10ms 包，缺口补零。与客观验证口径一致。"""
    pkt = int(sr * 0.010)
    n = len(x)
    y = x.copy()
    rng = np.random.RandomState(20261108)
    n_pkt = n // pkt
    mask = rng.rand(n_pkt) < (rate_pct / 100)
    for i in np.where(mask)[0]:
        s = i * pkt
        e = min(s + pkt, n)
        if fill == "zero":
            y[s:e] = 0
    return y


def dropout_100ms(x, sr):
    """3 处 100ms 掉音（模拟卡顿），位置固定可复现。"""
    y = x.copy()
    n = len(x)
    gap = int(sr * 0.1)
    for frac in (0.3, 0.55, 0.8):
        s = int(n * frac)
        y[s:s + gap] = 0
    return y


def bitrate_codec(x, sr, kbps, fmt="mp3"):
    """ffmpeg 低码率编码 → 解码回 wav。opus 须用 ogg 容器中转。"""
    tmp_in = "/tmp/_deg_in.wav"
    if fmt == "mp3":
        tmp_out = "/tmp/_deg_out.mp3"
        enc = ["-codec:a", "libmp3lame", "-b:a", f"{kbps}k"]
    else:
        tmp_out = "/tmp/_deg_out.ogg"
        enc = ["-codec:a", "libopus", "-b:a", f"{kbps}k"]
    sf.write(tmp_in, x, sr, subtype="PCM_16")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", tmp_in, *enc, tmp_out],
        check=True)
    tmp_wav = "/tmp/_deg_dec.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", tmp_out,
         "-codec:a", "pcm_s16le", tmp_wav],
        check=True)
    y, sr2 = sf.read(tmp_wav, dtype="float64")
    if len(y) < len(x):  # 编码裁剪补偿
        y = np.pad(y, (0, len(x) - len(y)))
    return y[:len(x)]


def pink_noise(x, sr, snr_db):
    """加性粉噪（-3dB/oct），模拟底噪。"""
    n = len(x)
    white = np.random.RandomState(20261108).randn(n)
    # 一阶近似的粉噪
    pink = np.cumsum(white)
    pink -= np.linspace(pink[0], pink[-1], n)  # 去累积漂移
    pink /= np.std(pink) + 1e-12
    sig_p = np.mean(x**2)
    noise_p = sig_p / (10 ** (snr_db / 10))
    return x + pink * np.sqrt(noise_p)


def over_compression(x, sr):
    """重压缩+响度抬升：廉价 DSP '大声=好听'。"""
    # 简易压限：软拐点压缩比 8:1，阈值 -25dB
    thresh = 10 ** (-25 / 20)
    ratio = 8.0
    y = np.where(
        np.abs(x) <= thresh, x,
        np.sign(x) * (thresh + (np.abs(x) - thresh) / ratio))
    # 抬升回接近满幅并削峰
    y = y / (np.max(np.abs(y)) + 1e-12) * 0.95
    return np.clip(y, -1, 1)


# ---------------- 条件定义 ----------------
# (cond_id, 家族描述, 参数, 算子)
CONDITIONS = [
    ("X000",  "干净对照",       (),                              deg_clean),
    # A 频响缺陷
    ("A_lp8", "低通8kHz",       (8000,),                         lowpass),
    ("A_lp4", "低通4kHz",       (4000,),                         lowpass),
    ("A_lp2", "低通2kHz",       (2000,),                         lowpass),
    ("A_hp150", "高通150Hz",    (150,),                          highpass),
    ("A_hp300", "高通300Hz",    (300,),                          highpass),
    ("A_res", "谐振峰150Hz+9dB", (150, 9.0, 8),                  resonant_peak),
    # B 过载失真
    ("B_clip30", "削波阈值30%", (30,),                           hard_clip),
    ("B_clip10", "削波阈值10%", (10,),                           hard_clip),
    ("B_clip3",  "削波阈值3%",  (3,),                            hard_clip),
    # C 传输损伤
    ("C_pl05", "丢包0.5%",      (0.5, "zero"),                   packet_loss),
    ("C_pl2",  "丢包2%",        (2.0, "zero"),                   packet_loss),
    ("C_pl10", "丢包10%",       (10.0, "zero"),                  packet_loss),
    ("C_drop", "掉音100ms×3",   (),                              dropout_100ms),
    # D 编码劣化
    ("D_mp3128", "MP3 128k",    (128, "mp3"),                    bitrate_codec),
    ("D_opus48", "Opus 48k",    (48, "opus"),                    bitrate_codec),
    ("D_mp316",  "MP3 16k",     (16, "mp3"),                     bitrate_codec),
    # E 噪声
    ("E_snr30", "粉噪SNR30dB",  (30,),                           pink_noise),
    ("E_snr20", "粉噪SNR20dB",  (20,),                           pink_noise),
    ("E_snr12", "粉噪SNR12dB",  (12,),                           pink_noise),
    # F 动态失真
    ("F_comp", "过度压限",      (),                              over_compression),
]

FAMILY = {
    "X": "clean", "A": "freq", "B": "clip", "C": "loss",
    "D": "codec", "E": "noise", "F": "dyn",
}


def process(only=None):
    mats = sorted(SRC.glob("*.wav"))
    if not mats:
        print(f"[错误] 素材目录为空: {SRC}", file=sys.stderr)
        sys.exit(1)
    OUT.mkdir(parents=True, exist_ok=True)

    conds = CONDITIONS
    if only:
        conds = [c for c in CONDITIONS if c[0] == only]
        if not conds:
            print(f"[错误] 未知条件 {only}", file=sys.stderr)
            sys.exit(1)

    rows = []
    total = len(mats) * len(conds)
    done = 0
    for mat in mats:
        mid = mat_id_of(mat)
        x0, sr = load(mat)
        for cid, desc, args, fn in conds:
            out_name = f"{cid}__{mid}.wav"
            out_path = OUT / out_name
            if out_path.exists():  # 幂等
                rows.append((out_name, cid, desc, FAMILY[cid[0]], mid, sr))
                done += 1
                continue
            # 劣化在原始电平上做 → 归一化响度 → 16bit 输出
            y = fn(x0, sr, *args)
            y = normalize_rms(y)
            y = np.clip(y, -1, 1)
            sf.write(str(out_path), y, sr, subtype="PCM_16")
            rows.append((out_name, cid, desc, FAMILY[cid[0]], mid, sr))
            done += 1
            if done % 40 == 0:
                print(f"  [{done}/{total}] {out_name}")

    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["file", "condition_id", "condition_desc", "family",
                    "material", "sample_rate"])
        w.writerows(rows)
    print(f"\n完成: {done} 个试次文件 → {OUT}")
    print(f"manifest: {MANIFEST}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="只生成指定条件（如 A_lp4）")
    args = ap.parse_args()
    process(args.only)
