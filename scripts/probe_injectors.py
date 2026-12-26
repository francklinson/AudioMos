#!/usr/bin/env python
"""
探针用音频缺陷注入器（M0 探针验证 + 后续合成训练数据共用）

7 种注入器，全部纯 DSP，输出注入后音频 + 精确真值（缺陷类型/位置/强度）。
真值格式与诊断 Schema v1 的 evidence 对齐（docs/audio_llm_diagnosis_technical_route.md）。

用法：
  python3 scripts/probe_injectors.py list            # 列出所有注入器
  python3 scripts/probe_injectors.py demo out_dir    # 生成演示样本

设计原则：
- 每个注入器 = 一个独立函数 inject_<name>(audio, sr, **params) -> (audio_out, evidence)
- evidence 是 Schema v1 的 evidence 条目（type/span/desc）+ 扩展的 ground_truth 段
- 所有注入位置/时长参数以秒传入，内部转样本；随机数显式 seed 可复现
"""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

# ── 12 类封闭枚举（与 Schema v1 一致）──────────────────────
EVIDENCE_TYPES = [
    "steady_noise", "transient_noise", "clipping", "codec_artifact",
    "dropout", "interruption", "low_level", "excessive_level",
    "muffled", "metallic", "echo", "other",
]


def _to_samples(seconds: float, sr: int) -> int:
    return max(1, int(round(seconds * sr)))


def _pink_noise(n: int, rng) -> np.ndarray:
    """真正的粉噪：频域 1/f 幅度合成。
    之前用 cumsum 是布朗噪声（1/f²），能量全堆在 <300Hz 不可闻——已修。"""
    freqs = np.fft.rfftfreq(n)
    amps = np.where(freqs > 0, 1.0 / np.sqrt(freqs), 0.0)
    spectrum = (rng.standard_normal(len(amps)) + 1j * rng.standard_normal(len(amps))) * amps
    noise = np.fft.irfft(spectrum, n)
    return noise / (np.abs(noise).max() + 1e-9)


def _rand_rng(seed):
    return np.random.default_rng(seed)


# ── 注入器 1：削波 ──────────────────────────────────────
def inject_clipping(audio, sr, clip_frac=0.01, span=None, seed=0):
    """幅度削波，按目标削波比例建模（百分位反推阈值）——削波劣化的标准建模。
    clip_frac: 被削样本比例，0.001=轻微毛刺, 0.05=明显爆音, 0.3=严重破音。
    span: (start, end) 秒；None=整段。"""
    out = audio.astype(np.float64).copy()
    if span is None:
        s, e = 0, len(audio)
    else:
        s, e = _to_samples(span[0], sr), _to_samples(span[1], sr)
    abs_seg = np.abs(out[s:e])
    threshold = float(np.quantile(abs_seg, 1.0 - clip_frac))
    threshold = max(threshold, 1e-4)  # 避免全零段
    mask = np.abs(out) > threshold
    out[mask] = np.sign(out[mask]) * threshold
    frac = float(mask[s:e].mean())
    ev = {
        "type": "clipping",
        "span": [round(span[0], 2), round(span[1], 2)] if span else None,
        "desc": f"削波（阈值{threshold}，{frac:.2%}样本受影响）",
        "ground_truth": {"injector": "clipping", "threshold": threshold,
                         "affected_fraction": round(frac, 4),
                         "span_sec": list(span) if span else [0, len(audio) / sr]},
    }
    return out, ev


# ── 注入器 2：丢包（孤立缺口，补零）─────────────────────────
def inject_dropout(audio, sr, rate=0.05, pkt_ms=10, seed=0):
    """均匀孤立丢包，缺口填静音（时长不变）。复用 packetloss 实验的建模。
    rate: 丢包率；pkt_ms: 包大小毫秒。"""
    rng = _rand_rng(seed)
    out = audio.copy()
    dur = len(audio) / sr
    pkt = _to_samples(pkt_ms / 1000, sr)
    n_gaps = int(round(dur * rate / (pkt_ms / 1000)))
    if n_gaps == 0:
        n_gaps = 1 if rate > 0 else 0
    # 均匀散布且不重叠：把整段按 n_gaps+1 等分，每格内随机放一个缺口
    span_gt = []
    if n_gaps > 0:
        edges = np.linspace(0, len(audio), n_gaps + 2).astype(int)
        for i in range(n_gaps):
            lo, hi = edges[i], edges[i + 1] - pkt
            if hi <= lo:
                hi = lo + 1
            pos = int(rng.integers(lo, max(lo + 1, hi)))
            out[pos:pos + pkt] = 0.0
            span_gt.append([round(pos / sr, 3), round((pos + pkt) / sr, 3)])
    ev = {
        "type": "dropout" if n_gaps <= 10 else "interruption",
        "span": None,  # 多缺口，单条 evidence 不指认全程位置；真值在 ground_truth
        "desc": f"丢包缺口 {n_gaps} 个（{pkt_ms}ms 包 / 丢包率{rate:.1%}）",
        "ground_truth": {"injector": "dropout", "rate": rate, "pkt_ms": pkt_ms,
                         "n_gaps": n_gaps, "gaps_sec": span_gt},
    }
    return out, ev


# ── 注入器 3：瞬态噪声 burst ─────────────────────────────
def inject_burst_noise(audio, sr, at_sec=None, dur_ms=300, kind="pink", snr_db=10, seed=0):
    """在指定位置注入短时噪声 burst（粉噪/白噪）。at_sec=None 随机位置。"""
    rng = _rand_rng(seed)
    out = audio.copy()
    dur_s = len(audio) / sr
    if at_sec is None:
        at_sec = float(rng.uniform(0.1, max(0.2, dur_s - dur_ms / 1000 - 0.1)))
    s = _to_samples(at_sec, sr)
    n = _to_samples(dur_ms / 1000, sr)
    n = min(n, len(audio) - s)
    if kind == "pink":
        noise = _pink_noise(n, rng) if kind == "pink" else rng.standard_normal(n)
        noise = noise / (np.abs(noise).max() + 1e-9)
    else:
        noise = rng.standard_normal(n)
        noise /= np.abs(noise).max() + 1e-9
    seg = out[s:s + n]
    sig_power = float(np.mean(seg ** 2)) + 1e-9
    noi_power = float(np.mean(noise ** 2))
    scale = np.sqrt(sig_power / (10 ** (snr_db / 10) * max(noi_power, 1e-12)))
    out[s:s + n] = seg + noise * scale
    ev = {
        "type": "transient_noise",
        "span": [round(at_sec, 2), round(at_sec + n / sr, 2)],
        "desc": f"{dur_ms}ms {'粉' if kind=='pink' else '白'}噪 burst（SNR {snr_db}dB）",
        "ground_truth": {"injector": "burst_noise", "at_sec": round(at_sec, 3),
                         "dur_ms": dur_ms, "snr_db": snr_db},
    }
    return out, ev


# ── 注入器 4：稳态底噪 ──────────────────────────────────
def inject_steady_noise(audio, sr, snr_db=20, kind="pink", seed=0):
    """全程加性稳态噪声。snr_db 越低越吵。"""
    rng = _rand_rng(seed)
    out = audio.copy().astype(np.float64)
    n = len(out)
    noise = _pink_noise(n, rng) if kind == "pink" else rng.standard_normal(n)
    noise /= (np.abs(noise).max() + 1e-9)
    sig_power = float(np.mean(out ** 2)) + 1e-9
    noi_power = float(np.mean(noise ** 2))
    noise *= np.sqrt(sig_power / (10 ** (snr_db / 10) * max(noi_power, 1e-12)))
    out = out + noise
    ev = {
        "type": "steady_noise",
        "span": None,
        "desc": f"全程{'粉' if kind=='pink' else '白'}噪底（SNR {snr_db}dB）",
        "ground_truth": {"injector": "steady_noise", "snr_db": snr_db},
    }
    return out, ev


# ── 注入器 5：频带衰减（闷）──────────────────────────────
def inject_lowpass(audio, sr, cutoff_hz=3000, seed=0):
    """低通滤波模拟闷/高频缺失。纯 numpy 一阶 IIR，避免 scipy 依赖差异。"""
    dt = 1.0 / sr
    rc = 1.0 / (2 * np.pi * cutoff_hz)
    alpha = dt / (rc + dt)
    out = np.empty_like(audio, dtype=np.float64)
    prev_in = float(audio[0])
    prev_out = prev_in
    out[0] = prev_out
    for i in range(1, len(audio)):
        cur = float(audio[i])
        # 标准一阶低通离散化：y[i] = y[i-1] + alpha*(x[i] - y[i-1])
        prev_out = prev_out + alpha * (cur - prev_out)
        out[i] = prev_out
        prev_in = cur
    ev = {
        "type": "muffled",
        "span": None,
        "desc": f"低通 {cutoff_hz}Hz（高频缺失发闷）",
        "ground_truth": {"injector": "lowpass", "cutoff_hz": cutoff_hz},
    }
    return out.astype(audio.dtype), ev


# ── 注入器 6：电平（过低/过高）───────────────────────────
def inject_level(audio, sr, gain_db=-20, seed=0):
    out = audio * (10 ** (gain_db / 20))
    typ = "low_level" if gain_db < 0 else "excessive_level"
    ev = {
        "type": typ,
        "span": None,
        "desc": f"整体电平{'低' if gain_db<0 else '高'}（{gain_db:+d}dB）",
        "ground_truth": {"injector": "level", "gain_db": gain_db},
    }
    return out, ev


# ── 注入器 7：混响（简易指数衰减拖尾）─────────────────────
def inject_reverb(audio, sr, rt60=0.8, seed=0):
    """简易合成混响：白噪指数衰减拖尾卷积（Schroeder 简化，够探针用）。"""
    rng = _rand_rng(seed)
    dur = len(audio) / sr
    tail_len = _to_samples(min(rt60, dur / 2), sr)
    t = np.arange(tail_len) / sr
    tail = rng.standard_normal(tail_len) * np.exp(-6.9 * t / rt60)
    wet = np.convolve(audio.astype(np.float64), tail)[:len(audio)]
    out = 0.7 * audio.astype(np.float64) + 0.5 * wet
    out /= max(1.0, np.abs(out).max())
    ev = {
        "type": "echo",
        "span": None,
        "desc": f"混响拖尾（RT60≈{rt60}s）",
        "ground_truth": {"injector": "reverb", "rt60": rt60},
    }
    return out.astype(audio.dtype), ev


INJECTORS = {
    "clipping": inject_clipping,
    "dropout": inject_dropout,
    "burst_noise": inject_burst_noise,
    "steady_noise": inject_steady_noise,
    "lowpass": inject_lowpass,
    "level": inject_level,
    "reverb": inject_reverb,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "demo"])
    ap.add_argument("outdir", nargs="?", default="data/probe_demo")
    ap.add_argument("--src", default="data/ref/ref_001.wav")
    args = ap.parse_args()

    if args.cmd == "list":
        for name, fn in INJECTORS.items():
            print(f"{name:12s} {fn.__doc__.splitlines()[0] if fn.__doc__ else ''}")
        return

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    audio, sr = sf.read(args.src, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    manifest = []
    # clean 对照
    sf.write(out / "clean.wav", audio, sr)
    manifest.append({"file": "clean.wav", "injector": None, "evidence": None})
    # 每个注入器一个代表性参数
    demos = [
        ("clipping", dict(clip_frac=0.05)),
        ("dropout", dict(rate=0.05, pkt_ms=10)),
        ("burst_noise", dict(at_sec=len(audio)/sr*0.5, dur_ms=300, snr_db=6)),
        ("steady_noise", dict(snr_db=15)),
        ("lowpass", dict(cutoff_hz=2500)),
        ("level", dict(gain_db=-18)),
        ("reverb", dict(rt60=0.8)),
    ]
    for name, params in demos:
        a2, ev = INJECTORS[name](audio, sr, **params)
        fname = f"{name}.wav"
        sf.write(out / fname, a2, sr)
        manifest.append({"file": fname, "injector": name, "evidence": ev})
        print(f"[demo] {fname}: {ev['desc']}")
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"\nmanifest -> {out/'manifest.json'}")


if __name__ == "__main__":
    main()
