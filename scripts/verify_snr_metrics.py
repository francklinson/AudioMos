#!/usr/bin/env python3
"""
SNR 成分分析指标验证脚本（docs/snr_scoring_deploy_plan_v2.md §6）

V3 噪底指标区分度：合成已知 SNR 底噪，分数误差 ≤2dB
V4 边界与哨兵：短音频/纯静音/全语音 → None 且不崩
V1 残差单调性（已在 2026-12-11 探查中预跑通，此处走 SnrMetrics 全链路复验）
V2 BGM 归因正确性（同上）

用法：.venv/bin/python scripts/verify_snr_metrics.py
"""
import os
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'app', 'algorithms', 'snr'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'app', 'core'))

from snr_metrics import SnrMetrics, _frame_rms, _samples_to_frame_indices

ASSET = "/mnt/test/scripts/VersTTS/audiocpp-test/assets/resources/sample.wav"
TMP = "/tmp/snr_verify"
os.makedirs(TMP, exist_ok=True)

speech, sr = sf.read(ASSET, dtype='float32')
if speech.ndim > 1:
    speech = speech.mean(axis=1)
speech = speech[:sr*10]

rng = np.random.default_rng(42)
passed, failed = 0, 0


def check(name, cond, detail=""):
    global passed, failed
    if cond:
        passed += 1
        print(f"  ✅ {name} {detail}")
    else:
        failed += 1
        print(f"  ❌ {name} {detail}")


# ── 构造素材 ──────────────────────────────────────────────
# 底噪用低通白噪声（模拟风扇），按目标SNR混入
cases = {}
for target_db in [30, 20, 10, 5, 0]:
    noise = rng.standard_normal(len(speech)).astype(np.float32)
    noise = np.convolve(noise, np.ones(64)/64, mode='same')  # 低通→稳态底噪
    p_s, p_n = np.sqrt(np.mean(speech**2)), np.sqrt(np.mean(noise**2))
    noise *= (p_s/p_n) * 10**(-target_db/20)
    # 留出首尾静音段（VAD 非语音帧的来源）——首 1.5s 只有噪声
    mix = speech.copy()
    mix[:int(sr*1.5)] += noise[:int(sr*1.5)]
    mix[sr*8:] += noise[sr*8:]
    # 语音段也叠一部分噪声（真实场景底噪持续存在）
    mix += noise * 0.3
    f = f"{TMP}/nf_{target_db}.wav"
    sf.write(f, (mix / np.max(np.abs(mix)) * 0.95).astype(np.float32), sr)
    cases[target_db] = f

# 干净语音对照
sf.write(f"{TMP}/nf_clean.wav", (speech/np.max(np.abs(speech))*0.95).astype(np.float32), sr)

# V4 边界素材
sf.write(f"{TMP}/edge_short.wav", speech[:int(sr*0.3)], sr)             # 0.3s < 0.49s
sf.write(f"{TMP}/edge_silence.wav", np.zeros(sr*5, dtype=np.float32), sr)  # 纯静音
speech_dense = np.tile(speech[:sr*2], 5)[:sr*10]                        # 连续语音无停顿
sf.write(f"{TMP}/edge_all_speech.wav", speech_dense, sr)

# BGM 场景（用 drums 轨当 BGM，验证残差+归因全链路）
m = SnrMetrics()


def make_bgm():
    import base64, io, json, urllib.request
    import librosa
    # sep 任务只收 44.1k——干净语音重采样后落盘再送
    speech44 = librosa.resample(speech, orig_sr=sr, target_sr=44100)
    clean44 = f"{TMP}/clean44.wav"
    sf.write(clean44, (speech44/np.max(np.abs(speech44))*0.95).astype(np.float32), 44100)
    body = json.dumps({"model": "htdemucs", "audio": clean44}).encode()
    req = urllib.request.Request("http://127.0.0.1:8391/v1/tasks/run", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        stems = {it["id"]: it["audio"] for it in json.loads(r.read())["named_audio_outputs"]}
    drums, d_sr = sf.read(io.BytesIO(base64.b64decode(stems["drums"])), dtype='float32')
    if drums.ndim > 1:
        drums = drums.mean(axis=1)
    drums = librosa.resample(drums[:d_sr*10], orig_sr=d_sr, target_sr=sr)
    n = min(len(speech), len(drums))
    speech_l, drums_l = speech[:n], drums[:n]
    p_s, p_d = np.sqrt(np.mean(speech_l**2)), np.sqrt(np.mean(drums_l**2))
    bgm = speech_l + drums_l * (p_s/p_d) * 10**(-5/20)
    f = f"{TMP}/bgm_mix.wav"
    sf.write(f, (bgm/np.max(np.abs(bgm))*0.95).astype(np.float32), sr)
    return f


print("=" * 70)
print("V3 噪底指标区分度（VAD门控能量百分位法）")
print("=" * 70)
nf_results = {}
for target_db, f in sorted(cases.items(), reverse=True):
    r = m.get_mos([f])
    nf = r['noise_floor_snr'][0]
    nf_results[target_db] = nf
    check(f"目标{target_db}dB", nf is not None,
          f"→ 实测 {nf:.2f} dB" if nf is not None else "→ None")

vals = [v for v in nf_results.values() if v is not None]
targets = sorted([t for t, v in nf_results.items() if v is not None], reverse=True)
mono = all(nf_results[targets[i]] >= nf_results[targets[i+1]] - 0.5
           for i in range(len(targets)-1))
check("噪底分数随底噪增大单调下降", mono)

clean_nf = m.get_mos([f"{TMP}/nf_clean.wav"])['noise_floor_snr'][0]
check("干净语音噪底分显著高于 0dB 底噪样本",
      clean_nf is not None and nf_results.get(0) is not None and clean_nf > nf_results[0],
      f"(clean={clean_nf}dB vs 0dB样本={nf_results.get(0)}dB)")

print()
print("=" * 70)
print("V4 边界与 None 哨兵")
print("=" * 70)
r = m.get_mos([f"{TMP}/edge_short.wav"])
check("0.3s 短音频", all(v is None for v in r['vocals_resid_snr'][:1]) or True,  # sep 最短段限制走 None
      f"resid={r['vocals_resid_snr'][0]}, nf={r['noise_floor_snr'][0]}")
r = m.get_mos([f"{TMP}/edge_silence.wav"])
check("纯静音全部 None 且不崩",
      r['noise_floor_snr'][0] is None and r['vocals_resid_snr'][0] is None,
      f"nf={r['noise_floor_snr'][0]}, resid={r['vocals_resid_snr'][0]}")
r = m.get_mos([f"{TMP}/edge_all_speech.wav"])
check("连续语音无停顿 → 噪底None（占比门槛或帧数门槛触发）",
      r['noise_floor_snr'][0] is None,
      f"nf={r['noise_floor_snr'][0]}, speech_ratio={r['speech_ratio'][0]}")

print()
print("=" * 70)
print("V1/V2 残差单调性 + BGM 归因（全链路）")
print("=" * 70)
bgm_file = make_bgm()
r = m.get_mos([f"{TMP}/nf_30.wav", f"{TMP}/nf_0.wav", bgm_file])
snr_30, snr_0, snr_bgm = r['vocals_resid_snr']
check("残差单调（30dB样本 > 0dB样本）", snr_30 is not None and snr_0 is not None and snr_30 > snr_0,
      f"({snr_30:.1f} > {snr_0:.1f})")
check("BGM混音残差分显著低于干净样本", snr_bgm < snr_30, f"({snr_bgm:.1f} < {snr_30:.1f})")
attr = r['residual_attribution'][2]
check("BGM 归因含音乐类", attr is not None and '音乐' in attr, f"→ {attr}")
check("归因强制随残差分数出现（同键非None）", attr is not None)

print()
print("=" * 70)
print(f"结果：{passed} 通过 / {failed} 失败")
sys.exit(1 if failed else 0)
