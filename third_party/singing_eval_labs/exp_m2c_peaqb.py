#!/usr/bin/env python3
"""M2c: PEAQb (AQUA-Tk 纯 Python 移植) 在丢包梯度上的行为
须用 /tmp/aquatk-venv 的隔离环境跑 (AQUA-Tk 依赖与主环境冲突)

跑法: /tmp/aquatk-venv/bin/python exp_m2c_peaqb.py
"""
import os, sys, json
import numpy as np

LABS = os.path.dirname(os.path.abspath(__file__))
VOICE_MOS = "/mnt/test/scripts/label-studio-zch/label-studio-ml-backend/label_studio_ml/examples/voice_mos"
DATA = f"{VOICE_MOS}/data/packetloss"
OUT = "/tmp/singtest/m2c"

SONGS = ["加州旅馆", "渡口", "青藏高原"]
CONDS = ["m10_b1_R000", "m10_b1_R010_z", "m10_b1_R050_z", "m10_b1_R100_z",
         "m10_b1_R200_z", "m10_b1_R500_z", "m10_b1_R1000_z", "m10_b1_R1000_d"]

from aquatk.metrics.PEAQ.peaq_basic import process_audio_files

def safe_process(ref, deg):
    """零值段会让 bandwidth MOV 的 log10 崩溃 (纯静音/全零 FFT bin),
    逐对捕获, 失败标记 None 不中断整个实验。"""
    try:
        return process_audio_files(ref, deg)
    except ValueError as e:
        print(f"  [ValueError] {e}")
        return None

out = {}
for song in SONGS:
    ref = f"{DATA}/clean/{song}.wav"
    for cond in CONDS:
        deg = f"{DATA}/lossy/{cond}__{song}.wav"
        if not os.path.exists(deg):
            continue
        r = safe_process(ref, deg)
        if r is None:
            out[f"{cond}__{song}"] = dict(ODG=None, DI=None, error="log10 domain")
            print(f"{cond}__{song}: FAILED")
            continue
        # 取最后块的 ODG/DI (整曲聚合)
        odg = float(r["ODG_list"][-1]) if r["ODG_list"] else None
        di = float(r["DI_list"][-1]) if r["DI_list"] else None
        out[f"{cond}__{song}"] = dict(ODG=odg, DI=di, n_blocks=len(r["ODG_list"]))
        print(f"{cond}__{song}: ODG={odg} DI={di}")

os.makedirs(OUT, exist_ok=True)
json.dump(out, open(f"{OUT}/peaqb_results.json", "w"), ensure_ascii=False, indent=1)

from scipy.stats import spearmanr
for key in ["ODG", "DI"]:
    vals = [np.mean([out[f"{c}__{s}"][key] for s in SONGS if f"{c}__{s}" in out]) for c in CONDS]
    rho, p = spearmanr(range(len(vals)), vals)
    print(f"\nPEAQb {key} 三曲均值: {[round(v,2) for v in vals]}  rho={rho:+.3f} (p={p:.3f})")
