#!/usr/bin/env python3
"""M2d: AESCA KAN (AudioMOS 2025 Track2 冠军) 在丢包梯度上的行为

须在 aesca 仓库目录跑 (基座模型用相对路径 pretrained/base 加载)。
4 个 KAN checkpoint 逐一推理后取均值 (简化版 ensemble)。

跑法: cd third_party/singing_eval_labs/aesca && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=../..:$PWD/third_party/rational_kat_cu python ../exp_m2d_aesca.py
"""
import os, sys, json
import numpy as np
import torch

AESCA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "aesca")
os.chdir(AESCA_DIR)
sys.path.insert(0, AESCA_DIR)

VOICE_MOS = "/mnt/test/scripts/label-studio-zch/label-studio-ml-backend/label_studio_ml/examples/voice_mos"
DATA = f"{VOICE_MOS}/data/packetloss"
OUT = "/tmp/singtest/m2d"

SONGS = ["加州旅馆", "渡口", "青藏高原"]
CONDS = ["m10_b1_R000", "m10_b1_R010_z", "m10_b1_R050_z", "m10_b1_R100_z",
         "m10_b1_R200_z", "m10_b1_R500_z", "m10_b1_R1000_z", "m10_b1_R1000_d"]

from infer_aesca import ExtendAesPredictor

out = {}
for proj in ["1", "2", "3", "4"]:
    ckpt = f"pretrained/kan/{proj}/checkpoints/best_epoch.pth"
    if not os.path.exists(ckpt) or os.path.getsize(ckpt) < 1e6:
        print(f"[skip] {ckpt} 未下载完成")
        continue
    predictor = ExtendAesPredictor(
        checkpoint_pth=ckpt,
        batch_size=4,
        data_col="data_path",
    )
    files = [("clean__" + s, f"{DATA}/clean/{s}.wav") for s in SONGS]
    files += [(f"{c}__{s}", f"{DATA}/lossy/{c}__{s}.wav") for c in CONDS for s in SONGS]
    for tag, path in files:
        r = predictor.forward([{"data_path": path}])
        key = f"kan{proj}__{tag}"
        out[key] = {k: round(float(v), 3) for k, v in r[0].items()}
    print(f"[done] KAN #{proj}")
    del predictor
    torch.cuda.empty_cache()

os.makedirs(OUT, exist_ok=True)
json.dump(out, open(f"{OUT}/aesca_results.json", "w"), ensure_ascii=False, indent=1)

# 汇总: 4-KAN 均值 ensemble
from scipy.stats import spearmanr
AXES = ["CE", "CU", "PC", "PQ"]
for axis in AXES:
    vals = []
    for c in CONDS:
        vs = []
        for s in SONGS:
            per = [out[f"kan{p}__{c}__{s}"][axis] for p in "1234"
                   if f"kan{p}__{c}__{s}" in out]
            vs.append(np.mean(per))
        vals.append(np.mean(vs))
    rho, p = spearmanr(range(len(vals)), vals)
    print(f"\nAESCA {axis} 三曲均值: {[round(v,2) for v in vals]}  rho={rho:+.3f} (p={p:.3f})")
