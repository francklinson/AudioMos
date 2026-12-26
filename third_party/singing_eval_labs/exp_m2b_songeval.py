#!/usr/bin/env python3
"""M2b: SongEval 5维在丢包梯度上的行为 (与 M2a audiobox 同素材同口径)

跑法: cd third_party/singing_eval_labs && CUDA_VISIBLE_DEVICES=0 python exp_m2b_songeval.py
"""
import os, sys, json
import numpy as np
import torch
import librosa

LABS = os.path.dirname(os.path.abspath(__file__))
VOICE_MOS = "/mnt/test/scripts/label-studio-zch/label-studio-ml-backend/label_studio_ml/examples/voice_mos"
DATA = f"{VOICE_MOS}/data/packetloss"
MODEL_DIR = f"{LABS}/models/MuQ-large-msd-iter"
SONGEVAL_DIR = f"{LABS}/SongEval"
OUT = "/tmp/singtest/m2b"

SONGS = ["加州旅馆", "渡口", "青藏高原"]
CONDS = ["m10_b1_R000", "m10_b1_R010_z", "m10_b1_R050_z", "m10_b1_R100_z",
         "m10_b1_R200_z", "m10_b1_R500_z", "m10_b1_R1000_z", "m10_b1_R1000_d"]

sys.path.insert(0, SONGEVAL_DIR)
os.chdir(SONGEVAL_DIR)

from muq import MuQ
from omegaconf import OmegaConf
from hydra.utils import instantiate
from safetensors.torch import load_file

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
muq = MuQ.from_pretrained(MODEL_DIR).to(device).eval()
train_config = OmegaConf.load(os.path.join(SONGEVAL_DIR, 'config.yaml'))
model = instantiate(train_config.generator).to(device).eval()
sd = load_file(os.path.join(SONGEVAL_DIR, 'ckpt', 'model.safetensors'), device="cpu")
model.load_state_dict(sd, strict=False)

names = ['Coherence', 'Musicality', 'Memorability', 'Clarity', 'Naturalness']
out = {}
files = [("clean__" + s, f"{DATA}/clean/{s}.wav") for s in SONGS]
files += [(f"{c}__{s}", f"{DATA}/lossy/{c}__{s}.wav") for c in CONDS for s in SONGS]

for tag, path in files:
    wav, sr = librosa.load(path, sr=24000)
    audio = torch.tensor(wav).unsqueeze(0).to(device)
    with torch.no_grad():
        feat = muq(audio, output_hidden_states=True)["hidden_states"][6]
        scores = model(feat).squeeze(0).cpu().numpy()
    out[tag] = {n: round(float(v), 3) for n, v in zip(names, scores)}
    print(tag, out[tag])

os.makedirs(OUT, exist_ok=True)
json.dump(out, open(f"{OUT}/songeval_results.json", "w"), ensure_ascii=False, indent=1)

# 汇总
from scipy.stats import spearmanr
for n in names:
    vals = [np.mean([out[f"{c}__{s}"][n] for s in SONGS]) for c in CONDS]
    rho, p = spearmanr(range(len(vals)), vals)
    print(f"\n{n:<14} 三曲均值: {[round(v,2) for v in vals]}  rho={rho:+.3f} (p={p:.3f})")
