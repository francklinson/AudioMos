#!/usr/bin/env python3
"""SongEval 离线推理验证脚本（MuQ 权重从本地目录加载，不经 HF Hub）

用法:
  HF_ENDPOINT=https://hf-mirror.com 或权重已在本地时直接:
  python test_songeval_offline.py <audio_path> [model_dir]

验证内容:
  1. MuQ-large-msd-iter 编码器从本地目录加载
  2. SongEval 5 维审美评分输出 (Coherence/Musicality/Memorability/Clarity/Naturalness)
"""
import sys, os, json
import numpy as np
import torch
import librosa

MODEL_DIR = sys.argv[2] if len(sys.argv) > 2 else "/mnt/test/scripts/singing_eval_labs/models/MuQ-large-msd-iter"
SONGEVAL_DIR = "/mnt/test/scripts/singing_eval_labs/SongEval"

sys.path.insert(0, SONGEVAL_DIR)
os.chdir(SONGEVAL_DIR)  # ckpt 相对路径

from muq import MuQ
from omegaconf import OmegaConf
from hydra.utils import instantiate
from safetensors.torch import load_file

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"device: {device}, MuQ dir: {MODEL_DIR}")

# 1. 加载 MuQ 编码器（本地权重）
muq = MuQ.from_pretrained(MODEL_DIR)
muq = muq.to(device).eval()

# 2. 加载 SongEval 打分头
train_config = OmegaConf.load(os.path.join(SONGEVAL_DIR, 'config.yaml'))
model = instantiate(train_config.generator).to(device).eval()
state_dict = load_file(os.path.join(SONGEVAL_DIR, 'ckpt', 'model.safetensors'), device="cpu")
model.load_state_dict(state_dict, strict=False)

# 3. 推理
audio_path = sys.argv[1]
wav, sr = librosa.load(audio_path, sr=24000)
audio = torch.tensor(wav).unsqueeze(0).to(device)
with torch.no_grad():
    output = muq(audio, output_hidden_states=True)
    feat = output["hidden_states"][6]
    scores = model(feat).squeeze(0)

names = ['Coherence', 'Musicality', 'Memorability', 'Clarity', 'Naturalness']
result = {n: round(s.item(), 4) for n, s in zip(names, scores)}
print(json.dumps({os.path.basename(audio_path): result}, ensure_ascii=False, indent=2))
