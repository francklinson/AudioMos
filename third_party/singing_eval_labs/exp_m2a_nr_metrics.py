#!/usr/bin/env python3
"""M2a 实验: 无参考音乐指标在丢包梯度上的行为

已就绪方案:
1. audiobox-aesthetics (Meta, CC-BY-4.0) — 4轴: CE/CU/PC/PQ, PQ是技术质量轴
2. SongEval (ASLP-lab, CC BY-NC-SA) — 5维, MuQ编码器底座 (单独跑, 见 test_songeval_offline.py)

待权重下载完成后:
3. AESCA KAN (CyberAgent, Apache-2.0) — 4轴同audiobox, KAN版

素材: data/packetloss 3曲 × 8档
跑法: cd third_party/singing_eval_labs && python exp_m2a_nr_metrics.py [--gpu 0] [--aesca]
"""
import os, sys, json, argparse
import numpy as np

LABS = os.path.dirname(os.path.abspath(__file__))
VOICE_MOS = "/mnt/test/scripts/label-studio-zch/label-studio-ml-backend/label_studio_ml/examples/voice_mos"
DATA = f"{VOICE_MOS}/data/packetloss"
OUT = "/tmp/singtest/m2a"

SONGS = ["加州旅馆", "渡口", "青藏高原"]
# 主梯度: m10 (10ms) b1 (单包) z (zero-stuffing) —— 与 M1 系列同口径, 可直接对比
# clean/ 单独目录作为 R000 干净对照 (与 m10_b1_R000 应等价, 双跑验证)
CONDS = ["m10_b1_R000", "m10_b1_R010_z", "m10_b1_R050_z", "m10_b1_R100_z",
         "m10_b1_R200_z", "m10_b1_R500_z", "m10_b1_R1000_z", "m10_b1_R1000_d"]


def collect_files():
    """clean + 各损伤档, 返回 [(tag, path)]"""
    files = []
    for song in SONGS:
        files.append((f"clean__{song}", f"{DATA}/clean/{song}.wav"))
        for cond in CONDS:
            p = f"{DATA}/lossy/{cond}__{song}.wav"
            if os.path.exists(p):
                files.append((f"{cond}__{song}", p))
    return files


def run_audiobox(files, gpu):
    """audiobox-aesthetics 4轴 (16kHz 重采样, 10s 窗口加权)"""
    from audiobox_aesthetics.infer import AesPredictor
    predictor = AesPredictor(
        checkpoint_pth=f"{LABS}/models/audiobox-aesthetics/checkpoint.pt")
    out = {}
    B = 4
    for i in range(0, len(files), B):
        chunk = files[i:i+B]
        results = predictor.forward([{"path": p} for _, p in chunk])
        for (tag, _), r in zip(chunk, results):
            out[tag] = {k: round(float(v), 3) for k, v in r.items()}
        print(f"  [audiobox] {i+len(chunk)}/{len(files)}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--aesca", action="store_true", help="AESCA KAN (需权重下载完成)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", args.gpu)

    files = collect_files()
    print(f"待测文件: {len(files)} 个")

    all_out = {}
    all_out["audiobox"] = run_audiobox(files, args.gpu)
    json.dump(all_out, open(f"{OUT}/audiobox_results.json", "w"), ensure_ascii=False, indent=1)
    print(f"audiobox 完成 → {OUT}/audiobox_results.json")

    # 汇总打印
    from scipy.stats import spearmanr
    for axis in ["PQ", "PC", "CE", "CU"]:
        print(f"\n=== audiobox {axis} 轴 (三曲均值) ===")
        for cond in CONDS:
            vs = [all_out["audiobox"][f"{cond}__{s}"][axis] for s in SONGS
                  if f"{cond}__{s}" in all_out["audiobox"]]
            vs0 = [all_out["audiobox"][f"clean__{s}"][axis] for s in SONGS]
            print(f"  {cond:<16} {np.mean(vs):6.2f} (clean基线 {np.mean(vs0):6.2f})")
        vals, ok = [], True
        for cond in CONDS:
            vs = [all_out["audiobox"][f"{cond}__{s}"][axis] for s in SONGS
                  if f"{cond}__{s}" in all_out["audiobox"]]
            if vs:
                vals.append(np.mean(vs))
        rho, p = spearmanr(range(len(vals)), vals)
        print(f"  → 单调性 rho={rho:+.3f} (p={p:.3f})")


if __name__ == "__main__":
    main()
