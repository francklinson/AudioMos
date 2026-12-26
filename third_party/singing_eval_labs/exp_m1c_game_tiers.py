#!/usr/bin/env python3
"""M1c 实验: GAME small vs medium 档位对比

三个维度:
1. 速度 (含模型加载)
2. 转谱质量: 以 clean 参考为基准, 各档转谱的音符序列差异
   (R000 自对齐应满分; 各损伤档与参考对齐的 pitch/rhythm)
3. 假音符抑制: 加州旅馆混音直推下, medium 是否仍把吉他前奏转成假长音

跑法: cd third_party/singing_eval_labs && python exp_m1c_game_tiers.py [--gpu 0]
"""
import os, sys, json, time, subprocess, argparse
import numpy as np

LABS = os.path.dirname(os.path.abspath(__file__))
GAME_REPO = f"{LABS}/GAME"
SE_REPO = f"{LABS}/Singing-Evaluation"
VOICE_MOS = "/mnt/test/scripts/label-studio-zch/label-studio-ml-backend/label_studio_ml/examples/voice_mos"
DATA = f"{VOICE_MOS}/data/packetloss"
OUT = "/tmp/singtest/m1c"

SMALL = f"{LABS}/models/GAME-1.0-small/model.pt"
MEDIUM = f"{LABS}/models/GAME-1.0-medium/model.pt"

SONGS = ["加州旅馆", "渡口", "青藏高原"]
# R000 自对齐 + 三档损伤对比
CONDS = ["m10_b1_R000", "m10_b1_R100_z", "m10_b1_R500_z", "m10_b1_R1000_z", "m10_b1_R1000_d"]


def game_transcribe(wav_path, mid_path, model, gpu="0"):
    """GAME 转谱到指定路径 (幂等)。GAME 写到音频同目录, 再移动。返回 (路径, 耗时秒)。"""
    if os.path.exists(mid_path):
        return mid_path, 0.0
    src_mid = os.path.splitext(wav_path)[0] + ".mid"
    if os.path.exists(src_mid):
        os.remove(src_mid)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, MPLCONFIGDIR="/tmp/mplconfig")
    t0 = time.time()
    r = subprocess.run(
        [sys.executable, "infer.py", "extract", wav_path, "-m", model,
         "--output-formats", "mid"],
        cwd=GAME_REPO, env=env, capture_output=True, text=True)
    elapsed = time.time() - t0
    if r.returncode != 0 or not os.path.exists(src_mid):
        print(r.stdout[-1500:], r.stderr[-1500:])
        raise RuntimeError(f"GAME failed: {wav_path} ({os.path.basename(model)})")
    import shutil; shutil.move(src_mid, mid_path)
    return mid_path, elapsed


def align_score(ref_mid, perf_mid, outdir):
    sys.path.insert(0, SE_REPO)
    for mod in ("eval", "report", "run"):
        sys.modules.pop(mod, None)
    import eval as sev
    sev.evaluate_midi_pair(ref_mid, perf_mid, outdir, sev.EvalConfig())
    with open(f"{outdir}/summary.json") as f:
        return json.load(f)


def note_stats(mid_path):
    import pretty_midi
    m = pretty_midi.PrettyMIDI(mid_path)
    notes = m.instruments[0].notes
    if not notes:
        return dict(n=0, dur_total=0.0, longest=0.0)
    durs = [n.end - n.start for n in notes]
    return dict(n=len(notes), dur_total=round(float(sum(durs)), 2),
                longest=round(float(max(durs)), 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="0")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    rows = []
    for tier, model in [("small", SMALL), ("medium", MEDIUM)]:
        # clean 参考: 用该档自己的 clean 转谱 (自对齐基线)
        ref_mid, t_ref = game_transcribe(f"{DATA}/clean/加州旅馆.wav",
                                         f"{OUT}/ref_{tier}__加州旅馆.mid", model, args.gpu)
        for song in SONGS:
            clean = f"{DATA}/clean/{song}.wav"
            rm, t = game_transcribe(clean, f"{OUT}/ref_{tier}__{song}.mid", model, args.gpu)
            st = note_stats(rm)
            rows.append(dict(tier=tier, song=song, condition="clean_ref", **st,
                             elapsed=round(t, 1)))
            print(f"[{tier}] ref {song}: {st} ({t:.1f}s)")

        for cond in CONDS[1:]:
            for song in SONGS:
                deg = f"{DATA}/lossy/{cond}__{song}.wav"
                if not os.path.exists(deg):
                    continue
                mid, t = game_transcribe(deg, f"{OUT}/{tier}__{cond}__{song}.mid", model, args.gpu)
                st = note_stats(mid)
                s = align_score(f"{OUT}/ref_{tier}__{song}.mid", mid,
                                f"{OUT}/align_{tier}_{cond}_{song}")
                sc = s["event_type_counts_scored"]
                row = dict(tier=tier, song=song, condition=cond, **st,
                           pitch=round(s["pitch_score"], 2),
                           rhythm=round(s["rhythm_score"], 2),
                           n_matched=sc.get("match", 0) + sc.get("substitution", 0),
                           n_deleted=sc.get("deletion", 0),
                           n_inserted=sc.get("insertion", 0),
                           elapsed=round(t, 1))
                rows.append(row)
                print(json.dumps(row, ensure_ascii=False))

    with open(f"{OUT}/results.json", "w") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print(f"\n明细: {OUT}/results.json")


if __name__ == "__main__":
    main()
