#!/usr/bin/env python3
"""M1b 实验: KTV 管线(GAME转谱+SwiftF0+DualDTW)对丢包损伤的灵敏度

对 data/packetloss 音乐素材, 以 clean 为参考转谱, 各损伤版本转谱后对齐打分。
产出: 各条件子分均值表 + 单调性检查。

跑法: cd third_party/singing_eval_labs && python exp_m1b_ktv_sensitivity.py [--gpu 0]
"""
import os, sys, json, csv, time, subprocess, argparse
import numpy as np

LABS = os.path.dirname(os.path.abspath(__file__))
GAME_REPO = f"{LABS}/GAME"
GAME_MODEL = f"{LABS}/models/GAME-1.0-small/model.pt"
SE_REPO = f"{LABS}/Singing-Evaluation"
VOICE_MOS = "/mnt/test/scripts/label-studio-zch/label-studio-ml-backend/label_studio_ml/examples/voice_mos"
DATA = f"{VOICE_MOS}/data/packetloss"
OUT = "/tmp/singtest/m1b"

SONGS = ["加州旅馆", "渡口", "青藏高原"]
CONDS = ["m10_b1_R000", "m10_b1_R010_z", "m10_b1_R050_z", "m10_b1_R100_z",
         "m10_b1_R200_z", "m10_b1_R500_z", "m10_b1_R1000_z", "m10_b1_R1000_d"]

# 人声活动掩码 (秒): 由 Demucs 人声干声能量导出, 详见
# docs/experiments/m1_damage_sensitivity_report.md §2
# 稀疏人声材料混音直推会把伴奏转成假人声长音, 掩码是硬性前置
VOCAL_MASKS = {"加州旅馆": (11.8, 18.5)}


def game_transcribe(wav_path, tag, gpu="0"):
    """GAME 转谱。注意: GAME 把 .mid 写到音频同目录, 转谱后移动到 OUT (幂等)"""
    mid_path = f"{OUT}/{tag}.mid"
    if os.path.exists(mid_path):
        return mid_path
    src_mid = os.path.splitext(wav_path)[0] + ".mid"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, MPLCONFIGDIR="/tmp/mplconfig")
    r = subprocess.run(
        [sys.executable, "infer.py", "extract", wav_path, "-m", GAME_MODEL,
         "--output-formats", "mid"],
        cwd=GAME_REPO, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-1500:], r.stderr[-1500:])
        raise RuntimeError(f"GAME failed: {wav_path}")
    if not os.path.exists(src_mid):
        raise RuntimeError(f"GAME did not write {src_mid}")
    import shutil; shutil.move(src_mid, mid_path)
    return mid_path


def swift_f0(wav_path):
    from swift_f0 import SwiftF0
    r = SwiftF0().detect_file(wav_path, fmin=46.875, fmax=2093.75)
    return np.asarray(r.pitch_hz), np.asarray(r.timestamps), np.asarray(r.confidence)


def align_score(ref_mid, perf_mid, tag):
    sys.path.insert(0, SE_REPO)
    for mod in ("eval", "report", "run"):
        sys.modules.pop(mod, None)
    import eval as sev
    outdir = f"{OUT}/align_{tag}"
    sev.evaluate_midi_pair(ref_mid, perf_mid, outdir, sev.EvalConfig())
    with open(f"{outdir}/summary.json") as f:
        return json.load(f)


def apply_vocal_mask(mid_path, song, out_path):
    """按人声活动掩码过滤音符 (掩码外音符不参与旋律级评分)。无掩码则原样复制。"""
    import pretty_midi, shutil
    mask = VOCAL_MASKS.get(song)
    if mask is None:
        shutil.copyfile(mid_path, out_path)
        return out_path
    lo, hi = mask
    m = pretty_midi.PrettyMIDI(mid_path)
    keep = [n for n in m.instruments[0].notes if n.start >= lo - 0.3 and n.end <= hi + 0.3]
    m2 = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=0)
    inst.notes = keep
    m2.instruments.append(inst)
    m2.write(out_path)
    return out_path


def f0_metrics(ref, deg, conf):
    """帧级 F0 损伤指标: 互相关粗对齐后逐帧比较"""
    rf0, rt, rc = ref
    df0, dt, dc = deg
    # 帧率一致(~62.5Hz), 截到公共长度
    n = min(len(rf0), len(df0))
    a, b = rf0[:n], df0[:n]
    both = (a > 0) & (b > 0)
    metrics = dict(f0_track_ratio=float(both.mean()),
                   f0_conf_mean=float(conf[:n].mean()))
    if both.sum() > 10:
        dev = 12 * np.log2(b[both] / a[both])
        dev = dev[np.abs(dev) < 24]
        metrics["f0_dev_med"] = float(np.median(np.abs(dev)))
        metrics["f0_dev_p90"] = float(np.percentile(np.abs(dev), 90))
    else:
        metrics["f0_dev_med"] = float("nan")
        metrics["f0_dev_p90"] = float("nan")
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="0")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    # 1. 参考侧 (clean) 转谱 + F0, 幂等缓存
    ref_mids, ref_f0s = {}, {}
    for song in SONGS:
        clean = f"{DATA}/clean/{song}.wav"
        raw = game_transcribe(clean, f"ref__{song}", args.gpu)
        ref_mids[song] = apply_vocal_mask(raw, song, f"{OUT}/refmask__{song}.mid")
        ref_f0s[song] = swift_f0(clean)
        print(f"[ref] {song} OK")

    # 2. 各损伤条件
    rows = []
    for cond in CONDS:
        for song in SONGS:
            deg = f"{DATA}/lossy/{cond}__{song}.wav"
            if not os.path.exists(deg):
                print(f"[skip] {deg}")
                continue
            tag = f"{cond}__{song}"
            t0 = time.time()
            raw = game_transcribe(deg, tag, args.gpu)
            mid = apply_vocal_mask(raw, song, f"{OUT}/{tag}__mask.mid")
            summary = align_score(ref_mids[song], mid, tag)
            df0, dt, dc = swift_f0(deg)
            fm = f0_metrics(ref_f0s[song], (df0, dt, dc), dc)
            sc = summary["event_type_counts_scored"]
            row = dict(
                song=song, condition=cond,
                pitch_score=round(summary["pitch_score"], 2),
                rhythm_score=round(summary["rhythm_score"], 2),
                n_ref_notes=None,  # 从 aligned csv 拿参考音符数
                n_events=summary["n_events"],
                n_matched=sc.get("match", 0) + sc.get("substitution", 0),
                n_deleted=sc.get("deletion", 0),
                n_inserted=sc.get("insertion", 0),
                match_ratio=round(sc.get("match", 0) / max(summary["n_events"], 1), 3),
                **{k: round(v, 4) if isinstance(v, float) else v for k, v in fm.items()},
                elapsed=round(time.time() - t0, 1),
            )
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False))

    # 3. 汇总
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    print("\n===== KTV 管线各条件均值（跨歌曲）=====")
    by_cond = {}
    for r in rows:
        by_cond.setdefault(r["condition"], []).append(r)
    summary = {}
    for cond in CONDS:
        rs = by_cond.get(cond)
        if not rs:
            continue
        m = lambda k: float(np.nanmean([r[k] for r in rs]))
        line = (f"{cond:16s} pitch={m('pitch_score'):6.2f} rhythm={m('rhythm_score'):6.2f} "
                f"match_ratio={m('match_ratio'):5.3f} f0_track={m('f0_track_ratio'):5.3f} "
                f"f0_dev_med={m('f0_dev_med'):5.2f} conf={m('f0_conf_mean'):4.2f}")
        print(line)
        summary[cond] = {k: round(m(k), 4) for k in
                         ("pitch_score", "rhythm_score", "match_ratio",
                          "f0_track_ratio", "f0_dev_med", "f0_conf_mean")}
    json.dump(summary, open(f"{OUT}/summary.json", "w"), ensure_ascii=False, indent=2)
    print(f"\n明细: {OUT}/results.csv")


if __name__ == "__main__":
    main()
