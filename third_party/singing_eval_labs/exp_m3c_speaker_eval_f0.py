#!/usr/bin/env python3
"""
M3c: 帧级 F0 (SwiftF0) 对音箱评估 399 试次——旋律存活度指标。

与 M1b 的差异：这里没有 GAME 转谱对齐环节，直接对 ref/deg 各提取帧级 F0，
时间对齐用互相关找全局偏移（素材来自同源文件，时移为常数），
输出帧级 F0 偏差 med/p90（半音）。

注意：19 段素材含纯鼓/配乐/音效（低频组大半无人声），SwiftF0 对无人声段
置信度低，结果需按素材类型分桶解读——这本身就是有价值的对照信息：
"旋律存活度只对人声主导素材有效"。

结果：/tmp/singtest/m3/f0_results.json
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

LABS = Path(__file__).resolve().parent
VM = LABS.parent.parent
STIM = VM / "data" / "subjective" / "speaker_eval" / "stimuli"
MANIFEST = VM / "data" / "subjective" / "speaker_eval" / "manifest.csv"
OUT = Path("/tmp/singtest/m3/f0_results.json")

sys.path.insert(0, str(LABS))
from swift_f0 import SwiftF0  # noqa: E402

HOP = 0.01  # 10ms 帧


def extract_f0(path, predictor):
    r = predictor.detect_file(str(path), fmin=46.875, fmax=2093.75)
    return np.asarray(r.pitch_hz), np.asarray(r.confidence)


def find_offset(ref_f0, deg_f0, max_shift=50):
    """互相关找全局帧偏移。"""
    a = (ref_f0 > 0).astype(float)
    b = (deg_f0 > 0).astype(float)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    best, best_s = 0, 0
    for s in range(-max_shift, max_shift + 1):
        if s >= 0:
            c = np.dot(a[s:], b[:n - s])
        else:
            c = np.dot(a[:n + s], b[-s:])
        if c > best:
            best, best_s = c, s
    return best_s


def hz_to_semitone(f):
    return 12 * np.log2(np.maximum(f, 1e-6) / 440.0)


def main():
    rows = list(csv.DictReader(open(MANIFEST, encoding="utf-8-sig")))
    by_mat = {}
    for r in rows:
        by_mat.setdefault(r["material"], []).append(r)

    predictor = SwiftF0()
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    pending = [r for r in rows if r["file"] not in out]
    print(f"[f0] 待跑 {len(pending)} 个")

    for i, r in enumerate(pending):
        ref_row = next(x for x in by_mat[r["material"]]
                       if x["condition_id"] == "X000")
        try:
            rf, rc = extract_f0(STIM / ref_row["file"], predictor)
            df, dc = extract_f0(STIM / r["file"], predictor)
            shift = find_offset(rf, df)
            n = min(len(rf) - max(0, shift), len(df) - max(0, -shift))
            rs, ds = max(0, shift), max(0, -shift)
            rf2, df2 = rf[rs:rs + n], df[ds:ds + n]
            rc2, dc2 = rc[rs:rs + n], dc[ds:ds + n]
            # 双侧都有 F0 且置信度够的帧
            m = (rf2 > 0) & (df2 > 0) & (rc2 > 0.5) & (dc2 > 0.5)
            if m.sum() < 20:
                out[r["file"]] = dict(
                    f0_dev_med=None, f0_dev_p90=None,
                    voiced_frames_ratio=round(float(m.mean()), 4),
                    note="voiced frames insufficient")
            else:
                dev = np.abs(hz_to_semitone(df2[m]) - hz_to_semitone(rf2[m]))
                out[r["file"]] = dict(
                    f0_dev_med=round(float(np.median(dev)), 3),
                    f0_dev_p90=round(float(np.percentile(dev, 90)), 3),
                    voiced_frames_ratio=round(float(m.mean()), 4))
        except Exception as e:
            out[r["file"]] = dict(f0_dev_med=None, f0_dev_p90=None, error=str(e)[:200])
        if (i + 1) % 20 == 0:
            OUT.parent.mkdir(parents=True, exist_ok=True)
            OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
            print(f"  [{i+1}/{len(pending)}] 已保存")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"[f0] 完成 {len(out)} 条 → {OUT}")


if __name__ == "__main__":
    main()
