#!/usr/bin/env python3
"""
M3: 对音箱评估主观实验的 399 个试次批量跑客观指标（与主观分对照用）。

指标集（候选池 v1.0 的主力+补位+无参考）：
  全参考: ViSQOL Audio 模式 (ref=同素材 X000 干净对照)
  无参考: audiobox-aesthetics PQ/CU/CE 轴
后续补充（本轮不含）: PEAQb 须隔离 venv、帧级F0须掩码对齐，单独跑。

输入：data/subjective/speaker_eval/manifest.csv（劣化文件）+ stimuli/X000__*.wav（干净对照）
输出：/tmp/singtest/m3/metrics_results.json
     （key=文件名，value=dict(visqol=…, pq=…, cu=…, ce=…)，失败项字段为 null）

用法：python3 third_party/singing_eval_labs/exp_m3_speaker_eval_metrics.py
      分两阶段：--stage visqol / --stage audiobox，可断点续跑（结果合并写盘）
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

LABS = Path(__file__).resolve().parent
VM = LABS.parent.parent  # voice_mos 根
STIM = VM / "data" / "subjective" / "speaker_eval" / "stimuli"
MANIFEST = VM / "data" / "subjective" / "speaker_eval" / "manifest.csv"
OUT = Path("/tmp/singtest/m3")
RESULTS = OUT / "metrics_results.json"


def load_manifest():
    rows = list(csv.DictReader(open(MANIFEST, encoding="utf-8-sig")))
    by_mat = {}
    for r in rows:
        by_mat.setdefault(r["material"], []).append(r)
    return rows, by_mat


def load_results():
    if RESULTS.exists():
        return json.load(open(RESULTS))
    return {}


def save_results(d):
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(d, open(RESULTS, "w"), ensure_ascii=False, indent=1)


def ref_for(row, by_mat):
    """全参考的参考 = 同素材的 X000 干净对照。"""
    for r in by_mat[row["material"]]:
        if r["condition_id"] == "X000":
            return STIM / r["file"]
    return None


def stage_visqol(rows, by_mat, results):
    from visqol.api import VisqolApi  # noqa: 延迟导入，加快启动

    api = VisqolApi()
    api.create(mode="audio")  # Audio 模式（非 speech），模型随包自带
    pending = [r for r in rows
               if results.get(r["file"], {}).get("visqol") is None]
    print(f"[visqol] 待跑 {len(pending)} 个（全参考）")
    for i, r in enumerate(pending):
        deg = STIM / r["file"]
        ref = ref_for(r, by_mat)
        try:
            res = api.measure(str(ref), str(deg))
            results.setdefault(r["file"], {})["visqol"] = round(res.moslqo, 3)
        except Exception as e:
            print(f"  [fail] {r['file']}: {e}")
            results.setdefault(r["file"], {})["visqol"] = None
        if (i + 1) % 20 == 0:
            save_results(results)
            print(f"  [{i+1}/{len(pending)}] 已保存")
    save_results(results)
    print(f"[visqol] 完成")


def stage_audiobox(rows, results):
    sys.path.insert(0, str(LABS))
    os.chdir(LABS)
    from audiobox_aesthetics.infer import AesPredictor

    ckpt = str(LABS / "models" / "audiobox-aesthetics" / "checkpoint.pt")
    predictor = AesPredictor(checkpoint_pth=ckpt)
    pending = [r for r in rows
               if results.get(r["file"], {}).get("pq") is None]
    print(f"[audiobox] 待跑 {len(pending)} 个（无参考）")
    CHUNK = 4
    for i in range(0, len(pending), CHUNK):
        chunk = pending[i:i + CHUNK]
        try:
            rs = predictor.forward([{"path": str(STIM / r["file"])} for r in chunk])
            for r, out in zip(chunk, rs):
                d = results.setdefault(r["file"], {})
                d["pq"] = round(float(out["PQ"]), 3)
                d["cu"] = round(float(out["CU"]), 3)
                d["ce"] = round(float(out["CE"]), 3)
        except Exception as e:
            print(f"  [fail chunk {i}]: {e}")
            for r in chunk:
                results.setdefault(r["file"], {})["pq"] = None
        if (i // CHUNK + 1) % 10 == 0:
            save_results(results)
            print(f"  [{min(i+CHUNK, len(pending))}/{len(pending)}] 已保存")
    save_results(results)
    print("[audiobox] 完成")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["visqol", "audiobox", "all"],
                    default="all")
    args = ap.parse_args()

    rows, by_mat = load_manifest()
    results = load_results()
    print(f"manifest {len(rows)} 条，已有结果 {len(results)} 条")

    t0 = time.time()
    if args.stage in ("visqol", "all"):
        stage_visqol(rows, by_mat, results)
    if args.stage in ("audiobox", "all"):
        stage_audiobox(rows, results)
    print(f"总耗时 {time.time()-t0:.0f}s → {RESULTS}")


if __name__ == "__main__":
    main()
