#!/usr/bin/env python3
"""
M3b: PEAQb 对音箱评估 399 试次（须用 /tmp/aquatk-venv 隔离环境）。

用法：/tmp/aquatk-venv/bin/python third_party/singing_eval_labs/exp_m3b_speaker_eval_peaqb.py
结果：/tmp/singtest/m3/peaqb_results.json（与 metrics_results.json 分开存，最后合并）
"""
import csv
import json
import sys
from pathlib import Path

LABS = Path(__file__).resolve().parent
VM = LABS.parent.parent
STIM = VM / "data" / "subjective" / "speaker_eval" / "stimuli"
MANIFEST = VM / "data" / "subjective" / "speaker_eval" / "manifest.csv"
OUT = Path("/tmp/singtest/m3/peaqb_results.json")

from aquatk.metrics.PEAQ.peaq_basic import process_audio_files  # noqa: E402


def safe_process(ref, deg):
    try:
        return process_audio_files(ref, deg)
    except ValueError:
        return None


def main():
    rows = list(csv.DictReader(open(MANIFEST, encoding="utf-8-sig")))
    by_mat = {}
    for r in rows:
        by_mat.setdefault(r["material"], []).append(r)

    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    pending = [r for r in rows if r["file"] not in out]
    print(f"[peaqb] 待跑 {len(pending)} 个")
    for i, r in enumerate(pending):
        ref = next((STIM / x["file"] for x in by_mat[r["material"]]
                    if x["condition_id"] == "X000"), None)
        deg = STIM / r["file"]
        res = safe_process(str(ref), str(deg))
        if res is None:
            out[r["file"]] = dict(ODG=None, DI=None, error="log10 domain")
        else:
            out[r["file"]] = dict(
                ODG=round(float(res["ODG_list"][-1]), 3),
                DI=round(float(res["DI_list"][-1]), 3))
        if (i + 1) % 10 == 0:
            OUT.parent.mkdir(parents=True, exist_ok=True)
            OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
            print(f"  [{i+1}/{len(pending)}] 已保存")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"[peaqb] 完成 {len(out)} 条 → {OUT}")


if __name__ == "__main__":
    main()
