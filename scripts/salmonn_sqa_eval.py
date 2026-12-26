#!/usr/bin/env python
"""SALMONN-SQA 基线对照评测（docs/salmonn_sqa_baseline_design.md E1-E5）。

用法（须用 .venv_salmonn，transformers 4.28 锁定环境）：
  .venv_salmonn/bin/python scripts/salmonn_sqa_eval.py infer --task onlyscore
  .venv_salmonn/bin/python scripts/salmonn_sqa_eval.py infer --task description
  .venv_salmonn/bin/python scripts/salmonn_sqa_eval.py analyze

产物：
  data/probe/results/salmonn-sqa/{task}__{stem}.json   单条原始输出
  data/probe/results/salmonn-sqa/analysis.json         汇总分析
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# SQA 分支 test_prompts.json 的任务 prompt（逐字抄，勿改写）
TASK_PROMPTS = {
    "onlyscore": "<Speech><SpeechHere></Speech> Please evaluate the quality of the speech sample and only answer me with a score.",
    "description": "<Speech><SpeechHere></Speech> Please evaluate the quality of the speech sample.",
    "onlyscore_nisqa": "<Speech><SpeechHere></Speech> Please evaluate the quality of the speech sample and only answer me with a score according to NISQA standards.",
    "onlyscore_somos": "<Speech><SpeechHere></Speech> Please evaluate the quality of the speech sample and only answer me with a score based on SOMOS standards.",
    "onlyscore_bvcc": "<Speech><SpeechHere></Speech> Please evaluate the quality of the speech sample and only answer me with a score in accordance with BVCC standards.",
    "spk_similarity": "<Speech><SpeechHere></Speech> Please give a score of the speaker similarity of the voices in the audio.",
    "abtest": "<Speech><SpeechHere></Speech> Could you please indicate which speech sample has better quality?",
}


def cmd_infer(args):
    sys.path.insert(0, os.path.join(ROOT, "salmonn_code"))
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    import torch
    from transformers import WhisperFeatureExtractor

    from config import Config
    from models.salmonn import SALMONN
    from utils import prepare_one_sample

    cfg_path = os.path.join(ROOT, "salmonn_code", "configs", "sqa_eval_config.yaml")
    cli_args = argparse.Namespace(cfg_path=cfg_path, options=None, cfg_options=None)
    cfg = Config(cli_args)

    device = f"cuda:{args.device}"
    model = SALMONN.from_config(cfg.config.model)
    model.to(device)
    model.eval()

    wav_processor = WhisperFeatureExtractor.from_pretrained(cfg.config.model.whisper_path)

    prompt = [cfg.config.model.prompt_template.format(TASK_PROMPTS[args.task])]

    manifest = json.load(open(os.path.join(ROOT, "data", "probe", "p4", "manifest.json")))
    results_dir = os.path.join(ROOT, "data", "probe", "results", "salmonn-sqa")
    os.makedirs(results_dir, exist_ok=True)

    for item in manifest:
        stem = os.path.splitext(item["file"])[0]
        out_path = os.path.join(results_dir, f"{args.task}__{stem}.json")
        if os.path.exists(out_path) and not args.overwrite:
            print(f"skip {stem}")
            continue
        wav_path = os.path.join(ROOT, "data", "probe", "p4", item["file"])
        samples = prepare_one_sample(wav_path, wav_processor, cuda_enabled=False)
        samples = {k: v.to(device) for k, v in samples.items()}
        t0 = time.time()
        with torch.cuda.amp.autocast(dtype=torch.float16):
            text = model.generate(samples, cfg.config.generate, prompts=prompt)[0]
        elapsed = time.time() - t0
        text = text.split("</s>")[0].replace("<s>", "").strip()
        rec = {
            "stem": stem,
            "task": args.task,
            "text": text,
            "elapsed": round(elapsed, 1),
            "meta": item["meta"],
            "evidence": item.get("evidence"),
        }
        with open(out_path, "w") as f:
            json.dump(rec, f, ensure_ascii=False, indent=1)
        print(f"[{stem}] {elapsed:.1f}s -> {text[:120]}")


SCORE_RE = None  # compiled lazily to avoid import cost


def parse_score(text):
    import re
    m = re.search(r"(\d+(?:\.\d+)?)", text)
    return float(m.group(1)) if m else None


AXES = ["clipping", "dropout", "steady_noise", "lowpass"]


def cmd_analyze(args):
    from scipy.stats import spearmanr

    manifest = {os.path.splitext(x["file"])[0]: x for x in
                json.load(open(os.path.join(ROOT, "data", "probe", "p4", "manifest.json")))}
    results_dir = os.path.join(ROOT, "data", "probe", "results", "salmonn-sqa")

    out = {}

    # ---- E1: onlyscore 单调性 ----
    for task_key in ["onlyscore", "onlyscore_nisqa", "onlyscore_somos", "onlyscore_bvcc"]:
        scores = {}
        for stem in manifest:
            p = os.path.join(results_dir, f"{task_key}__{stem}.json")
            if os.path.exists(p):
                s = parse_score(json.load(open(p))["text"])
                if s is not None:
                    scores[stem] = s
        if not scores:
            continue
        per_axis = {}
        for axis in AXES:
            pts = []
            for L in [1, 2, 3, 4]:
                for sfx in ["s0", "s1"]:
                    stem = f"{axis}_L{L}_{sfx}"
                    if stem in scores:
                        pts.append((L, scores[stem]))
            if len(pts) >= 3:
                lv = [p[0] for p in pts]
                sc = [p[1] for p in pts]
                rho = spearmanr(lv, sc).statistic
                per_axis[axis] = {
                    "rho": round(float(rho), 3) if rho == rho else None,
                    "points": pts,
                    "unique_scores": sorted(set(sc)),
                }
        out[task_key] = {
            "n": len(scores),
            "score_range": [min(scores.values()), max(scores.values())] if scores else None,
            "clean_scores": [scores.get(s) for s in ["clean_s0", "clean_s1"] if s in scores],
            "per_axis_monotonicity": per_axis,
            "collapse": (len(set(scores.values())) <= 2) if scores else None,
            "raw": scores,
        }

    # ---- E2: description 维度 ----
    descs = {}
    for stem in manifest:
        p = os.path.join(results_dir, f"description__{stem}.json")
        if os.path.exists(p):
            descs[stem] = json.load(open(p))["text"]
    if descs:
        clean_s0 = descs.get("clean_s0", "")
        out["description"] = {
            "n": len(descs),
            "clean_s0": clean_s0,
            "identical_texts": len(set(descs.values())) < len(descs),
            "unique_text_count": len(set(descs.values())),
            "all_texts": descs,
        }

    with open(os.path.join(results_dir, "analysis.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 摘要 ----
    print("=" * 70)
    for tk in ["onlyscore", "onlyscore_nisqa", "onlyscore_somos", "onlyscore_bvcc"]:
        if tk not in out:
            continue
        d = out[tk]
        print(f"E1 [{tk}] n={d['n']} range={d['score_range']} clean={d['clean_scores']} 坍缩={d['collapse']}")
        for axis, ad in d["per_axis_monotonicity"].items():
            print(f"   {axis:14s} ρ={ad['rho']}  scores={ad['unique_scores']}")
    if "description" in out:
        print("=" * 70)
        print(f"E2 description n={out['description']['n']} 唯一文本数={out['description']['unique_text_count']}")
    print("=" * 70)
    print("完整结果: data/probe/results/salmonn-sqa/analysis.json")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("infer")
    p1.add_argument("--task", required=True, choices=list(TASK_PROMPTS))
    p1.add_argument("--device", type=int, default=0)
    p1.add_argument("--overwrite", action="store_true")
    p2 = sub.add_parser("analyze")
    args = ap.parse_args()
    if args.cmd == "infer":
        cmd_infer(args)
    else:
        cmd_analyze(args)


if __name__ == "__main__":
    main()
