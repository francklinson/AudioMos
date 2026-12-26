#!/usr/bin/env python3
"""
Jev-Tiny GGUF 版评测（audio.cpp 原生推理）— 取代原 Python/HF 版两个脚本

背景：Jev-Tiny 三轮 Python 版 + 一轮 GGUF 版均否决（详见 docs/experiments/jev_tiny_bakeoff_report.md）。
质量评分头不可用（官方真值 5 维相关全负、P4 单调性 8 项仅 1 项通过）；
noul 决策头正常（93% 准确率）。本脚本保留用于：
  1. 稳态噪声窄用途探针（steady_noise × noisiness 问法，唯一 PASS 项）
  2. 未来复验或上游模型更新后的回归测试

依赖：audiocpp CLI（v0.9.7+ 含 qwen_audio_jev 家族）+ GGUF 权重
权重：models/Qwen-Audio-Jev-GGUF/qwen-audio-3.1-jev-tiny-q8_0.gguf
     （上游 audio-cpp/Qwen-Audio-Jev-GGUF，sha256 前24位 14c2c22fdcb52592e4d417bc）
用法：
  python3 scripts/jev_gguf_eval.py score <audio> [question]   # 单条评分
  python3 scripts/jev_gguf_eval.py noul  <audio> <question>   # 单条命题判断
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

CLI = "/mnt/test/scripts/VersTTS/audiocpp-v097-build/build/bin/audiocpp_cli"
MODEL = Path(__file__).parent.parent / "models" / "Qwen-Audio-Jev-GGUF" / "qwen-audio-3.1-jev-tiny-q8_0.gguf"
DEVICE = "7"   # 独立评测卡，避开生产 8391 服务占用的卡

CRITERIA = '["Very poor (1)","Poor (2)","Fair (3)","Good (4)","Excellent (5)"]'

# 官方 catalog.json 逐字问法
DIM_QUESTIONS = {
    "quality": "Rate the overall perceptual speech quality from 1 to 5.",
    "noisiness": "Rate speech quality with respect to noise artifacts from 1 to 5.",
    "discontinuity": "Rate speech quality with respect to discontinuities from 1 to 5.",
    "coloration": "Rate speech quality with respect to coloration from 1 to 5.",
    "loudness": "Rate speech quality with respect to loudness from 1 to 5.",
}


def run(audio, question, decision_type, extra=None, device=DEVICE):
    if not MODEL.exists():
        sys.exit(f"GGUF 权重未找到: {MODEL}")
    cmd = [CLI, "--task", "cls", "--family", "qwen_audio_jev",
           "--model", str(MODEL), "--backend", "cuda", "--device", device,
           "--threads", "8", "--audio", str(audio), "--text", question,
           "--request-option", f"decision_type={decision_type}"]
    if decision_type == "score":
        cmd += ["--request-option", f"criteria={CRITERIA}",
                "--request-option", "score_values=[1,2,3,4,5]"]
    if extra:
        cmd += extra
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    for line in r.stdout.splitlines():
        if line.startswith("custom_schema_output="):
            payload = json.loads(line[len("custom_schema_output="):])
            qid = list(payload["data"]["answers"])[0]
            return payload["data"]["answers"][qid]
    sys.exit(f"推理失败:\n{r.stdout[-400:]}\n{r.stderr[-200:]}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    ps = sub.add_parser("score")
    ps.add_argument("audio")
    ps.add_argument("question", nargs="?", default=DIM_QUESTIONS["quality"])
    ps.add_argument("--dim", choices=list(DIM_QUESTIONS), help="按官方维度问法覆盖 question")
    pn = sub.add_parser("noul")
    pn.add_argument("audio")
    pn.add_argument("question")
    pn.add_argument("--voice-ref", help="第二路音频（audio_1）")
    args = p.parse_args()

    if args.cmd == "score":
        q = DIM_QUESTIONS[args.dim] if args.dim else args.question
        ans = run(args.audio, q, "score")
        print(json.dumps({"question": q, "mapped_score": ans["mapped_score"],
                          "score": ans["score"], "probabilities": ans["probabilities"]},
                         ensure_ascii=False, indent=1))
    else:
        extra = ["--voice-ref", args.voice_ref] if args.voice_ref else None
        ans = run(args.audio, args.question, "noul", extra=extra)
        print(json.dumps({"question": args.question, "noul": ans["noul"]},
                         ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
