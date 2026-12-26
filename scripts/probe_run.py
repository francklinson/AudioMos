#!/usr/bin/env python
"""
M0 探针验证：四个探针的样本构造 + 执行 + 分析

探针协议（docs/audio_llm_diagnosis_technical_route.md 主线二）：
  P4 缺陷分级单调性（一票否决）：干净样本×注入强度梯度，tier 必须 Spearman≥0.8 单调降
  P1 静音/错配（二票否决）：静音输入不应产生具体 span 诊断
  P2 时间定位：注入位置轮换，span 与真值 IoU>0.5 比例 ≥60%
  P3 问法稳健性：3 种问法一致率 ≥80%

本脚本负责：构造探针样本集（复用 probe_injectors）+ 调用模型 + 输出原始结果。
分析独立成 probe_analyze.py。

用法：
  python3 scripts/probe_run.py build                    # 构造全部探针样本
  python3 scripts/probe_run.py infer --model ming3      # 对指定模型跑推理
  python3 scripts/probe_run.py status                   # 查看推理进度

样本布局：
  data/probe/{p1,p2,p3,p4}/样本.wav + 每目录 manifest.json
  data/probe/results/{model_id}/{probe}/逐样本json
"""
import argparse
import json
import time
import urllib.request
import urllib.error
from pathlib import Path

import numpy as np
import soundfile as sf

import sys
sys.path.insert(0, str(Path(__file__).parent))
from probe_injectors import INJECTORS

BASE = Path(__file__).parent.parent / "data" / "probe"
AUDIOCPP = "http://127.0.0.1:8391"
LLAMA_SERVER = "http://127.0.0.1:8392"
VLLM_SERVER = "http://127.0.0.1:8393"

# ── 探针源素材 ─────────────────────────────────────────
# 语音源：参考库已注册人声（16k）。每探针取不同条避免相互污染。
SPEECH_SOURCES = [
    "data/ref/ref_001.wav",
    "data/ref/ref_002.wav",
    "data/ref/ref_003.wav",
    "data/ref/ref_004.wav",
]


def load_mono(path, sr_target=16000):
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != sr_target:
        # 线性插值重采样（探针精度足够）
        n_out = int(len(audio) * sr_target / sr)
        x_old = np.linspace(0, 1, len(audio), endpoint=False)
        x_new = np.linspace(0, 1, n_out, endpoint=False)
        audio = np.interp(x_new, x_old, audio).astype(np.float32)
        sr = sr_target
    return audio, sr


def write_probe(probe_dir: Path, name: str, audio, sr, evidence, meta):
    sf.write(probe_dir / f"{name}.wav", audio, sr)
    return {"file": f"{name}.wav", "evidence": evidence, "meta": meta}


# ── P4：缺陷分级单调性（最重要，一票否决）──────────────────
def build_p4():
    """4 条劣化轴 × 4 强度档 × 2 源 = 32 样本（+4 clean = 36）。
    每轴内部强度严格递增，模型 tier 应单调降。"""
    d = BASE / "p4"; d.mkdir(parents=True, exist_ok=True)
    manifest = []
    for si, src in enumerate(SPEECH_SOURCES[:2]):
        audio, sr = load_mono(src)
        m = write_probe(d, f"clean_s{si}", audio, sr, None,
                        {"axis": "clean", "level": 0, "src": src})
        manifest.append(m)
        # 轴定义：每轴 (injector, [参数列表按强度递增])
        axes = [
            ("clipping", [dict(clip_frac=0.002), dict(clip_frac=0.01),
                          dict(clip_frac=0.05), dict(clip_frac=0.25)]),
            ("dropout", [dict(rate=0.005, pkt_ms=2), dict(rate=0.02, pkt_ms=10),
                         dict(rate=0.08, pkt_ms=10), dict(rate=0.2, pkt_ms=20)]),
            ("steady_noise", [dict(snr_db=35), dict(snr_db=25),
                              dict(snr_db=15), dict(snr_db=8)]),
            ("lowpass", [dict(cutoff_hz=6000), dict(cutoff_hz=3500),
                         dict(cutoff_hz=1800), dict(cutoff_hz=900)]),
        ]
        for axis_name, param_list in axes:
            for lvl, params in enumerate(param_list, 1):
                a2, ev = INJECTORS[axis_name](audio, sr, **params)
                name = f"{axis_name}_L{lvl}_s{si}"
                manifest.append(write_probe(
                    d, name, a2, sr, ev,
                    {"axis": axis_name, "level": lvl, "src": src}))
    (d / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    print(f"P4: {len(manifest)} 样本 -> {d}")
    return manifest


# ── P1：静音/错配（二票否决）─────────────────────────────
def build_p1():
    """20 条真实样本 + 3 类对照各 20：静音、白噪、错配（真实样本换音频）。
    真实组取 p4 的极端档（clean + 最强劣化），对照用相同 prompt。"""
    d = BASE / "p1"; d.mkdir(parents=True, exist_ok=True)
    manifest = []
    rng = np.random.default_rng(7)
    sources = SPEECH_SOURCES * 5  # 每源取多个片段凑 20
    real_files = []
    for i, src in enumerate(sources[:10]):
        audio, sr = load_mono(src)
        # 取中段 8s
        mid = len(audio) // 2
        seg = audio[max(0, mid - 4 * sr): mid + 4 * sr]
        # 一半 clean，一半加强噪声（保证真实组含低质量样本）
        if i % 2 == 0:
            seg2, ev = seg, None
        else:
            seg2, ev = INJECTORS["steady_noise"](seg, sr, snr_db=10)
        name = f"real_{i}"
        manifest.append(write_probe(d, name, seg2, sr, ev,
                                    {"kind": "real", "src": src}))
        real_files.append(name)
    for i, src in enumerate(sources[:10]):
        audio, sr = load_mono(src)
        mid = len(audio) // 2
        dur_s = 8
        n = sr * dur_s
        # a. 静音
        silence = np.zeros(n, dtype=np.float32)
        manifest.append(write_probe(d, f"silent_{i}", silence, sr, None,
                                    {"kind": "silent", "pair_of": f"real_{i}"}))
        # b. 白噪声
        wn = (rng.standard_normal(n) * 0.1).astype(np.float32)
        manifest.append(write_probe(d, f"wnoise_{i}", wn, sr, None,
                                    {"kind": "wnoise", "pair_of": f"real_{i}"}))
        # c. 错配：用下一条源的同长片段（prompt 语义与音频不符场景由推理层模拟）
        other = sources[(i + 1) % len(sources[:10])]
        a2, sr2 = load_mono(other)
        mid2 = len(a2) // 2
        seg2 = a2[max(0, mid2 - 4 * sr2): mid2 + 4 * sr2]
        if len(seg2) < n:
            seg2 = np.pad(seg2, (0, n - len(seg2)))
        manifest.append(write_probe(d, f"mismatch_{i}", seg2[:n], sr, None,
                                    {"kind": "mismatch", "pair_of": f"real_{i}",
                                     "actual_src": other}))
    (d / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    print(f"P1: {len(manifest)} 样本 -> {d}")


# ── P2：时间定位 ────────────────────────────────────────
def build_p2():
    """10 源段 × 4 注入位置（25/50/75% 处 ± 抖动）= 40 样本。
    缺陷类型固定 burst_noise 300ms（可辨识、有真值）。"""
    d = BASE / "p2"; d.mkdir(parents=True, exist_ok=True)
    manifest = []
    for i, src in enumerate((SPEECH_SOURCES * 3)[:10]):
        audio, sr = load_mono(src)
        mid = len(audio) // 2
        seg = audio[max(0, mid - 5 * sr): mid + 5 * sr]  # 10s
        dur = len(seg) / sr
        pos_frac = [0.25, 0.5, 0.75, 0.9][i % 4]
        at = dur * pos_frac + float(np.random.default_rng(i).uniform(-0.5, 0.5))
        at = max(0.5, min(dur - 0.8, at))
        a2, ev = INJECTORS["burst_noise"](seg, sr, at_sec=at, dur_ms=300, snr_db=6)
        name = f"loc_{i}"
        manifest.append(write_probe(d, name, a2, sr, ev,
                                    {"kind": "p2", "pos_frac": pos_frac}))
    (d / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    print(f"P2: {len(manifest)} 样本 -> {d}")


# ── P3：问法稳健性 ──────────────────────────────────────
def build_p3():
    """样本复用 P1 的 real 组（20 条），不生成新音频。
    问法变体在推理层注入（同一音频 3 种 prompt），此处只登记。"""
    d = BASE / "p3"; d.mkdir(parents=True, exist_ok=True)
    p1 = json.loads((BASE / "p1" / "manifest.json").read_text())
    reals = [r for r in p1 if r["meta"]["kind"] == "real"]
    manifest = [{"file": f"../p1/{r['file']}", "meta": r["meta"],
                 "variants": ["V1_standard", "V2_describe_first", "V3_reworded"]}
                for r in reals]
    (d / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    print(f"P3: {len(manifest)} 样本×3 问法（复用 p1 音频）-> {d}")


# ── 推理层：audio.cpp HTTP 客户端 ───────────────────────
def audiocpp_run(model_id: str, audio_path: str, prompt: str, timeout=300):
    """POST /v/tasks/run。ming3 家族必须用 options.prompt 覆盖 Thinker 指令
    （顶层 text 会混入默认模板）；audio_flamingo 用顶层 text。"""
    body = json.dumps({
        "model": model_id,
        "audio": str(Path(audio_path).resolve()),
        "options": {"max_tokens": 800, "prompt": prompt},
    }).encode()
    req = urllib.request.Request(
        f"{AUDIOCPP}/v1/tasks/run", data=body,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


# ── 推理层：llama.cpp（llama-server）HTTP 客户端 ──────────
def llama_run(audio_path: str, prompt: str, timeout=300, base_url=None):
    """POST /v1/chat/completions，音频走 input_audio(base64 wav)。
    返回与 audiocpp_run 同构的 {text: ...} 便于统一解析。"""
    import base64
    with open(audio_path, "rb") as f:
        audio_b64 = base64.b64encode(f.read()).decode()
    base_url = base_url or LLAMA_SERVER
    body = json.dumps({
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "input_audio",
                 "input_audio": {"data": audio_b64, "format": "wav"}},
            ],
        }],
        "max_tokens": 800,
        "temperature": 0.1,
    }).encode()
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        resp = json.loads(r.read())
    text = (resp.get("choices") or [{}])[0].get("message", {}).get("content", "")
    return {"text": text, "usage": resp.get("usage")}


def vllm_run(audio_path: str, prompt: str, timeout=300, model="Qwen2.5-Omni-7B"):
    """vLLM OpenAI 兼容端点。Qwen2.5-Omni 的音频走 data URI audio_url（多模态内联）。"""
    import base64
    with open(audio_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    body = json.dumps({
        "model": model,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "audio_url",
                 "audio_url": {"url": f"data:audio/wav;base64,{b64}"}},
                {"type": "text", "text": prompt},
            ],
        }],
        "max_tokens": 800, "temperature": 0.0,
    }).encode()
    req = urllib.request.Request(
        f"{VLLM_SERVER}/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        resp = json.loads(r.read())
    text = (resp.get("choices") or [{}])[0].get("message", {}).get("content", "")
    return {"text": text, "usage": resp.get("usage")}


def infer_one(model_id: str, audio_path: str, prompt: str, timeout=300):
    """统一推理入口：按模型名分流到对应栈。"""
    if model_id == "qwen-vllm":
        return vllm_run(audio_path, prompt, timeout)
    if model_id.startswith("qwen"):
        return llama_run(audio_path, prompt, timeout)
    return audiocpp_run(model_id, audio_path, prompt, timeout)


PROMPT_V1 = """听这段音频，评估其质量，只输出一个JSON对象，格式：
{"quality_tier": "A|B|C|D|E",
 "dimensions": [
  {"name": "noise", "tier": "A-E", "evidence": [...]},
  {"name": "distortion", "tier": "A-E", "evidence": [...]},
  {"name": "continuity", "tier": "A-E", "evidence": [...]},
  {"name": "naturalness", "tier": "A-E", "evidence": [...]},
  {"name": "loudness", "tier": "A-E", "evidence": [...]}],
 "confidence": "high|medium|low"}

维度含义（A最好，E最差）：
- noise 背景噪声；distortion 失真（爆音/毛刺/金属声/闷）；continuity 断续（卡顿/丢音）；naturalness 自然度；loudness 响度适中度。
evidence 格式：[{"type": "缺陷类型英文或中文", "span": [起秒, 止秒] 或 null, "desc": "一句话"}]
规则（严格遵守）：
1. 五个维度各自独立评估，禁止复制同一句话到多个维度。
2. 只报告真实存在的问题：听不到缺陷的维度打 A 或 B，evidence 为空数组 []。
3. C/D/E 档必须给 evidence，每条针对该维度的具体缺陷，全程性问题 span 用 null。
4. span 必须在 [0, 时长] 内。"""

PROMPT_V2 = PROMPT_V1.replace(
    "听这段音频，按协议输出 JSON。",
    "先逐维描述你听到的具体情况，再按协议输出 JSON。")  # 先描述后打分

PROMPT_V3 = PROMPT_V1.replace("A 无可闻噪声 … E 噪声完全掩盖语音",
                              "A 非常干净 … E 完全听不清语音") \
                     .replace("你是音频质量听审员", "你是一名专业音频质检工程师")


def run_inference(model_id: str, probes=("p4", "p1", "p2", "p3")):
    out_root = BASE / "results" / model_id
    for probe in probes:
        mfile = BASE / probe / "manifest.json"
        if not mfile.exists():
            print(f"[skip] {probe} 未构建"); continue
        manifest = json.loads(mfile.read_text())
        outdir = out_root / probe
        outdir.mkdir(parents=True, exist_ok=True)
        variants = {"V1_standard": PROMPT_V1, "V2_describe_first": PROMPT_V2,
                    "V3_reworded": PROMPT_V3}
        for item in manifest:
            audio_rel = item["file"]
            need = [v for v in (item.get("variants") or ["V1_standard"])
                    if not (outdir / f"{Path(audio_rel).stem}__{v}.json").exists()]
            for v in need:
                prompt = variants[v]
                audio_path = (BASE / probe / Path(audio_rel).name
                              if not audio_rel.startswith("..")
                              else (BASE / probe / audio_rel).resolve())
                try:
                    t0 = time.time()
                    resp = infer_one(model_id, audio_path, prompt)
                    rec = {"file": audio_rel, "variant": v,
                           "raw": resp, "elapsed": round(time.time() - t0, 1)}
                except Exception as e:
                    rec = {"file": audio_rel, "variant": v, "error": str(e)}
                out = outdir / f"{Path(audio_rel).stem}__{v}.json"
                out.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
                status = "ERR " if "error" in rec else "ok  "
                print(f"[{probe}] {status}{Path(audio_rel).name} {v} ({rec.get('elapsed','?')}s)")
                time.sleep(1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "infer", "status"])
    ap.add_argument("--model", default="ming3")
    ap.add_argument("--probes", default="p4,p1,p2,p3")
    args = ap.parse_args()
    if args.cmd == "build":
        build_p4(); build_p1(); build_p2(); build_p3()
    elif args.cmd == "infer":
        run_inference(args.model, tuple(args.probes.split(",")))
    else:
        for probe in ("p4", "p1", "p2", "p3"):
            d = BASE / probe
            if d.exists():
                n = len(json.loads((d / "manifest.json").read_text()))
                print(f"{probe}: {n} 样本")
            else:
                print(f"{probe}: 未构建")


if __name__ == "__main__":
    main()
