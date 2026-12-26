#!/usr/bin/env python
"""
听审模型横评（bake-off）：开放式听审 + 规则解析评分

候选：Ming3-Tiny(基准) / LFM3-Audio-2B / LFM2.5-Audio-1.5B / Qwen2.5-Omni-3B(vLLM) / Qwen3-Omni-30B(llama.cpp)
样本：P4 关键 10 条（clean×2 + 各轴 L3/L4×源）
指标：
  1. 检出率：劣化样本中报出对应缺陷类型（词典匹配）
  2. 虚警率：clean 样本报出缺陷
  3. 定位提及：听审文本含时间标注（加分项参考）
"""
import json, re, sys, subprocess, time
import urllib.request
from pathlib import Path

AUDIT_PROMPT = ("请仔细听这段音频，逐条详细描述你听到的所有质量问题（噪声、失真、断续、闷、"
                "响度异常等），每条注明出现的时间位置和严重程度。如果没有问题请明确说'无质量问题'。"
                "不要打分，只描述。")

TYPE_MAP = {
    'steady_noise':   ['背景噪声','底噪','嘶嘶','白噪声','粉噪声','轰鸣','路噪','发动机','环境噪声','噪声','噪音'],
    'clipping':       ['削波','尖锐','刺耳','过载','破音','爆音','失真'],
    'dropout':        ['丢音','缺失','中断','断续','跳变','缺口','截断'],
    'muffled':        ['闷','狭窄的管道','吸音材料','缺乏清晰度','不清晰'],
}
NEGATIONS = ['无噪声','无失真','无断续','无闷响','没有噪声','没有失真','没有断续','无质量问题','无明显的','不存在','未发现','听不到','没有明显','清晰干净','没有可察觉的']

def parse_types(text):
    if not text: return set()
    cleaned = text
    for n in NEGATIONS: cleaned = cleaned.replace(n, '')
    raw = text.strip().replace('\n',' ')
    if len(raw) < 120 and re.search(r'(没有|无|未|听不)[^。]{0,30}(问题|异常|缺陷)', raw) and raw.count('。') <= 1:
        return set()
    return {t for t, kws in TYPE_MAP.items() if any(kw in cleaned for kw in kws)}

# 样本：stem → (真实轴类型, 文件)
SAMPLES = {
    'clean_s0':          (None, 'data/probe/p4/clean_s0.wav'),
    'clean_s1':          (None, 'data/probe/p4/clean_s1.wav'),
    'clipping_L3_s0':    ('clipping', 'data/probe/p4/clipping_L3_s0.wav'),
    'clipping_L4_s1':    ('clipping', 'data/probe/p4/clipping_L4_s1.wav'),
    'dropout_L3_s0':     ('dropout', 'data/probe/p4/dropout_L3_s0.wav'),
    'dropout_L4_s1':     ('dropout', 'data/probe/p4/dropout_L4_s1.wav'),
    'steady_noise_L3_s0':('steady_noise', 'data/probe/p4/steady_noise_L3_s0.wav'),
    'steady_noise_L4_s1':('steady_noise', 'data/probe/p4/steady_noise_L4_s1.wav'),
    'lowpass_L3_s0':     ('muffled', 'data/probe/p4/lowpass_L3_s0.wav'),
    'lowpass_L4_s1':     ('muffled', 'data/probe/p4/lowpass_L4_s1.wav'),
}

def audit_ming3(audio, timeout=300):
    body = json.dumps({"model": "ming3_diag", "audio": str(Path(audio).resolve()),
                       "options": {"max_tokens": 500, "prompt": AUDIT_PROMPT}}).encode()
    req = urllib.request.Request("http://127.0.0.1:8391/v1/tasks/run", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read()).get("text", "")

def audit_llama(audio, base_url, timeout=300):
    import base64
    with open(audio, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    body = json.dumps({
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": AUDIT_PROMPT},
            {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}}]}],
        "max_tokens": 600, "temperature": 0.0}).encode()
    req = urllib.request.Request(f"{base_url}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]

def audit_vllm(audio, model_name, port=8393, timeout=300):
    import base64
    with open(audio, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    body = json.dumps({
        "model": model_name,
        "messages": [{"role": "user", "content": [
            {"type": "audio_url", "audio_url": {"url": f"data:audio/wav;base64,{b64}"}},
            {"type": "text", "text": AUDIT_PROMPT}]}],
        "max_tokens": 600, "temperature": 0.0}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]

MODES = {
    # name: (fn, args)
    'ming3-tiny': (audit_ming3, ()),
    'lfm3-2b':    (audit_llama, ('http://127.0.0.1:8394',)),
    'lfm25-1.5b': (audit_llama, ('http://127.0.0.1:8395',)),
    'qwen25-3b':  (audit_vllm, ('Qwen2.5-Omni-3B', 8397)),
    'qwen25-7b':  (audit_vllm, ('Qwen2.5-Omni-7B', 8393)),
    'qwen3-30b':  (audit_llama, ('http://127.0.0.1:8396',)),
}

def main():
    mode = sys.argv[1]
    out_dir = Path('data/probe/audit')
    out_dir.mkdir(parents=True, exist_ok=True)
    fn, args = MODES[mode]
    results = {}
    for stem, (gt, path) in SAMPLES.items():
        outfile = out_dir / f"{mode}__{stem}.json"
        if outfile.exists():
            results[stem] = json.loads(outfile.read_text())
            continue
        t0 = time.time()
        try:
            text = fn(path, *args)
            rec = {"stem": stem, "gt": gt, "text": text, "elapsed": round(time.time()-t0,1),
                   "types": sorted(parse_types(text)),
                   "has_time_ref": bool(re.search(r'\d{1,2}:\d{2}', text))}
        except Exception as e:
            rec = {"stem": stem, "gt": gt, "error": str(e)}
        outfile.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
        results[stem] = rec
        status = 'ERR' if 'error' in rec else ('检出' if gt and gt in rec.get('types',[]) else ('虚警' if not gt and rec.get('types') else 'ok'))
        print(f"[{mode}] {stem:22s} {status} ({rec.get('elapsed','?')}s)")
    # 汇总
    det = sum(1 for s,r in results.items() if r['gt'] and r['gt'] in r.get('types',[]))
    deg = sum(1 for r in results.values() if r['gt'])
    fp = sum(1 for r in results.values() if not r['gt'] and r.get('types'))
    clean = sum(1 for r in results.values() if not r['gt'])
    tm = sum(1 for r in results.values() if r.get('has_time_ref'))
    print(f"\n== {mode} 汇总: 检出 {det}/{deg}  虚警 {fp}/{clean}  时间标注 {tm}/{len(results)} ==")

if __name__ == '__main__':
    main()
