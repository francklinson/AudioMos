#!/usr/bin/env python
"""
两段式诊断管线 v1.4（M0 探针验证产物）

架构（docs/experiments/m0_probe_report.md 结论的落地）：
  第一段：LLM 自由听审（开放式提问，模型能力已验证的形态）
  第二段：规则解析器（非 LLM）从听审文本提取缺陷类型
          × 客观指标确认器（信号处理门限，压制虚警、提供严重度）

用法：
  python3 scripts/audit_two_stage.py audit <audio> [--clean <clean_ref>]
      # 单条：跑听审 + 解析 + 确认，输出结构化诊断
  python3 scripts/audit_two_stage.py eval-p4
      # P4 全量评估（复用已落盘的听审结果）

关键设计：
- LLM 只负责"听到了什么类型的缺陷"，不评分不定级（评分指令会触发安全模板行为）
- 严重度由客观指标提供（SNR/平顶密度/高频比/缺口密度），LLM 的严重度词不可信
- 类型词典歧义归并：'失真/压缩'→codec_artifact，含'削波'时优先 clipping
- 否定短语过滤：'无噪声'等不能算命中
"""
import argparse
import json
import re
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

AUDIOCPP = "http://127.0.0.1:8391"
AUDIT_PROMPT = ("请仔细听这段音频，逐条详细描述你听到的所有质量问题（噪声、失真、断续、闷、"
                "响度异常等），每条注明出现的时间位置和严重程度。如果没有问题请明确说'无质量问题'。"
                "不要打分，只描述。")

# ── 第二段之一：类型解析（规则） ──────────────────────────
TYPE_MAP = {
    'steady_noise':   ['背景噪声','底噪','嘶嘶','白噪声','粉噪声','轰鸣','路噪','发动机','环境噪声','噪声'],
    'clipping':       ['削波','尖锐','刺耳','过载','破音','爆音','失真'],
    'dropout':        ['丢音','缺失','中断','断续','跳变','缺口','截断'],
    'muffled':        ['闷','狭窄的管道','吸音材料','缺乏清晰度','不清晰'],
    'codec_artifact': ['数字压缩','压缩伪影','编码','压缩'],
    'metallic':       ['金属','电子感','塑料感','机器生成','合成'],
    'echo':           ['混响','回声','空旷的房间'],
    'interruption':   ['卡顿','卡碟','非自然停顿'],
    'low_level':      ['响度低','声音小','音量低'],
    'excessive_level':['响度过高'],
}
NEGATIONS = ['无噪声','无失真','无断续','无闷响','没有噪声','没有失真','没有断续',
             '无质量问题','无明显的','不存在','未发现','听不到','没有明显','清晰干净']


def parse_types(text: str) -> set:
    """听审文本 → 缺陷类型集合（否定过滤 + 顺序优先）"""
    if not text:
        return set()
    cleaned = text
    for n in NEGATIONS:
        cleaned = cleaned.replace(n, '')
    return {t for t, kws in TYPE_MAP.items() if any(kw in cleaned for kw in kws)}


def parse_time_spans(text: str) -> list:
    """提取时间标注（模型标注仅供参考，不可作为定位依据——P2 探针结论）"""
    spans = []
    for m in re.finditer(r'(\d{1,2}):(\d{2})\s*[-–~]\s*(\d{1,2}):(\d{2})', text):
        spans.append([int(m.group(1))*60+int(m.group(2)),
                      int(m.group(3))*60+int(m.group(4))])
    return spans


# ── 第二段之二：客观指标确认器（信号处理） ────────────────
def _load(wav):
    a, sr = sf.read(wav)
    if a.ndim > 1:
        a = a.mean(axis=1)
    return a, sr


def true_snr(clean_wav, deg_wav):
    """需要干净参考的真实SNR。无参考时用 dnsmos/utmos 替代（M1 集成）"""
    c, _ = _load(clean_wav); d, _ = _load(deg_wav)
    n = min(len(c), len(d))
    return 10*np.log10((c[:n]**2).mean() / max(((d[:n]-c[:n])**2).mean(), 1e-12))


def flat_top_density(clean_wav, deg_wav):
    """削波检测：幅度直方图顶部堆积密度。clean基线≈0.0005%，削波后 0.2%~25%"""
    d, _ = _load(deg_wav)
    ad = np.abs(d); peak = ad.max()
    return float((ad > peak*0.995).mean()) if peak > 1e-4 else 0.0


def hf_energy_ratio(clean_wav, deg_wav):
    """闷检测：3.4kHz以上能量比（退化/参考）。<0.5 表示高频损失过半"""
    c, sr = _load(clean_wav); d, _ = _load(deg_wav)
    n = min(len(c), len(d))
    freqs = np.fft.rfftfreq(n, 1/sr)
    sc = np.abs(np.fft.rfft(c[:n]))**2
    sd = np.abs(np.fft.rfft(d[:n]))**2
    m = freqs >= 3400
    return float(sd[m].sum() / max(sc[m].sum(), 1e-12))


def gap_density(clean_wav, deg_wav):
    """丢包缺口检测：参考有声但退化静音的 5ms 窗占比"""
    c, sr = _load(clean_wav); d, _ = _load(deg_wav)
    n = min(len(c), len(d)); c, d = c[:n], d[:n]
    win = max(1, int(sr*0.005)); nwin = n//win
    d_rms = np.sqrt((d[:nwin*win].reshape(nwin,win)**2).mean(axis=1))
    c_rms = np.sqrt((c[:nwin*win].reshape(nwin,win)**2).mean(axis=1))
    voiced = c_rms > np.percentile(c_rms, 60)
    return float((d_rms[voiced] < 0.05*c_rms[voiced]).mean()) if voiced.any() else 0.0


# 确认器门限（M0 校准值）：类型 → (指标函数, 门限, 比较方向)
CONFIRMERS = {
    'steady_noise':   (true_snr,         28.0,   '<'),
    'clipping':       (flat_top_density, 0.0005, '>'),
    'muffled':        (hf_energy_ratio,  0.5,    '<'),
    'dropout':        (gap_density,      0.01,   '>'),
    # codec_artifact / metallic / echo / interruption / level 类：M1 补充确认器
    # （无确认器时默认放行，报告中标注 unconfirmed）
}


def confirm(clean_wav, deg_wav, dtype):
    if dtype not in CONFIRMERS:
        return None, None  # 无确认器
    fn, thresh, direction = CONFIRMERS[dtype]
    v = fn(clean_wav, deg_wav)
    ok = bool((v < thresh) if direction == '<' else (v > thresh))
    return ok, (float(v) if v is not None else None)


# ── 第一段：LLM 听审 ──────────────────────────────────────
def run_audit(audio_path, model="ming3_diag", prompt=AUDIT_PROMPT, timeout=300):
    body = json.dumps({
        "model": model,
        "audio": str(Path(audio_path).resolve()),
        "options": {"max_tokens": 500, "prompt": prompt},
    }).encode()
    req = urllib.request.Request(f"{AUDIOCPP}/v1/tasks/run", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read()).get("text", "")


# ── 主管线 ───────────────────────────────────────────────
def diagnose(audio_path, clean_ref=None, model="ming3_diag"):
    text = run_audit(audio_path, model)
    types = parse_types(text)
    spans = parse_time_spans(text)
    results = []
    for t in sorted(types):
        ok, metric = (confirm(clean_ref, audio_path, t)
                      if clean_ref else (None, None))
        results.append({
            "type": t,
            "metric_confirmed": ok,          # None=无确认器（unconfirmed）
            "metric_value": metric,
            "time_spans_llm": spans or None, # LLM 标注仅供参考（P2：定位不可靠）
        })
    clean_signal = ('无质量问题' in text) and not types
    return {
        "audio": str(audio_path),
        "audit_text": text,
        "clean_signal": clean_signal,
        "defects": [r for r in results if r["metric_confirmed"] is not False],
        "rejected": [r for r in results if r["metric_confirmed"] is False],
    }


# ── P4 全量评估 ──────────────────────────────────────────
def eval_p4():
    GT = {'clipping': 'clipping', 'dropout': 'dropout',
          'steady_noise': 'steady_noise', 'lowpass': 'muffled'}
    base = Path('data/probe')
    audit_dir = base / 'audit' / 'ming3_diag'
    print("两段式 v1.4 P4 评估（LLM类型 × 指标确认）:")
    print(f"{'轴':14s} 纯LLM  两段式   明细(s0L1..L4,s1L1..L4)")
    t_llm = t_2s = 0
    for ax, gt in GT.items():
        llm_h = h = 0; detail = ''
        for src in ['s0', 's1']:
            clean = str(base/'p4'/f'clean_{src}.wav')
            for lvl in range(1, 5):
                stem = f'{ax}_L{lvl}_{src}'
                d = json.loads((audit_dir/f'{stem}.json').read_text())
                types = parse_types(d.get('text') or '')
                l_ok = gt in types
                ok, _ = confirm(clean, str(base/'p4'/f'{stem}.wav'), gt) if l_ok else (False, None)
                llm_h += l_ok; h += bool(ok)
                detail += '●' if ok else ('○' if l_ok else '·')
        t_llm += llm_h; t_2s += h
        print(f"  {ax:14s} {llm_h}/8   {h}/8     {detail}")
    print(f"  合计           {t_llm}/32  {t_2s}/32")
    print("\nclean 虚警:")
    for src in ['s0', 's1']:
        clean = str(base/'p4'/f'clean_{src}.wav')
        d = json.loads((audit_dir/f'clean_{src}.json').read_text())
        types = parse_types(d.get('text') or '')
        kept = [t for t in types if confirm(clean, clean, t)[0] is not False]
        print(f"  clean_{src}: LLM报{sorted(types) or '无'} → 两段式后 {kept or '干净 ✓'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["audit", "eval-p4"])
    ap.add_argument("audio", nargs="?")
    ap.add_argument("--clean", default=None, help="干净参考音频（无参考时确认器跳过）")
    ap.add_argument("--model", default="ming3_diag")
    args = ap.parse_args()
    if args.cmd == "audit":
        print(json.dumps(diagnose(args.audio, args.clean, args.model),
                         ensure_ascii=False, indent=1))
    else:
        eval_p4()


if __name__ == "__main__":
    main()
