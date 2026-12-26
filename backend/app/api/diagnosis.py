"""
AI 听诊模块 API

两段式诊断（M0 验证结论，docs/experiments/m0_probe_report.md）：
  第一段：听检引擎（三选一，用户指定，docs/jev_audit_integration_design.md）
    - ming3：Ming3 开放式听审（无评分指令——评分指令会触发安全模板行为）
    - jev：Jev-Tiny 固定问法二元探针组（P4 校准阈值，scripts/jev_probe_kit.py 唯一真相源）
    - sam：SAM-Audio Judge 恒等口径 4 维评分（1~5 分，复用 MOS 管线懒加载实例；
      2026-12-02 实测与主观 MOS 相关性弱 r≈0.12，仅供同类音频横向对比）
  第二段：
    - ming3 路线：规则解析器提取缺陷类型 × 客观指标确认器压虚警
    - jev 路线：探针阈值判定 → 结构化输出
    - sam 路线：切段逐段打分 → 均值汇总（不做缺陷判定）

只支持上传音频即诊（不对历史任务批处理）：
  POST /api/diagnosis/analyze?engine=ming3|jev|sam    上传单个音频直接听诊（≤50MB）
  GET  /api/diagnosis/standalone/audio/{audio_id}/{filename}  试听

诊断结果不进 final_scores、不作门控（硬边界）。
"""
import asyncio
import json
import logging
import subprocess
import threading
import time
import urllib.request
import urllib.error
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.api.auth import get_current_active_user, get_current_user_optional, require_audio_token, User
from app.core.config import settings

logger = logging.getLogger("audiomos")

router = APIRouter(prefix="/diagnosis", tags=["diagnosis"])

# ── 配置 ──────────────────────────────────────────────
AUDIOCPP = "http://127.0.0.1:8391"
AUDIT_MODEL = "ming3_diag"
JEV_MODEL = "jev_probe"
SAM_MODEL = "sam_audio_judge"
SAM_RELIABILITY_NOTE = ("2026-12-02 与主观 MOS 实测相关性弱（r≈0.12：合成音频虚高、真实录音低估），"
                        "绝对分值不可与主观 MOS 对标，仅建议用于同批同类音频的横向对比。")
DIAG_TIMEOUT = 300
SEGMENT_SEC = 25        # 长音频切段长度（秒）
SEGMENT_THRESHOLD = 30  # 超过该时长才切段

AUDIT_PROMPT = ("请仔细听这段音频，逐条详细描述你听到的所有质量问题（噪声、失真、断续、闷、"
                "响度异常等），每条注明出现的时间位置和严重程度。如果没有问题请明确说'无质量问题'。"
                "不要打分，只描述。")

# ── 解析器与确认器：与 scripts/audit_two_stage.py 保持同步（单一来源原则后续再抽公共库）──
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
             '无质量问题','无明显的','不存在','未发现','听不到','没有明显','清晰干净',
             # 长否定句式（M1 实测补充）：'没有可察觉的X' 需要在关键词匹配前整体剔除
             '没有可察觉的噪声','没有可察觉的失真','没有可察觉的断续','没有可察觉的闷',
             '没有明显噪声','没有明显失真','没有明显断续','无明显噪声','无明显失真','无明显断续',
             '听不出','察觉不到','听不见','没有听到',
             # 2026-12-08 评审修复：'听不/看不/无 + 关键词' 裸连句式漏清洗——
             # '听不到噪声'→'噪声' 假阳性。按 TYPE_MAP 全部关键词生成否定对。
             *sum((['听不到'+k, '听不出'+k, '听不见'+k, '没有'+k, '无'+k]
                   for kws in TYPE_MAP.values() for k in kws), []),
             # 否定词直接接结论词的残余（'无失真问题' 等）
             '无失真问题','无噪声问题','无削波','没有削波','无破音','没有破音',
             # '无/没有 + 明显的 + 关键词' 间接句式（'无明显的噪声'→'噪声' 假阳性）：
             # 按 TYPE_MAP 生成完整否定对，覆盖所有关键词。
             *sum((['无明显的'+k, '没有明显的'+k, '无明显'+k, '没有明显'+k]
                   for kws in TYPE_MAP.values() for k in kws), [])
             ]
# 清洗顺序敏感：必须长词先于其前缀（'听不到噪声' 先于 '听不到'），
# 否则短否定词先吃掉前缀、关键词裸露成假阳性。
NEGATIONS.sort(key=len, reverse=True)


import re as _re

def parse_types(text: str) -> set:
    if not text:
        return set()
    # 整句否定判定：只认定否定短语出现在【文本开头】的收尾句式（如"没有质量问题"、
    # "未发现异常"、"听不到缺陷"），此时整段听审才是否定结论。
    # 此前版本 `(没有|无|未|听不)[^。]{0,30}(问题|异常|缺陷)` 会把「后半段有轻微削波，
    # 但没有其他问题」这类【先陈述缺陷、再补充说明其余无恙】的听审整体判成无缺陷
    # （评审已复现）。修复：否定匹配点之前若还有内容（逗号/分号分隔的前半句），
    # 则只是句尾限定语，不构成整句否定，继续走关键词提取。
    raw = text.strip().replace('\n', ' ')
    m = _re.search(r'(没有|无|未|听不)[的]?(明显|其他|任何|可察觉的?|值得注意的?|大的|严重)?'
                   r'(问题|异常|缺陷|毛病)', raw)
    if (m is not None and len(raw) < 120 and raw.count('。') <= 1
            and not _re.search(r'[，,；;：:]', raw[:m.start()])):
        return set()
    cleaned = text
    for n in NEGATIONS:
        cleaned = cleaned.replace(n, '')
    return {t for t, kws in TYPE_MAP.items() if any(kw in cleaned for kw in kws)}


# ── 无参考确认器（M1 版：基于信号统计，无需干净参考）──────────────
import numpy as np
import soundfile as sf
import librosa


def _ensure_decodable(audio_path: str) -> str:
    """2026-12-08 评审修复（P1-2）：m4a 等容器 libsndfile 1.2.0 不支持（sf.info 必抛
    LibsndfileError → 上传即 502）。上传保存后统一检查：sf 打不开的非 wav 文件用
    ffmpeg 转 16k mono wav（解码失败会在源头 400，而不是引擎跑一半才炸）。
    返回后续各引擎应使用的路径（可能是转码产物）。
    """
    p = Path(audio_path)
    if p.suffix.lower() == '.wav':
        try:
            sf.info(str(p))
            return audio_path
        except Exception:
            pass  # 损坏 wav 也走 ffmpeg 抢救一次
    else:
        try:
            sf.info(str(p))
            return audio_path  # 本环境 libsndfile 能直读（如新版支持 mp4）
        except Exception:
            pass
    out = p.with_suffix('.dec.wav')
    proc = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(p),
         "-ac", "1", "-ar", "16000", str(out)],
        capture_output=True, timeout=120)
    if proc.returncode != 0 or not out.exists():
        raise HTTPException(400, f"音频解码失败（ffmpeg）：{proc.stderr.decode(errors='ignore')[:200]}")
    return str(out)


def _load(wav):
    a, sr = sf.read(wav)
    if a.ndim > 1:
        a = a.mean(axis=1)
    return a.astype(np.float64), sr


def _split_if_long(audio_path: str) -> list:
    """长音频切成 ~SEGMENT_SEC 秒的段（wav 直接切，mp3 等经 librosa 解码）。
    返回 [(segment_path, offset_sec)]；短音频返回 [(原路径, 0)]。
    段文件落在原文件同目录，命名 {uid}_seg{n}_{name}，可重复调用幂等。"""
    p = Path(audio_path)
    suffix = p.suffix.lower()
    if suffix == '.wav':
        info = sf.info(str(p))
        dur, sr = info.duration, info.samplerate
        load = lambda: sf.read(str(p), dtype='float64')
    else:
        a, sr = librosa.load(str(p), sr=None, mono=True)
        dur = len(a) / sr
        load = lambda: (a, sr)
    if dur <= SEGMENT_THRESHOLD:
        return [(audio_path, 0.0)]
    a, sr = load()
    if a.ndim > 1:
        a = a.mean(axis=1)
    a = a.astype(np.float64)
    seg_len = int(sr * SEGMENT_SEC)
    out = []
    for i, start in enumerate(range(0, len(a), seg_len)):
        seg = a[start:start+seg_len]
        if len(seg) < sr and out:
            # 2026-11-21 评审修复：注释写"尾段并入前段"，原实现却是 break 直接丢弃
            # （最多丢近 1s 音频，爆音/静音缺口恰好在听诊职责内）。现真正并入前段。
            prev_path, prev_off = out[-1]
            prev = sf.read(str(Path(prev_path)), dtype='float64')[0]
            merged = np.concatenate([prev, seg])
            sf.write(str(prev_path), merged, sr)
            continue
        ext = '.wav' if suffix == '.wav' else '.wav'
        seg_path = p.parent / f"{p.stem}_seg{i+1}{ext}"
        sf.write(str(seg_path), seg, sr)
        out.append((str(seg_path), round(start / sr, 1)))
    return out


def _spectral_flatness(a, sr, lo=300, hi=3400):
    """语音带谱平坦度：噪声越强越接近 1"""
    from numpy.fft import rfft, rfftfreq
    freqs = rfftfreq(len(a), 1/sr)
    sp = np.abs(rfft(a))**2 + 1e-12
    m = (freqs >= lo) & (freqs <= hi)
    band = sp[m]
    return float(np.exp(np.log(band).mean()) / band.mean())


def _flat_top_density(a):
    ad = np.abs(a); peak = ad.max()
    return float((ad > peak*0.995).mean()) if peak > 1e-4 else 0.0


def _hf_energy_share(a, sr, cutoff=3400):
    from numpy.fft import rfft, rfftfreq
    freqs = rfftfreq(len(a), 1/sr)
    sp = np.abs(rfft(a))**2
    return float(sp[freqs >= cutoff].sum() / (sp.sum() + 1e-12))


def _silence_gap_density(a, sr):
    """有声段中突然静音的窗占比（丢包特征）"""
    win = max(1, int(sr*0.005)); n = len(a)//win
    if n < 10:
        return 0.0
    rms = np.sqrt((a[:n*win].reshape(n, win)**2).mean(axis=1))
    voiced = rms > np.percentile(rms, 60)
    if not voiced.any():
        return 0.0
    global_rms = float(rms[voiced].mean())
    return float((rms[voiced] < 0.05*global_rms).mean())


# 门限（M0 校准的无参考版本；M1 试运行期持续校准）
CONFIRM_REFLESS = {
    'steady_noise':   (lambda a, sr: _spectral_flatness(a, sr) > 0.15, '语音带谱平坦度>0.15'),
    'clipping':       (lambda a, sr: _flat_top_density(a) > 0.0005, '平顶密度>0.05%'),
    'muffled':        (lambda a, sr: _hf_energy_share(a, sr) < 0.02, '高频能量占比<2%'),
    'dropout':        (lambda a, sr: _silence_gap_density(a, sr) > 0.01, '有声静音缺口>1%'),
    # codec/metallic/echo/level 类：无可靠无参考指标，保持 unconfirmed（报告中标注）
}

DISCLAIMER = "AI 诊断仅供辅助定位，不作为评分依据"


# ── 听审调用 ──────────────────────────────────────────
# 2026-12-08 评审修复（P2）：听诊绕过任务队列，多个并发请求会同时起
# 7 个探针线程打爆 audiocpp。全局信号量把同时在线的听诊推理数压到
# 引擎可承受范围（audiocpp 单模型并发容量按 2 保守取值，可配置覆盖）。
_DIAG_CONCURRENCY = int(__import__('os').environ.get("AUDIOMOS_DIAG_CONCURRENCY", "2"))
_diag_semaphore = threading.Semaphore(_DIAG_CONCURRENCY)


def _run_audit(audio_path: str) -> str:
    body = json.dumps({
        "model": AUDIT_MODEL,
        "audio": str(Path(audio_path).resolve()),
        "options": {"max_tokens": 500, "prompt": AUDIT_PROMPT},
    }).encode()
    req = urllib.request.Request(f"{AUDIOCPP}/v1/tasks/run", data=body,
                                 headers={"Content-Type": "application/json"})
    with _diag_semaphore, urllib.request.urlopen(req, timeout=DIAG_TIMEOUT) as r:
        return json.loads(r.read()).get("text", "")


# ── Jev 探针引擎（docs/jev_audit_integration_design.md §3/§4.1）──────────
# 问法与阈值唯一真相源：scripts/jev_probe_kit.py（改动须重跑 P4 校准）
import sys as _sys
from concurrent.futures import ThreadPoolExecutor as _TPE
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT / "scripts") not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT / "scripts"))
from jev_probe_kit import CALIBRATED_ON, META_PROBES, DEFECT_PROBES, UNCOVERED_AXES  # noqa: E402


def _run_jev_probe(audio_path: str, probe_spec: dict) -> dict:
    """单个探针请求。返回 {value, hit}；失败抛异常由上层聚合为 degraded。"""
    opts = {"decision_type": probe_spec["decision_type"],
            "question_id": probe_spec["question"].split()[0][:12]}
    if probe_spec["decision_type"] == "choice":
        opts["criteria"] = probe_spec["criteria"]
    body = json.dumps({
        "model": JEV_MODEL,
        "audio": str(Path(audio_path).resolve()),
        "text": probe_spec["question"],
        "options": opts,
    }).encode()
    req = urllib.request.Request(f"{AUDIOCPP}/v1/tasks/run", data=body,
                                 headers={"Content-Type": "application/json"})
    with _diag_semaphore, urllib.request.urlopen(req, timeout=DIAG_TIMEOUT) as r:
        resp = json.loads(r.read())
    # custom_schema_output 可能内嵌在 text 里或作为顶层字段（不同 server 版本形态）
    payload = None
    for line in resp.get("text", "").splitlines():
        if line.startswith("custom_schema_output="):
            payload = json.loads(line[len("custom_schema_output="):])
            break
    if payload is None:
        payload = resp.get("custom_schema_output")
    if not payload:
        raise RuntimeError("无法解析探针输出")
    answers = payload["data"]["answers"]
    ans = answers[list(answers)[0]]
    if probe_spec["decision_type"] == "noul":
        val = float(ans["noul"])
        th = probe_spec["threshold"]
        return {"value": val, "hit": (th is not None and val >= th)}
    return {"value": ans["choice"], "hit": None}


def _probe_one(audio_path: str) -> dict:
    """Jev 引擎核心：全探针组并发 → 设计文档 §4.1 输出格式。"""
    probes = {**DEFECT_PROBES, **META_PROBES}
    results, errors = {}, {}
    with _TPE(max_workers=len(probes)) as ex:
        futs = {ex.submit(_run_jev_probe, audio_path, spec): pid
                for pid, spec in probes.items()}
        for fut in futs:
            pid = futs[fut]
            try:
                results[pid] = fut.result()
            except Exception as e:
                errors[pid] = f"{type(e).__name__}: {str(e)[:150]}"
    if not results and errors:
        # 全部探针失败 → 引擎不可用（区别于部分降级）
        first = next(iter(errors.values()))
        raise RuntimeError(f"Jev 引擎不可用：{first}")
    out = {
        "probes": {pid: {"label": probes[pid]["label"],
                         "value": results[pid]["value"],
                         "hit": results[pid]["hit"],
                         **({"threshold": probes[pid]["threshold"]}
                            if probes[pid].get("threshold") is not None else {})}
                   for pid in results},
        "uncovered_by_probes": UNCOVERED_AXES,
        "calibrated_on": CALIBRATED_ON,
    }
    if errors:
        out["degraded"] = f"{len(errors)}/{len(probes)} 探针失败"
        out["probe_errors"] = errors
    return out


# ── SAM-Judge 评分引擎（复用 MOS 管线懒加载实例，不重复占 6GB）──────────
# 2026-12-08 评审修复（P2）：SAM 实例与 MOS 任务共享，但推理无锁——听诊与
# 评分任务并发调用 model(...) 会竞争同一份 GPU 张量。此模块级锁在听诊侧
# 串行化推理（MOS 任务侧经同一 mos_compute executor 提交，天然串行）。
_sam_infer_lock = threading.Lock()


def _score_one_sam(audio_path: str) -> dict:
    """单文件 SAM-Judge 恒等口径评分。

    复用 mos_compute._ensure_sam_judge() 单例：与 MOS 任务共享同一实例与
    GPU「最闲卡」选择；闲时释放由既有 GPUIdleReleaser 统一管理（sam_judge
    在 self.models 字典中，unload_all_models 会一并卸载）。调用前打活动
    标记，防止评分期间（构造 ~14s + 推理）被闲时线程卸载。
    抛异常由上层转 502。
    """
    from app.api import mos as _mos_api
    from app.core.gpu_idle_releaser import mark_gpu_activity
    mark_gpu_activity()
    mc = _mos_api.mos_compute
    mc.ensure_models_loaded()          # 幂等；多卡场景保证落同一张最闲卡
    model = mc._ensure_sam_judge()     # 专用锁串行化重复构造
    with _sam_infer_lock:
        res = model.get_mos([audio_path])
    mark_gpu_activity()
    return {k: (res[k][0] if res.get(k) else 0.0) for k in
            ("judge_overall", "judge_recall", "judge_precision", "judge_faithfulness")}


def _score_sam(audio_path: str) -> dict:
    """SAM 引擎核心：长音频切段逐段打分（每段 ~10s 保证 codec 窗口），整体取均值。"""
    from app.core.gpu_idle_releaser import mark_gpu_activity
    mark_gpu_activity()
    segments = _split_if_long(audio_path)
    seg_scores = []
    for seg_path, offset in segments:
        scores = _score_one_sam(seg_path)
        # 逐段跑（BATCH_SIZE 由模型内部控制）；时间戳取整段起点
        seg_scores.append({
            "segment": Path(seg_path).name,
            "offset_sec": offset,
            "duration_sec": round(sf.info(seg_path).duration, 1),
            **scores,
        })
    keys = ("judge_overall", "judge_recall", "judge_precision", "judge_faithfulness")
    overall = {}
    for k in keys:
        vals = [s[k] for s in seg_scores]
        overall[k] = round(sum(vals) / len(vals), 3) if vals else 0.0
        overall[k + "_min"] = round(min(vals), 3) if vals else 0.0
        overall[k + "_max"] = round(max(vals), 3) if vals else 0.0
    mark_gpu_activity()
    return {"segments_scores": seg_scores, "overall": overall}


# ── 上传即诊断（独立音频，不依赖任务）─────────────────
import uuid

DIAG_UPLOAD_DIR = Path(settings.paths.upload_dir) / "_diag_standalone"
# 2026-12-08 评审修复（P2）：上传与切分段此前永不清理（已累积 36MB/13 文件）。
# 每次新上传触发一次目录清扫，删除 mtime 早于保留窗的 {uid}_* 文件
# （转码产物、切段、原始上传一并覆盖，同 uid 前缀天然成组）。
_DIAG_RETAIN_HOURS = 24


def _sweep_diag_uploads() -> None:
    try:
        cutoff = time.time() - _DIAG_RETAIN_HOURS * 3600
        for p in DIAG_UPLOAD_DIR.glob("*"):
            try:
                if p.is_file() and p.stat().st_mtime < cutoff:
                    p.unlink()
            except OSError:
                pass
    except Exception:
        logger.debug("[AI听诊] 上传目录清扫失败", exc_info=True)


async def _diagnose_one(audio_path: str) -> dict:
    """单文件诊断核心：听审 → 解析 → 确认 → 物理兜底。"""
    loop = asyncio.get_event_loop()
    text = await loop.run_in_executor(None, _run_audit, audio_path)
    types = parse_types(text)
    a, sr = await loop.run_in_executor(None, _load, audio_path)
    defects, unconfirmed = [], []
    for t in sorted(types):
        entry = {"type": t}
        confirm = CONFIRM_REFLESS.get(t)
        fn = confirm[0] if confirm else None
        if fn:
            try:
                ok = await loop.run_in_executor(None, fn, a, sr)
                entry.update(metric_confirmed=bool(ok), metric_desc=confirm[1])
            except Exception:
                entry.update(metric_confirmed=None, metric_desc=confirm[1] + "（计算失败）")
            if entry.get("metric_confirmed") is True:
                defects.append(entry)
            elif entry.get("metric_confirmed") is not False:
                unconfirmed.append(entry)
        else:
            entry.update(metric_confirmed=None, metric_desc="暂无无参考确认器")
            unconfirmed.append(entry)
    clean_llm = ("无质量问题" in text) and not types
    suspect_physical = False
    if clean_llm:
        if _spectral_flatness(a, sr) > 0.15 or _silence_gap_density(a, sr) > 0.01:
            suspect_physical = True
    # 风险分级：high=已核实缺陷 / mid=未确认缺陷或物理可疑 / low=干净
    if defects:
        risk = "high"
    elif unconfirmed or suspect_physical:
        risk = "mid"
    else:
        risk = "low"
    return {
        "audit_text": text,
        "clean_signal": clean_llm and not suspect_physical,
        "suspect_physical": suspect_physical,
        "risk_level": risk,
        "defects": defects, "unconfirmed": unconfirmed,
    }


@router.post("/analyze")
async def analyze_audio(
    file: UploadFile = File(...),
    engine: str = "ming3",
    current_user: Annotated[User, Depends(get_current_active_user)] = None,
):
    """上传单个音频直接听诊（不入任务体系）。大小限 50MB。

    engine: ming3（默认，自由听审+指标确认） | jev（固定问法探针+元信息）
            | sam（SAM-Judge 4 维评分，仅供同类音频横向对比）
    """
    if not current_user:
        raise HTTPException(401, "未登录")
    if engine not in ("ming3", "jev", "sam"):
        raise HTTPException(400, f"未知听检引擎: {engine}（可选 ming3 / jev / sam）")
    # 2026-12-08 评审修复（P1-1）：原实现先 file.read() 全量进内存再校验 50MB，
    # 超大上传可直接 OOM 打死单 worker。改为流式落盘 + 边写边校验。
    MAX_BYTES = 50 * 1024 * 1024
    name = Path(file.filename or "audio.wav").name
    if '/' in name or '\\' in name:
        raise HTTPException(400, "非法文件名")
    # 2026-11-21 评审修复（P0-3）：原实现不校验扩展名，可上传 .html 后经
    # 试听端点以 text/html 同源回放，窃取 localStorage.token（实测）。
    # 现仅允许音频扩展名。
    if Path(name).suffix.lower() not in ('.wav', '.mp3', '.flac', '.ogg', '.m4a'):
        raise HTTPException(400, "仅支持音频文件（wav/mp3/flac/ogg/m4a）")
    DIAG_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    uid = uuid.uuid4().hex[:8]
    save_path = DIAG_UPLOAD_DIR / f"{uid}_{name}"
    # 顺带清扫过期上传（>24h），防止 _diag_standalone 无限累积
    asyncio.get_event_loop().run_in_executor(None, _sweep_diag_uploads)
    total = 0
    try:
        with open(save_path, "wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_BYTES:
                    raise HTTPException(400, "文件超过 50MB 限制")
                out.write(chunk)
    except HTTPException:
        save_path.unlink(missing_ok=True)
        raise
    except Exception:
        save_path.unlink(missing_ok=True)
        logger.warning(f"[AI听诊] 上传保存失败 {name}", exc_info=True)
        raise HTTPException(400, "上传失败")

    # 2026-12-08 评审修复（P1-2）：m4a 等容器本机 libsndfile 读不了，
    # 统一在此转码为可解码 wav（失败 400），后续三条引擎路线共用其产物。
    try:
        loop = asyncio.get_event_loop()
        work_path = await loop.run_in_executor(None, _ensure_decodable, str(save_path))
    except HTTPException:
        save_path.unlink(missing_ok=True)
        raise
    except Exception as e:
        save_path.unlink(missing_ok=True)
        logger.warning(f"[AI听诊] 音频预检失败 {name}: {e}")
        raise HTTPException(400, f"音频预检失败：{e}")

    # ── SAM 引擎路线：切段逐段打分（复用上传保存的文件，段文件落同目录）──
    if engine == "sam":
        try:
            loop = asyncio.get_event_loop()
            core = await loop.run_in_executor(None, _score_sam, work_path)
        except Exception as e:
            logger.warning(f"[AI听诊][sam] {name} 失败: {e}")
            raise HTTPException(502, f"SAM-Judge 听检服务不可用或失败：{e}")
        return {
            "audio": name,
            "audio_id": uid,
            "engine": "sam",
            **core,
            "model": SAM_MODEL,
            "reliability_note": SAM_RELIABILITY_NOTE,
            "disclaimer": ("SAM-Judge 为无参考整体评分（1~5 分），不指出缺陷类型或位置。"
                           + SAM_RELIABILITY_NOTE),
        }

    # ── Jev 引擎路线：整段跑探针（探针无长音频切段的上下文连贯需求，且省时）──
    if engine == "jev":
        try:
            loop = asyncio.get_event_loop()
            core = await loop.run_in_executor(None, _probe_one, work_path)
        except Exception as e:
            logger.warning(f"[AI听诊][jev] {name} 失败: {e}")
            raise HTTPException(502, f"Jev 听检服务不可用或失败：{e}")
        return {
            "audio": name,
            "audio_id": uid,
            "engine": "jev",
            **core,
            "model": JEV_MODEL, "calibrated_on": core.get("calibrated_on"),
            "disclaimer": ("快速筛查结果，单项「疑似存在」不等于确诊；疑似项建议用深度听审二次确认。"
                           "探针不覆盖闷音（高频缺失），请参考评分指标中的高频能量比。"),
        }

    # ── Ming3 引擎路线（既有两段式，长音频切段）──
    try:
        loop = asyncio.get_event_loop()
        segments = await loop.run_in_executor(None, _split_if_long, work_path)
        seg_results = []
        for seg_path, offset in segments:
            try:
                core = await _diagnose_one(seg_path)
            except Exception as e:
                logger.warning(f"[AI听诊] {name} 段 {seg_path} 失败: {e}")
                core = {"audit_text": f"该段听诊失败：{e}", "clean_signal": False,
                        "suspect_physical": False, "risk_level": "mid",
                        "defects": [], "unconfirmed": []}
            seg_file = Path(seg_path).name
            seg_results.append({
                "segment": seg_file,
                # 段文件名 = {uid}_{原name去掉后缀}_segN.wav；试听 URL 拆成 audio_id + filename
                "play_audio_id": uid,
                "play_filename": seg_file[len(uid)+1:],
                "offset_sec": offset,
                "duration_sec": round(sf.info(seg_path).duration, 1),
                **core,
            })
    except Exception as e:
        logger.warning(f"[AI听诊] 上传分析失败 {name}: {e}")
        raise HTTPException(502, f"听诊服务不可用或失败：{e}")
    # 2026-12-08 评审修复（P1-3）：所有分段全部失败时应 502——引擎宕机被展示成
    # 「可疑音频(mid)」是错误的可用性语义。部分失败仍 200 + 段级降级标注。
    n_failed = sum(1 for s in seg_results if s["audit_text"].startswith("该段听诊失败"))
    if seg_results and n_failed == len(seg_results):
        first_err = seg_results[0]["audit_text"]
        raise HTTPException(502, f"听诊引擎不可用（{len(seg_results)} 段全部失败）：{first_err[:200]}")
    for s in seg_results:
        if "play_filename" not in s:
            s["play_audio_id"] = uid
            s["play_filename"] = s["segment"][len(uid)+1:]
    # 风险排序（high→mid→low）与高风险时间区间（供快速定位）
    rank = {"high": 0, "mid": 1, "low": 2}
    order = sorted(range(len(seg_results)), key=lambda i: rank.get(seg_results[i].get("risk_level"), 1))
    hotspots = [
        {"offset_sec": s["offset_sec"], "duration_sec": s["duration_sec"],
         "types": [d["type"] for d in s["defects"]]}
        for s in seg_results if s.get("risk_level") == "high"
    ]
    # 汇总：任一段有缺陷/可疑即整体非 clean
    any_defect = any(s["defects"] for s in seg_results)
    any_suspect = any(s["suspect_physical"] for s in seg_results)
    return {
        "audio": name,
        "audio_id": uid,
        "engine": "ming3",
        "segments": seg_results,
        "segment_order": order,
        "hotspots": hotspots,
        "audit_text": seg_results[0]["audit_text"] if len(seg_results) == 1 else None,
        "clean_signal": (not any_defect and not any_suspect
                         and all(s["clean_signal"] for s in seg_results)),
        "suspect_physical": any_suspect,
        "defects": [d for s in seg_results for d in s["defects"]],
        "unconfirmed": [d for s in seg_results for d in s["unconfirmed"]],
        "model": AUDIT_MODEL, "prompt_ver": "audit-v1",
        "disclaimer": DISCLAIMER,
    }


@router.get("/standalone/audio/{audio_id}/{filename}")
async def standalone_audio(
    audio_id: str,
    filename: str,
    current_user: User = Depends(require_audio_token),
):
    """上传分析后的音频试听。"""
    if '..' in audio_id or '/' in audio_id or '\\' in audio_id:
        raise HTTPException(400, "非法参数")
    if '..' in filename or '/' in filename or '\\' in filename:
        raise HTTPException(400, "非法文件名")
    p = (DIAG_UPLOAD_DIR / f"{audio_id}_{filename}").resolve()
    if not p.exists() or not p.is_relative_to(DIAG_UPLOAD_DIR.resolve()):
        raise HTTPException(404, "文件不存在")
    # 2026-11-21 评审修复（P0-3）：固定音频 content-type、禁止嗅探、
    # attachment 防止任何 HTML 内容被浏览器解析执行。
    # 2026-11-21 追加：HTTP 头仅允许 latin-1，中文文件名须用 RFC 5987
    # filename* 编码传输，否则 FileResponse 初始化直接 UnicodeEncodeError 500
    # （试听无声音的根因）。
    ext_media = {'.wav': 'audio/wav', '.mp3': 'audio/mpeg', '.flac': 'audio/flac',
                 '.ogg': 'audio/ogg', '.m4a': 'audio/mp4'}
    media = ext_media.get(p.suffix.lower(), 'application/octet-stream')
    from urllib.parse import quote as _quote
    return FileResponse(p, media_type=media,
                        headers={"X-Content-Type-Options": "nosniff",
                                 "Content-Disposition": f"attachment; filename*=UTF-8''{_quote(p.name)}"})
