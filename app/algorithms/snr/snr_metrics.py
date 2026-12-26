"""
SNR 成分分析指标（noise_floor_snr / vocals_resid_snr / residual_attribution）

设计文档：docs/snr_scoring_deploy_plan_v2.md（2026-12-11）
与现有无参考指标（DNSMOS/NISQA/Scoreq/UTMOS 等）不同，本模块不在 self.models
里持有任何模型——三个指标全部复用 8391 audio.cpp 推理服务：

  noise_floor_snr      firered_vad 划语音/非语音帧 → 能量百分位统计（纯信号处理）
  vocals_resid_snr     htdemucs(默认)/bs_roformer 分离残差法，stem 逐样本对齐
  residual_attribution CED(AudioSet 527类) 对残差轨道做成分鉴定

关键口径（勿改，改前先看设计文档 §3.4 / §7）：
  - 失败哨兵一律 None（不是 0.0）：0 dB 是 SNR 的合法实测值，负值更是嘈杂环境
    常态，进平台的 v != 0.0 剔除通道会把真值误判为计算失败；
  - 三键永不进 final_scores 加权（compute_final_scores 不收集这些键）；
  - residual_attribution 强制随 vocals_resid_snr 同键出现（不存在只有分数没有
    归因的展示形态——防止"重叠人声被误读为音乐污染"的解读事故）。

8391 协议硬约束（2026-12-11 实测）：
  - vad 只收 16kHz 单声道（44.1k 直接 500）；
  - sep 只收 44.1kHz（16k 报 prepare() sample rate mismatch）；
  - sep 响应 named_audio_outputs[].audio 为 base64 WAV，stem 与输入逐样本等长。
"""
import base64
import io
import json
import logging
import os
import tempfile
import threading
import time
import urllib.error
import urllib.request
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger("audiomos")

# ── 配置（环境变量可覆盖，默认与设计文档 §5 选型一致）──────────────────
AUDIOCPP_BASE = os.environ.get("AUDIOCPP_BASE", "http://127.0.0.1:8391")
SNR_VAD_MODEL = os.environ.get("SNR_VAD_MODEL", "firered_vad")
SNR_SEP_BACKEND = os.environ.get("SNR_SEP_BACKEND", "htdemucs")   # 商用切换 bs_roformer
SNR_CLS_MODEL = os.environ.get("SNR_CLS_MODEL", "ced")
SNR_TIMEOUT = int(os.environ.get("SNR_TIMEOUT", "300"))
# 8391 并发护栏：与听诊 _diag_semaphore 同容量（2），各自独立限流（设计文档 O2）
SNR_MAX_CONCURRENCY = int(os.environ.get("SNR_MAX_CONCURRENCY", "2"))
LONG_AUDIO_WARN_SEC = 600   # >10 分钟文件打 warn（实测 0.3s/10s，预期不触发）

# 帧化参数（16kHz）
_FRAME = 512     # 32ms
_HOP = 256       # 16ms
_EPS = 1e-12

# 最少帧数门槛：低于此不硬算（信息量不足）
_MIN_SPEECH_FRAMES = 10
_MIN_NONSPEECH_FRAMES = 10
_MIN_RESID_FRAMES = 30      # 残差统计最少约 0.5s
# 语音占比过高时非语音帧多为拼接缝/短语间隙而非真实停顿，噪底估计不可信
_MAX_SPEECH_RATIO = 0.95
# 非语音帧累计时长下限：过短（拼接缝级别）测不出稳态底噪
_MIN_NONSPEECH_SEC = 1.0

# AudioSet 标签 → 中文粗类（设计文档 §2.3；报告展示用，不引入翻译依赖）
_LABEL_CATEGORY = {
    'music': '音乐', 'synthesizer': '音乐', 'musical instrument': '音乐',
    'electronic music': '音乐', 'piano': '音乐', 'guitar': '音乐',
    'drum': '音乐', 'singing': '音乐', 'choir': '音乐', 'opera': '音乐',
    'speech': '人声', 'male speech': '人声', 'female speech': '人声',
    'child speech': '人声', 'conversation': '人声', 'narration': '人声',
    'speech synthesizer': '人声',
    'hum': '电流声', 'mains hum': '电流声',
    'noise': '噪声', 'white noise': '噪声', 'fan': '噪声', 'buzz': '噪声',
    'hiss': '噪声', 'static': '噪声', 'rumble': '噪声', 'traffic': '噪声',
    'engine': '噪声', 'wind': '噪声', 'environmental noise': '噪声',
    'silence': '静音', 'quiet background': '静音',
}


class _AudioCppClient:
    """8391 轻量客户端（urllib，与 diagnosis.py 同款形态，不引新依赖）。"""

    def __init__(self, base_url: str, timeout: int, semaphore: threading.Semaphore):
        self.base = base_url.rstrip('/')
        self.timeout = timeout
        self.sem = semaphore

    def run(self, model: str, audio_path: str, options: Optional[dict] = None) -> dict:
        body = json.dumps({"model": model, "audio": str(audio_path),
                           **({"options": options} if options else {})}).encode()
        req = urllib.request.Request(f"{self.base}/v1/tasks/run", data=body,
                                     headers={"Content-Type": "application/json"})
        with self.sem:   # 全局护栏：vad/sep/cls 共用，防止打爆 8391
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read())


def _decode_stem(b64_wav: str, target_sr: int = 16000) -> np.ndarray:
    """base64 WAV → 单声道 float32 → 重采样 target_sr。"""
    import soundfile as sf
    import librosa
    wav, sr = sf.read(io.BytesIO(base64.b64decode(b64_wav)), dtype='float32')
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != target_sr:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)
    return wav


def _frame_rms(x: np.ndarray) -> np.ndarray:
    """按 _FRAME/_HOP 切帧算 RMS（补齐尾帧）。"""
    if len(x) < _FRAME:
        return np.array([float(np.sqrt(np.mean(x**2) + _EPS))])
    n_frames = 1 + (len(x) - _FRAME) // _HOP
    rms = np.empty(n_frames, dtype=np.float64)
    for i in range(n_frames):
        seg = x[i*_HOP:i*_HOP+_FRAME]
        rms[i] = np.sqrt(np.mean(seg.astype(np.float64)**2) + _EPS)
    return rms


def _samples_to_frame_indices(segments: List[dict], n_samples: int) -> List[bool]:
    """VAD 的 16k 采样点段 → 帧级布尔掩码（帧中心落在段内即语音帧）。"""
    n_frames = max(1, 1 + (n_samples - _FRAME) // _HOP) if n_samples >= _FRAME else 1
    mask = np.zeros(n_frames, dtype=bool)
    for seg in segments:
        s, e = int(seg.get("start_sample", 0)), int(seg.get("end_sample", 0))
        centers = np.arange(n_frames) * _HOP + _FRAME // 2
        mask |= (centers >= s) & (centers < e)
    return mask.tolist()


class SnrMetrics:
    """SNR 成分分析（8391 客户端封装）。三指标共用一个实例。

    get_mos(files) 返回（None = 计算失败/信息量不足，报告显示"—"）：
      noise_floor_snr        噪底SNR(dB)：稳态底噪相对语音电平
      speech_ratio           语音帧占比（噪底指标协变量）
      vocals_resid_snr       人声残留SNR(dB)：人声/非人声残差功率比
      vocals_resid_snr_p10   最差1s窗的残差SNR(dB)：定位局部污染
      resid_energy_share     残差能量占混音百分比
      residual_attribution   残差归因："音乐 0.36; 人声 0.12; 噪声 0.08"
    """

    def __init__(self, base_url: Optional[str] = None):
        self.client = _AudioCppClient(base_url or AUDIOCPP_BASE, SNR_TIMEOUT,
                                      threading.Semaphore(SNR_MAX_CONCURRENCY))
        self._unavailable_reason: Optional[str] = None   # 8391 不可用时一次性记录

    # ── 公共入口 ──────────────────────────────────────────────
    def get_mos(self, file_list: List[str]) -> Dict[str, list]:
        n = len(file_list)
        keys = ['noise_floor_snr', 'speech_ratio', 'vocals_resid_snr',
                'vocals_resid_snr_p10', 'resid_energy_share', 'residual_attribution']
        results = {k: [None] * n for k in keys}

        for i, fp in enumerate(file_list):
            try:
                r = self._compute_one(fp)
                for k, v in r.items():
                    results[k][i] = v
            except Exception as e:
                logger.warning(f"[SNR指标] {os.path.basename(fp)} 计算失败: {e}")
        return results

    # ── 单文件三指标 ──────────────────────────────────────────
    def _compute_one(self, file_path: str) -> dict:
        out = {'noise_floor_snr': None, 'speech_ratio': None,
               'vocals_resid_snr': None, 'vocals_resid_snr_p10': None,
               'resid_energy_share': None, 'residual_attribution': None}
        self._ensure_service()

        # ── 2.1 noise_floor_snr：16k 缓存 + VAD + 能量百分位 ──
        nf, sr_ratio = self._noise_floor(file_path)
        out['noise_floor_snr'] = nf
        out['speech_ratio'] = sr_ratio

        # ── 2.2/2.3 分离残差 + CED 归因 ──
        resid_block = self._vocals_residual(file_path)
        out.update(resid_block)
        return out

    def _ensure_service(self):
        """8391 可用性检查（每任务最多告警一次，不反复探测拖慢批处理）。"""
        if self._unavailable_reason is not None:
            raise RuntimeError(f"8391 不可用: {self._unavailable_reason}")
        try:
            req = urllib.request.Request(f"{self.client.base}/health")
            with urllib.request.urlopen(req, timeout=5) as r:
                json.loads(r.read())
        except Exception as e:
            self._unavailable_reason = str(e)
            raise RuntimeError(f"8391 audio.cpp 服务不可用: {e}") from e

    # ── noise_floor_snr ──────────────────────────────────────
    def _noise_floor(self, file_path: str) -> tuple:
        import soundfile as sf
        import librosa
        # 16k 波形：优先复用平台音频缓存（评分链路已预热）；导入失败则直读
        audio16 = None
        try:
            from calculator.mos_calculator import load_audio_cached
            audio16, _ = load_audio_cached(file_path, sr=16000)
        except Exception:
            pass
        if audio16 is None:
            raw, orig_sr = sf.read(file_path, dtype='float32')
            if raw.ndim > 1:
                raw = raw.mean(axis=1)
            audio16 = librosa.resample(raw, orig_sr=orig_sr, target_sr=16000) \
                if orig_sr != 16000 else raw

        # VAD 服务端按文件自身采样率解码，只收 16k——非 16k 文件须落临时 16k 副本
        vad_path = file_path
        tmpdir = None
        info = sf.info(file_path)
        if info.samplerate != 16000 or info.channels > 1:
            tmpdir = tempfile.mkdtemp(prefix="snr_vad_")
            vad_path = os.path.join(tmpdir, "vad_in.wav")
            sf.write(vad_path, audio16, 16000)
        try:
            resp = self.client.run(SNR_VAD_MODEL, vad_path)
        finally:
            if tmpdir:
                import shutil
                shutil.rmtree(tmpdir, ignore_errors=True)
        segments = resp.get("segments", [])
        if not segments:
            return None, None

        rms = _frame_rms(audio16)
        speech_mask = _samples_to_frame_indices(segments, len(audio16))
        speech_mask = speech_mask[:len(rms)]
        if len(speech_mask) < len(rms):   # 尾帧补齐
            speech_mask = speech_mask + [False] * (len(rms) - len(speech_mask))

        n_speech = int(np.sum(speech_mask))
        n_nonspeech = len(speech_mask) - n_speech
        speech_ratio = float(n_speech / len(speech_mask)) if speech_mask else None

        # 信息量门槛：全语音（无处测底噪）或语音太少（P50 不可信）；
        # 非语音帧累计过短（<1s）多为拼接缝/短语间隙，测不出稳态底噪
        nonspeech_sec = n_nonspeech * _HOP / 16000
        if (n_speech < _MIN_SPEECH_FRAMES or n_nonspeech < _MIN_NONSPEECH_FRAMES
                or (speech_ratio is not None and speech_ratio > _MAX_SPEECH_RATIO)
                or nonspeech_sec < _MIN_NONSPEECH_SEC):
            logger.info(f"[SNR指标] {os.path.basename(file_path)} "
                        f"语音帧{n_speech}/非语音帧{n_nonspeech}(占比{speech_ratio}) 不足，噪底指标返回None")
            return None, speech_ratio

        speech_rms = rms[np.array(speech_mask)]
        nonspeech_rms = rms[~np.array(speech_mask)]
        p50 = float(np.median(speech_rms))
        p10 = float(np.percentile(nonspeech_rms, 10))   # 低百分位抗残留语音/瞬态
        if p10 <= _EPS:
            return None, speech_ratio
        return float(20 * np.log10(p50 / p10)), speech_ratio

    # ── vocals_resid_snr + residual_attribution ──────────────
    def _vocals_residual(self, file_path: str) -> dict:
        import soundfile as sf
        import librosa
        out = {'vocals_resid_snr': None, 'vocals_resid_snr_p10': None,
               'resid_energy_share': None, 'residual_attribution': None}

        # 原始文件重读 → 44.1kHz 单声道（sep 任务硬性要求；不走 16k 缓存）
        audio, orig_sr = sf.read(file_path, dtype='float32')
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        dur = len(audio) / orig_sr
        if dur < 0.49:   # 8391 sep 最短段限制
            return out
        if dur > LONG_AUDIO_WARN_SEC:
            logger.warning(f"[SNR指标] {os.path.basename(file_path)} 时长 {dur/60:.1f} 分钟，"
                           f"分离耗时可能较长（后端 {SNR_SEP_BACKEND}）")
        audio44 = librosa.resample(audio, orig_sr=orig_sr, target_sr=44100) \
            if orig_sr != 44100 else audio

        tmpdir = tempfile.mkdtemp(prefix="snr_")
        try:
            sep_in = os.path.join(tmpdir, "sep_in.wav")
            sf.write(sep_in, audio44, 44100)
            resp = self.client.run(SNR_SEP_BACKEND, sep_in)
            stems = {it["id"]: it["audio"] for it in resp.get("named_audio_outputs", [])}
            voc_b64 = stems.get("vocals")
            if not voc_b64:
                logger.warning(f"[SNR指标] {os.path.basename(file_path)} "
                               f"分离响应无 vocals stem: {list(stems)}")
                return out
            voc16 = _decode_stem(voc_b64, target_sr=16000)

            mix16 = librosa.resample(audio, orig_sr=orig_sr, target_sr=16000)
            # 对齐断言：stem 与输入逐样本对齐是残差法的前提（设计文档 §3.2）
            if abs(len(voc16) - len(mix16)) > 2:
                logger.warning(f"[SNR指标] {os.path.basename(file_path)} stem/mix 长度差 "
                               f"{abs(len(voc16)-len(mix16))} 样本，疑对齐失效，跳过残差")
                return out
            n = min(len(voc16), len(mix16))
            v, m = voc16[:n].astype(np.float64), mix16[:n].astype(np.float64)
            resid = m - v

            p_mix = float(np.sum(m**2))
            p_res = float(np.sum(resid**2))
            if p_res <= _EPS or p_mix <= _EPS:
                return out
            out['vocals_resid_snr'] = float(10 * np.log10(np.sum(v**2) / (p_res + _EPS)))
            out['resid_energy_share'] = round(p_res / p_mix * 100, 3)

            # 最差1s窗（窗级SNR的P10，定位局部污染；比整段均值更稳）
            win = 16000
            if n >= win + _MIN_RESID_FRAMES * _HOP:
                n_w = n // win
                win_v = v[:n_w*win].reshape(n_w, win)
                win_r = resid[:n_w*win].reshape(n_w, win)
                win_snr = 10*np.log10(np.sum(win_v**2, axis=1)
                                      / (np.sum(win_r**2, axis=1) + _EPS) + _EPS)
                out['vocals_resid_snr_p10'] = float(np.percentile(win_snr, 10))

            # 残差归因（强制随残差分数出现）：峰值归一化防"过轻被判静音"
            peak = float(np.max(np.abs(resid)))
            if peak > _EPS and n >= _MIN_RESID_FRAMES * _HOP:
                resid_norm = (resid / peak * 0.9).astype(np.float32)
                cls_in = os.path.join(tmpdir, "resid.wav")
                sf.write(cls_in, resid_norm, 16000)
                try:
                    cresp = self.client.run(SNR_CLS_MODEL, cls_in)
                    scores = cresp.get("custom_schema_output", {}).get("data", {}).get("scores", [])
                    top3 = [(s["label"], float(s["score"])) for s in scores[:3]]
                    out['residual_attribution'] = "; ".join(
                        f"{_LABEL_CATEGORY.get(s[0].lower(), '其他')} {s[1]:.2f}" for s in top3)
                except Exception as e:
                    logger.warning(f"[SNR指标] CED 归因失败（残差分数照常输出）: {e}")
            return out
        finally:
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)
