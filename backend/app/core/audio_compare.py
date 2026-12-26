"""
音频特征对比模块（带参考 MOS 用）

借鉴 speech-playground 的思路：提取两段音频的帧级特征 → DTW 对齐 →
逐帧相似度（差异红条）+ 对齐时间映射。特征后端可选：
  - "mfcc"：经典 39 维 MFCC（CMVN+delta），纯 librosa，轻量秒出
  - "ssl" ：wav2vec2-base 第 6 层嵌入（768 维），深层表征，需加载模型

另提供 mel 频谱 / RMS 包络 / F0 / 频谱质心·滚降等 A 档可视化特征。

设计原则：
  - 只读复用 app/core 既有函数与本地 wav2vec2，不改动任何评分/匹配主路径
  - 不计算任何客观 MOS 分（PESQ/SISDR/STOI/UTMOS），避免锚定主观判断
  - 每个特征独立 try/except，单个失败不影响其余
  - 模块级单例懒加载 + LRU 缓存，避免重复计算与重复加载
"""
import os
import sys
import math
from pathlib import Path
from functools import lru_cache
from collections import OrderedDict
from typing import Optional, Dict, Any, List

import numpy as np

# ── sys.path：与 mos.py 同款，复用 app/core 与 app/algorithms ──
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent.parent)
sys.path.insert(0, _PROJECT_ROOT)
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "app", "core"))
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "app", "algorithms"))

import librosa  # noqa: E402

try:
    from dtw import dtw as _dtw  # dtw-python
    _DTW_OK = True
except Exception:  # pragma: no cover
    _DTW_OK = False

from app.core.logging_config import logger  # noqa: E402

SR = 16000
MAX_DUR_SEC = 30.0  # DTW 全局对齐在长音频上较慢，截断上限
MEL_BINS = 80
MEL_FRAMES = 800   # mel 频谱时间轴降采样目标列数（越高时间细节越清晰）
RMS_POINTS = 400   # RMS 包络降采样目标点数
CURVE_POINTS = 200  # F0 / 质心 / 滚降降采样目标点数


# ════════════════════════════════════════════════════════
#  设备 / wav2vec2 单例
# ════════════════════════════════════════════════════════
def _select_device() -> str:
    """选择推理设备：有多卡时取最闲卡，否则 CPU。"""
    try:
        import torch
        if not torch.cuda.is_available():
            return "cpu"
        if torch.cuda.device_count() > 1:
            from app.core.gpu_device_manager import get_gpu_device_manager
            mgr = get_gpu_device_manager()
            if mgr is not None:
                gid = mgr.get_idle_gpu()
                if gid is not None and gid >= 0:
                    return f"cuda:{gid}"
        return "cuda:0"
    except Exception:
        return "cpu"


_SSL_MODEL = None  # type: ignore[var-annotated]
_SSL_DEVICE = None


def _get_ssl_encoder():
    """懒加载本地 wav2vec2-base（离线）。模块级单例，首次加载后常驻。"""
    global _SSL_MODEL, _SSL_DEVICE
    if _SSL_MODEL is not None:
        return _SSL_MODEL, _SSL_DEVICE
    import torch
    from transformers import Wav2Vec2Model
    model_path = os.path.join(_PROJECT_ROOT, "models", "wav2vec2", "facebook--wav2vec2-base")
    if not os.path.isdir(model_path):
        raise FileNotFoundError(f"wav2vec2 模型目录不存在: {model_path}")
    dev = _select_device()
    logger.info(f"[audio_compare] 加载 wav2vec2-base (local_files_only) device={dev}")
    model = Wav2Vec2Model.from_pretrained(model_path, local_files_only=True)
    model.to(dev)
    model.eval()
    _SSL_MODEL = model
    _SSL_DEVICE = dev
    return model, dev


# ════════════════════════════════════════════════════════
#  音频加载
# ════════════════════════════════════════════════════════
def _load_mono(path: str) -> np.ndarray:
    """加载为 16kHz 单通道，截断到 MAX_DUR_SEC。"""
    y, sr = librosa.load(path, sr=SR, mono=True)
    max_samples = int(MAX_DUR_SEC * SR)
    if len(y) > max_samples:
        y = y[:max_samples]
    return y.astype(np.float32)


# ════════════════════════════════════════════════════════
#  帧特征提取（对齐用）
# ════════════════════════════════════════════════════════
def _frames_mfcc(y: np.ndarray) -> np.ndarray:
    """39 维鲁棒 MFCC（CMVN + delta/delta-delta），复用 RobustDTWLocator。"""
    from matching_optimizer import RobustDTWLocator
    locator = RobustDTWLocator(sr=SR)
    mfcc, _ = locator.extract_robust_mfcc_from_array(y, SR, pre_enhance=False)
    return mfcc.astype(np.float32)  # (T, 39)


def _frames_ssl(y: np.ndarray) -> np.ndarray:
    """wav2vec2-base 第 6 层（0-indexed）hidden states，(T, 768)。"""
    import torch
    model, dev = _get_ssl_encoder()
    with torch.inference_mode():
        inp = torch.from_numpy(y).float().unsqueeze(0).to(dev)
        out = model(inp, output_hidden_states=True)
        # hidden_states[0] 是 CNN 特征；transformer 层从 [1] 开始
        layer = min(6, len(out.hidden_states) - 1)
        h = out.hidden_states[layer].squeeze(0)  # (T, 768)
    return h.cpu().numpy().astype(np.float32)


def _extract_frames(y: np.ndarray, feature: str) -> np.ndarray:
    if feature == "ssl":
        return _frames_ssl(y)
    return _frames_mfcc(y)  # 默认 mfcc


# ════════════════════════════════════════════════════════
#  DTW 对齐 → 逐帧相似度 + 对齐时间映射
# ════════════════════════════════════════════════════════
def _align_frames(test_feat: np.ndarray, ref_feat: np.ndarray,
                  hop_sec: float) -> Dict[str, Any]:
    """
    半全局 DTW 对齐（open_begin/open_end，asymmetric 步型），参考
    speech-playground backend/main.py 的 DTW 分支：
      - 对 test(learner) 每帧聚合 localCostMatrix 代价
      - exp(-alpha * cost) 归一化到 [0,1] 作为逐帧相似度
      - 对齐路径 → [[test_t, ref_t], ...] 时间映射
    """
    if not _DTW_OK:
        raise RuntimeError("dtw-python 未安装")
    # 余弦代价；归一化向量避免数值问题
    alignment = _dtw(
        test_feat, ref_feat,
        dist_method="cosine",
        keep_internals=True,
        open_begin=True,
        open_end=True,
        step_pattern="asymmetric",
    )
    lcm = alignment.localCostMatrix  # (n_test, n_ref)
    idx1 = np.asarray(alignment.index1)  # test 帧索引
    idx2 = np.asarray(alignment.index2)  # ref 帧索引

    n_test = test_feat.shape[0]
    cost_sum = np.zeros(n_test, dtype=np.float64)
    cost_cnt = np.zeros(n_test, dtype=np.float64)
    for i, j in zip(idx1, idx2):
        cost_sum[i] += lcm[i, j]
        cost_cnt[i] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        avg_cost = np.divide(cost_sum, cost_cnt,
                             out=np.full(n_test, np.nan, dtype=np.float64),
                             where=cost_cnt != 0)
    avg_cost = np.nan_to_num(avg_cost, nan=np.nanmedian(avg_cost) if n_test else 0.0)
    # 余弦距离 ∈ [0,2]，alpha 经验值锐化
    alpha = 6.0
    frame_sim = np.exp(-alpha * avg_cost).astype(np.float32)
    frame_sim = np.clip(frame_sim, 0.0, 1.0)

    # 对齐时间映射（去重保留首末，按 test 帧顺序）
    seen = {}
    order = []
    for i, j in zip(idx1, idx2):
        if i not in seen:
            seen[i] = j
            order.append(i)
    aligned_times = []
    n_ref = ref_feat.shape[0]
    for i in sorted(seen.keys()):
        j = seen[i]
        aligned_times.append([round(i * hop_sec, 4),
                              round(j * hop_sec, 4)])
    # 末尾兜底
    if aligned_times:
        aligned_times.append([round(n_test * hop_sec, 4),
                              round(n_ref * hop_sec, 4)])

    return {
        "frame_sim": frame_sim.tolist(),
        "aligned_times": aligned_times,
    }


# ════════════════════════════════════════════════════════
#  A 档可视化特征
# ════════════════════════════════════════════════════════
def _audio_features(y: np.ndarray) -> Dict[str, Any]:
    """一次性提取单段音频的 A 档可视化特征（mel/rms/f0/spectral）。
    各特征独立 try/except，单个失败不影响其余。"""
    feat: Dict[str, Any] = {}
    try:
        feat["mel_db"] = _mel_db(y)
    except Exception:
        feat["mel_db"] = None
    try:
        feat["rms"] = _rms(y)
    except Exception:
        feat["rms"] = None
    try:
        feat["f0"] = _f0(y)
    except Exception:
        feat["f0"] = None
    try:
        feat["spectral"] = _spectral(y)
    except Exception:
        feat["spectral"] = None
    return feat


# 参考音频特征缓存：同一实验多个样本共享同一 reference，避免重复算 F0 等重特征。
# key = (ref_path, mtime)，value = A 档特征 dict。精度完全不变（只算一次，结果相同）。
# 用 OrderedDict 实现 LRU 并设容量上限，避免 reference 文件增多/更新后旧条目永不释放导致内存泄漏。
_REF_FEAT_CACHE: "OrderedDict[tuple, Dict[str, Any]]" = OrderedDict()
_MAX_REF_CACHE = 64


def _ref_features(ref_path: str, y_ref: np.ndarray) -> Dict[str, Any]:
    """取 reference 的 A 档特征（按路径+mtime 缓存，LRU 淘汰）。"""
    try:
        mtime = os.path.getmtime(ref_path)
    except OSError:
        mtime = 0
    key = (ref_path, mtime)
    cached = _REF_FEAT_CACHE.get(key)
    if cached is not None:
        _REF_FEAT_CACHE.move_to_end(key)
        return cached
    feat = _audio_features(y_ref)
    _REF_FEAT_CACHE[key] = feat
    _REF_FEAT_CACHE.move_to_end(key)
    while len(_REF_FEAT_CACHE) > _MAX_REF_CACHE:
        _REF_FEAT_CACHE.popitem(last=False)
    return feat


def _downsample_cols(arr: np.ndarray, target: int) -> np.ndarray:
    """沿时间轴（axis=1）降采样到 target 列。"""
    if arr.shape[1] <= target:
        return arr
    step = arr.shape[1] / target
    idx = np.unique(np.floor(np.arange(target) * step).astype(int))
    return arr[:, idx]


def _downsample_1d(arr: np.ndarray, target: int) -> np.ndarray:
    if len(arr) <= target:
        return arr
    step = len(arr) / target
    idx = np.unique(np.floor(np.arange(target) * step).astype(int))
    return arr[idx]


def _mel_db(y: np.ndarray) -> List[List[float]]:
    S = librosa.feature.melspectrogram(y=y, sr=SR, n_mels=MEL_BINS, n_fft=1024, hop_length=256)
    S = librosa.power_to_db(S, ref=np.max)
    S = _downsample_cols(S, MEL_FRAMES)
    return np.nan_to_num(S, nan=0.0).tolist()


def _rms(y: np.ndarray) -> List[float]:
    r = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    r = _downsample_1d(r, RMS_POINTS)
    return np.nan_to_num(r, nan=0.0).tolist()


def _f0(y: np.ndarray) -> List[Optional[float]]:
    f0, voiced, _ = librosa.pyin(y, fmin=60, fmax=500, sr=SR,
                                 frame_length=1024, hop_length=256, fill_na=np.nan)
    f0 = _downsample_1d(f0, CURVE_POINTS)
    out = []
    for v in f0:
        out.append(None if (v is None or (isinstance(v, float) and math.isnan(v))) else round(float(v), 2))
    return out


def _spectral(y: np.ndarray) -> Dict[str, List[float]]:
    cent = librosa.feature.spectral_centroid(y=y, sr=SR, n_fft=1024, hop_length=256)[0]
    roll = librosa.feature.spectral_rolloff(y=y, sr=SR, n_fft=1024, hop_length=256)[0]
    return {
        "centroid": np.nan_to_num(_downsample_1d(cent, CURVE_POINTS), nan=0.0).round(2).tolist(),
        "rolloff": np.nan_to_num(_downsample_1d(roll, CURVE_POINTS), nan=0.0).round(2).tolist(),
    }


# ════════════════════════════════════════════════════════
#  参考解析
# ════════════════════════════════════════════════════════
def resolve_reference(exp: dict, store, exp_id: str) -> Optional[str]:
    """取实验 stimuli 里第一个 role==reference 的磁盘路径。"""
    for s in exp.get("stimuli") or []:
        if s.get("role") == "reference":
            name = s.get("audio_path") or s.get("filename") or ""
            if name:
                p = store.stimulus_path(exp_id, name)
                if p.exists():
                    return str(p)
    return None


def _find_stimulus_path(exp: dict, store, exp_id: str, stimulus_id: str) -> Optional[str]:
    for s in exp.get("stimuli") or []:
        if s.get("stimulus_id") == stimulus_id:
            name = s.get("audio_path") or s.get("filename") or ""
            if name:
                p = store.stimulus_path(exp_id, name)
                if p.exists():
                    return str(p)
    return None


# ════════════════════════════════════════════════════════
#  主入口
# ════════════════════════════════════════════════════════
@lru_cache(maxsize=64)
def _compute_cached(test_key: tuple, ref_key: tuple, feature: str) -> Dict[str, Any]:
    """实际计算（缓存版）。key 含路径+mtime 保证文件变更后失效。"""
    test_path, _ = test_key
    ref_path, _ = ref_key
    return _compute(test_path, ref_path, feature)


def _feat_key(path: str) -> tuple:
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        mtime = 0
    return (path, mtime)


def compute_comparison(test_path: str, ref_path: Optional[str],
                       feature: str = "mfcc") -> Dict[str, Any]:
    """
    计算样本 vs 参考的对比特征。
    feature: 'mfcc' | 'ssl'
    返回 dict（见 plan）。失败返回 {available:false, reason}。
    """
    if feature not in ("mfcc", "ssl"):
        feature = "mfcc"
    if not ref_path:
        return {"available": False, "has_ref": False, "reason": "无参考音频"}
    try:
        return _compute_cached(_feat_key(test_path), _feat_key(ref_path), feature)
    except Exception as e:
        logger.warning(f"[audio_compare] 计算失败: {e}", exc_info=True)
        return {"available": False, "has_ref": True, "reason": str(e)}


def _compute(test_path: str, ref_path: str, feature: str) -> Dict[str, Any]:
    y_test = _load_mono(test_path)
    y_ref = _load_mono(ref_path)
    dur = float(min(len(y_test) / SR, MAX_DUR_SEC))

    out: Dict[str, Any] = {
        "available": True,
        "has_ref": True,
        "feature": feature,
        "duration": round(dur, 3),
        "sr": SR,
    }

    # 对齐 + 差异红条
    try:
        test_feat = _extract_frames(y_test, feature)
        ref_feat = _extract_frames(y_ref, feature)
        # 帧移：mfcc 用 RobustDTWLocator 的 hop=512；ssl 用 wav2vec2 的 20ms
        hop_sec = 0.02 if feature == "ssl" else (512 / SR)
        out.update(_align_frames(test_feat, ref_feat, hop_sec))
    except Exception as e:
        logger.warning(f"[audio_compare] 对齐特征失败({feature}): {e}")
        out["frame_sim"] = None
        out["aligned_times"] = None

    # A 档：mel / rms / f0 / spectral。test 逐样本算；ref 走缓存
    # （同一实验多个样本共享同一 reference，避免重复算 F0 等重特征）。
    test_feat = _audio_features(y_test)
    out["mel_db_test"] = test_feat["mel_db"]
    out["rms_test"] = test_feat["rms"]
    out["f0_test"] = test_feat["f0"]
    out["spectral_test"] = test_feat["spectral"]

    ref_feat = _ref_features(ref_path, y_ref)
    out["mel_db_ref"] = ref_feat["mel_db"]
    out["rms_ref"] = ref_feat["rms"]
    out["f0_ref"] = ref_feat["f0"]
    out["spectral_ref"] = ref_feat["spectral"]

    return out
