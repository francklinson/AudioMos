#!/usr/bin/env python3
"""
音乐质量评分计算器 —— 与 mos_calculator 同构的接口。

指标清单（候选池 v1.0 实测定稿，详见 docs/experiments/music_quality_metric_candidates.md）:
  全参考（需上传同名参考音频或命中参考库）:
    visqol  ViSQOL Audio 模式 moslqo（0~5 口径）
    peaq    PEAQb ODG（-4~0），崩溃档返回 None 不参与综合
    mf0     SwiftF0 帧级 F0 偏差 p90（半音，越低越好）
  无参考:
    ab_pq   audiobox-aesthetics PQ 轴（1~10）
    ab_cu   audiobox-aesthetics CU 轴（1~10）

归一化到 1~5（与平台综合得分口径一致）:
    visqol: 原值 clamp(1,5)
    peaq:   clamp(5 + ODG, 1, 5)
    mf0:    clamp(5 * exp(-p90/3), 1, 5)
    ab_*:   clamp(0.5 + 0.45 * x, 1, 5)

综合得分: 按可靠度加权均值（按主观-客观 Spearman |ρ| 归一，2026-11-19）
    peaq 0.26 / ab_pq 0.20 / mf0 0.19 / ab_cu 0.18 / visqol 0.17
"""
import json
import logging
import math
import os
import sys
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# 项目根（与 mos_calculator 同款路径推导）
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, _PROJECT_ROOT)

logger = logging.getLogger('audiomos')

AUDIOBOX_CKPT = Path(_PROJECT_ROOT) / "third_party" / "singing_eval_labs" / "models" / "audiobox-aesthetics" / "checkpoint.pt"

# 对齐元数据列（RefPlan.meta 的键，平台结果表同步展示）
ALIGN_META_KEYS = ["match_method", "match_ref", "align_offset_s", "align_quality"]

# 音乐指标白名单与显示名（与 backend _METRIC_NAME_MAP 保持一致）
MUSIC_METRICS = {
    "visqol": "ViSQOL",
    "peaq": "PEAQb",
    "mf0": "旋律F0偏差",
    "ab_pq": "AudioBox-PQ",
    "ab_cu": "AudioBox-CU",
    "peaq_adv": "PEAQ损伤明细",
    "songeval": "SongEval五维",
    "band": "多分频带分析",
    "note": "音符级诊断",
}
MUSIC_REF_METRICS = ["visqol", "peaq", "mf0", "peaq_adv", "band", "note"]  # 需要参考
MUSIC_NOREF_METRICS = ["ab_pq", "ab_cu", "songeval"]                      # 无参考
MUSIC_DEFAULT_METRICS = ["visqol", "peaq", "mf0", "ab_pq"]

MUSIC_METRIC_RELIABILITY = {
    # 按首位听音人主观-客观 Spearman |ρ| 归一（2026-11-19，n=399）：
    #   peaq +0.795 / ab_pq +0.608 / mf0 -0.606 / ab_cu +0.568 / visqol +0.537
    # 详见 docs/experiments/music_subjective_correlation_round1.md；
    # 多人主观数据齐后（≥3人，含 ICC）再复核一轮。
    "peaq": 0.26,
    "ab_pq": 0.20,
    "mf0": 0.19,
    "ab_cu": 0.18,
    "visqol": 0.17,
    # 以下为诊断性指标，不参与综合得分
    "peaq_adv": 0.0,
    "songeval": 0.0,
    "band": 0.0,
    "note": 0.0,
}

# 原始输出键 → 选择键（结果字典里可能一个选择键产出多个原始键）
MUSIC_METRIC_GROUPS = {
    "visqol": ["visqol"],
    "peaq": ["peaq_odg"],
    "mf0": ["mf0_dev_p90", "mf0_voiced_ratio"],
    "ab_pq": ["ab_pq"],
    "ab_cu": ["ab_cu"],
    "peaq_adv": ["peaq_mov_bandwidth", "peaq_mov_nmr", "peaq_mov_moddiff",
                 "peaq_mov_adb", "peaq_mov_ehs", "peaq_mov_noise_loud"],
    "songeval": ["se_coherence", "se_musicality", "se_memorability", "se_clarity", "se_naturalness"],
    "band": ["band_low_sisdr", "band_mid_sisdr", "band_high_sisdr"],
    "note": ["note_f1", "note_pitch_dev", "note_rhythm_dev"],
}


def _clamp(x, lo, hi):
    return max(lo, min(hi, x))


def normalize_music_score(key: str, raw) -> Optional[float]:
    """原始指标值 → 1~5。无法参与综合时返回 None。"""
    if raw is None:
        return None
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return None
    if key == "visqol":
        return _clamp(v, 1.0, 5.0)
    if key == "peaq":
        # ODG -4~0 → 1~5；崩溃档 raw 为 None 已在上面拦截
        return _clamp(5.0 + v, 1.0, 5.0)
    if key == "mf0":
        # p90 半音偏差；仅在有参考且有声帧足够时有值
        return _clamp(5.0 * math.exp(-v / 3.0), 1.0, 5.0)
    if key in ("ab_pq", "ab_cu"):
        return _clamp(0.5 + 0.45 * v, 1.0, 5.0)
    if key == "peaq_adv":
        return _clamp(5.0 + v, 1.0, 5.0)
    if key == "songeval":
        # SongEval 各维输出范围大致 0~10（经验），线性映射
        return _clamp(0.5 + 0.45 * v, 1.0, 5.0)
    if key == "band":
        # 分带 SISDR dB → sigmoid 映射（0dB≈1.97, 10dB≈3.53, 20dB≈4.55）
        return _clamp(5.0 / (1.0 + math.exp(-v / 10.0)), 1.0, 5.0)
    if key == "note":
        # 音符命中率 0~1 → 1~5
        return _clamp(1.0 + 4.0 * v, 1.0, 5.0)
    return None


class MusicMetrics:
    """音乐质量指标计算器（懒加载单例模式，与 MOSCompute.models 同风格）。"""

    _instance = None
    _lock = threading.Lock()

    def __init__(self):
        self.models: Dict[str, object] = {}
        self._loaded = False

    @classmethod
    def get_instance(cls) -> "MusicMetrics":
        with cls._lock:
            if cls._instance is None:
                cls._instance = MusicMetrics()
        return cls._instance

    def ensure_loaded(self, needed: Optional[List[str]] = None):
        """按需加载。needed=None 全量；否则只加载涉及的模型。"""
        need = set(needed or MUSIC_METRICS.keys())
        # peaq_adv 复用 peaq 的计算管线（一次计算同时产出 ODG 与 MOV 明细）
        if "peaq_adv" in need:
            need.add("peaq")
        if "visqol" in need and "visqol" not in self.models:
            from visqol.api import VisqolApi
            api = VisqolApi()
            api.create(mode="audio")
            self.models["visqol"] = api
            logger.info("[MusicMetrics] ViSQOL (audio mode) 加载完成")
        if "peaq" in need and "peaq" not in self.models:
            # 注意：服务进程 cwd=backend，sys.modules['app'] 已被 backend/app 占用，
            # 不能用 `from app.algorithms...` 绝对导入（会解析到 backend/app/algorithms）。
            # 用 importlib 按文件路径直接加载 peaq 子树。
            self.models["peaq"] = self._load_peaq()
            logger.info("[MusicMetrics] PEAQb 加载完成")
        if "mf0" in need and "mf0" not in self.models:
            from swift_f0 import SwiftF0
            self.models["mf0"] = SwiftF0()
            logger.info("[MusicMetrics] SwiftF0 加载完成")
        if (("ab_pq" in need or "ab_cu" in need)
                and "audiobox" not in self.models):
            from audiobox_aesthetics.infer import AesPredictor
            if not AUDIOBOX_CKPT.exists():
                raise FileNotFoundError(f"audiobox checkpoint 不存在: {AUDIOBOX_CKPT}")
            # 多卡环境选最闲卡（沿用平台 GPU 策略）
            try:
                from app.core.gpu_device_manager import init_gpu_device_manager
                gdm = init_gpu_device_manager()
                gpu = gdm.get_idle_gpu()
                os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(gpu))
            except Exception:
                pass
            self.models["audiobox"] = AesPredictor(checkpoint_pth=str(AUDIOBOX_CKPT))
            logger.info("[MusicMetrics] audiobox-aesthetics 加载完成")
        if "songeval" in need and "songeval" not in self.models:
            self.models["songeval"] = self._load_songeval()
            logger.info("[MusicMetrics] SongEval (MuQ+5维) 加载完成")

    def _load_peaq(self):
        """按文件路径加载本地化 PEAQ（避开服务进程的 app 包命名冲突）。"""
        import importlib.util
        peaq_dir = Path(_PROJECT_ROOT) / "app" / "algorithms" / "peaq"
        sys.path.insert(0, str(peaq_dir))
        # peaq_basic 内部用相对导入 `from .fft_ear_model import *`，
        # 须以包形式加载：注册 app_algorithms_peaq 顶层包名指向该目录
        pkg_name = "app_algorithms_peaq"
        if pkg_name not in sys.modules:
            spec = importlib.util.spec_from_file_location(
                pkg_name, peaq_dir / "__init__.py",
                submodule_search_locations=[str(peaq_dir)])
            mod = importlib.util.module_from_spec(spec)
            sys.modules[pkg_name] = mod
            spec.loader.exec_module(mod)
        from app_algorithms_peaq.peaq_basic import process_audio_files
        return process_audio_files

    def _load_songeval(self):
        """加载 SongEval：MuQ 编码器 + 5维评分头。返回 (muq, model) 元组。"""
        import torch
        se_dir = Path(_PROJECT_ROOT) / "third_party" / "singing_eval_labs" / "SongEval"
        muq_dir = Path(_PROJECT_ROOT) / "third_party" / "singing_eval_labs" / "models" / "MuQ-large-msd-iter"
        if not muq_dir.exists() or not (se_dir / "ckpt" / "model.safetensors").exists():
            raise FileNotFoundError("SongEval 权重缺失 (MuQ-large-msd-iter 或 ckpt/model.safetensors)")
        sys.path.insert(0, str(se_dir))
        from muq import MuQ
        from omegaconf import OmegaConf
        from hydra.utils import instantiate
        from safetensors.torch import load_file
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        muq = MuQ.from_pretrained(str(muq_dir)).to(device).eval()
        cfg = OmegaConf.load(str(se_dir / "config.yaml"))
        model = instantiate(cfg.generator).to(device).eval()
        sd = load_file(str(se_dir / "ckpt" / "model.safetensors"), device="cpu")
        model.load_state_dict(sd, strict=False)
        return muq, model

    # ---------- 单指标实现 ----------
    @staticmethod
    def _as_dirs(ref_dir) -> List[str]:
        """ref_dir 允许 str 或 List[str]，统一为目录列表（保序去重）。"""
        if isinstance(ref_dir, (list, tuple)):
            dirs = [str(d) for d in ref_dir]
        else:
            dirs = [str(ref_dir)]
        seen, out = set(), []
        for d in dirs:
            if d not in seen:
                seen.add(d)
                out.append(d)
        return out

    def _find_ref(self, test_file: str, ref_dir) -> Optional[str]:
        """
        同名参考查找: test.wav → 参考目录/test.wav（或同名 .wav/.mp3）。
        按目录顺序查找，排除被测文件自身；找不到返回 None。
        """
        test_abs = os.path.abspath(test_file)
        base = os.path.basename(test_file)
        stem = os.path.splitext(base)[0]
        for d in self._as_dirs(ref_dir):
            for cand in (os.path.join(d, base),
                         os.path.join(d, stem + ".wav"),
                         os.path.join(d, stem + ".mp3"),
                         os.path.join(d, stem + ".flac")):
                if os.path.exists(cand) and os.path.abspath(cand) != test_abs:
                    return cand
        return None

    _resample_cache: Dict[Tuple[str, int], str] = {}

    # ---------- 参考解析（指纹匹配 + 时间对齐） ----------
    _resolver = None
    _resolver_dirs = None

    def _get_resolver(self, ref_dir):
        """按本次任务的参考目录集合创建/复用 MusicRefResolver。"""
        dirs = (list(ref_dir) if isinstance(ref_dir, (list, tuple))
                else [str(ref_dir)])
        if self._resolver is None or sorted(self._resolver_dirs or []) != sorted(dirs):
            # music_alignment 与本模块同树（app/core），显式保障导入路径
            core_dir = os.path.join(_PROJECT_ROOT, "app", "core")
            if core_dir not in sys.path:
                sys.path.insert(0, core_dir)
            from music_alignment import MusicRefResolver
            self._resolver = MusicRefResolver(ref_dir)
            self._resolver_dirs = dirs
        return self._resolver

    def _resolve_refs(self, files, ref_dir):
        """批量预解析参考计划：{文件: RefPlan|None}，全参考指标共享。"""
        resolver = self._get_resolver(ref_dir)
        plans = {}
        for f in files:
            try:
                plans[f] = resolver.resolve(f)
            except Exception as e:
                # 2026-11-21 评审修复：原为 `resolver._find_same_name(f) and None`
                # ——X and None 恒为 None，退化成"异常即无参考"且静默。
                # 现改为：仍记录 warning（说明哪份文件解析崩了），明确置 None
                # 表示"有同名参考但解析失败"，不静默吞掉。
                logger.warning(f"[MusicAlign] 参考解析异常,该文件按无参考处理 "
                               f"{os.path.basename(f)}: {e}")
                plans[f] = None
        return plans

    def _match_sr(self, ref_file: str, test_file: str) -> str:
        """
        全参考指标要求参考与被测采样率一致。
        不一致时把参考重采样到被测采样率（结果缓存到 /tmp，按 (路径, 采样率) 幂等）。
        """
        import soundfile as sf
        ref_sr = sf.info(ref_file).samplerate
        test_sr = sf.info(test_file).samplerate
        if ref_sr == test_sr:
            return ref_file
        key = (os.path.abspath(ref_file), test_sr)
        if key in self._resample_cache and os.path.exists(self._resample_cache[key]):
            return self._resample_cache[key]
        import librosa
        y, _ = librosa.load(ref_file, sr=test_sr, mono=True)
        out = f"/tmp/music_ref_resample/{os.path.splitext(os.path.basename(ref_file))[0]}_{test_sr}.wav"
        os.makedirs(os.path.dirname(out), exist_ok=True)
        sf.write(out, y, test_sr)
        self._resample_cache[key] = out
        logger.info(f"[MusicMetrics] 参考采样率 {ref_sr}→{test_sr} 重采样: {os.path.basename(ref_file)}")
        return out

    def _compute_visqol(self, files, ref_dir, plans=None):
        n = len(files)
        out = [None] * n
        api = self.models["visqol"]
        for i, f in enumerate(files):
            plan = (plans or {}).get(f)
            ref = plan.ref_path if plan else self._find_ref(f, ref_dir)
            if not ref:
                continue
            try:
                if not plan:  # 兜底路径未经对齐，仍需采样率匹配
                    ref = self._match_sr(ref, f)
                r = api.measure(ref, f)
                out[i] = round(float(r.moslqo), 3)
            except Exception as e:
                logger.warning(f"[visqol] {os.path.basename(f)} 失败: {e}")
        return out

    def _compute_peaq(self, files, ref_dir, plans=None):
        n = len(files)
        out = [None] * n
        proc = self.models["peaq"]
        for i, f in enumerate(files):
            plan = (plans or {}).get(f)
            ref = plan.ref_path if plan else self._find_ref(f, ref_dir)
            if not ref:
                continue
            try:
                if not plan:
                    ref = self._match_sr(ref, f)
                r = proc(ref, f)
                out[i] = round(float(r["ODG_list"][-1]), 3)
            except ValueError:
                # 深损伤档 log10 崩溃：无值，不参与综合
                logger.info(f"[peaq] {os.path.basename(f)} 数值崩溃(深损伤)，置 None")
            except Exception as e:
                logger.warning(f"[peaq] {os.path.basename(f)} 失败: {e}")
        return out

    def _compute_mf0(self, files, ref_dir, plans=None):
        n = len(files)
        out_p90 = [None] * n
        out_vr = [0.0] * n
        swift = self.models["mf0"]

        def _f0(path):
            r = swift.detect_file(path, fmin=46.875, fmax=2093.75)
            return np.asarray(r.pitch_hz), np.asarray(r.confidence)

        def _offset(ra, rb, max_shift=50):
            a = (ra > 0).astype(float)
            b = (rb > 0).astype(float)
            m = min(len(a), len(b))
            a, b = a[:m], b[:m]
            best, best_s = 0, 0
            for s in range(-max_shift, max_shift + 1):
                c = np.dot(a[s:], b[:m - s]) if s >= 0 else np.dot(a[:m + s], b[-s:])
                if c > best:
                    best, best_s = c, s
            return best_s

        def _semi(f):
            return 12 * np.log2(np.maximum(f, 1e-6) / 440.0)

        for i, f in enumerate(files):
            plan = (plans or {}).get(f)
            ref = plan.ref_path if plan else self._find_ref(f, ref_dir)
            if not ref:
                continue
            try:
                if not plan:
                    ref = self._match_sr(ref, f)
                rf, rc = _f0(ref)
                df, dc = _f0(f)
                s = _offset(rf, df)
                m = min(len(rf) - max(0, s), len(df) - max(0, -s))
                rs, ds = max(0, s), max(0, -s)
                rf2, df2, rc2, dc2 = rf[rs:rs + m], df[ds:ds + m], rc[rs:rs + m], dc[ds:ds + m]
                mask = (rf2 > 0) & (df2 > 0) & (rc2 > 0.5) & (dc2 > 0.5)
                out_vr[i] = round(float(mask.mean()), 4)
                if mask.sum() >= 20:
                    dev = np.abs(_semi(df2[mask]) - _semi(rf2[mask]))
                    out_p90[i] = round(float(np.percentile(dev, 90)), 3)
            except Exception as e:
                logger.warning(f"[mf0] {os.path.basename(f)} 失败: {e}")
        return out_p90, out_vr

    def _compute_audiobox(self, files):
        n = len(files)
        out_pq = [None] * n
        out_cu = [None] * n
        pred = self.models["audiobox"]
        CHUNK = 4
        for i in range(0, n, CHUNK):
            chunk = files[i:i + CHUNK]
            try:
                rs = pred.forward([{"path": p} for p in chunk])
                for j, r in enumerate(rs):
                    out_pq[i + j] = round(float(r["PQ"]), 3)
                    out_cu[i + j] = round(float(r["CU"]), 3)
            except Exception as e:
                logger.warning(f"[audiobox] 批次 {i} 失败: {e}")
        return out_pq, out_cu

    def _compute_peaq_adv(self, files, ref_dir, plans=None):
        """
        PEAQ 损伤明细诊断：在 basic ODG 之外输出 6 个关键 MOV（感知特征量）。
        上游 aquatk 的 version='advanced' 实际与 basic 共用管线/权重（无独立
        advanced 神经网络），故此处的"进阶"定义为 MOV 明细而非换耳模型：
            peaq_mov_bandwidth  参考带宽 vs 被测带宽(Hz)——带宽压缩类损伤
            peaq_mov_nmr        平均噪声掩蔽比(dB)——可闻噪声量
            peaq_mov_moddiff    平均调制差——瞬态/时间包络失真
            peaq_mov_adb        失真块占比——局部严重失真比例
            peaq_mov_ehs        谐波结构误差——音色结构变化
            peaq_mov_noise_loud 噪声响度(sone)——响度域噪声
        与 peaq 指标共用一次计算（peaq 已算过则免重算）。"""
        n = len(files)
        outs = {k: [None] * n for k in
                ("peaq_mov_bandwidth", "peaq_mov_nmr", "peaq_mov_moddiff",
                 "peaq_mov_adb", "peaq_mov_ehs", "peaq_mov_noise_loud")}
        proc = self.models["peaq"]
        for i, f in enumerate(files):
            plan = (plans or {}).get(f)
            ref = plan.ref_path if plan else self._find_ref(f, ref_dir)
            if not ref:
                continue
            try:
                ref2 = ref if plan else self._match_sr(ref, f)
                r = proc(ref2, f)
                movs = r["MOV_list"][-1].to_dict()
                outs["peaq_mov_bandwidth"][i] = round(
                    float(movs.get("BandwidthRefb", 0) - movs.get("BandwidthTestb", 0)), 1)
                outs["peaq_mov_nmr"][i] = round(float(movs.get("TotalNMRb", 0)), 3)
                outs["peaq_mov_moddiff"][i] = round(float(movs.get("AvgModDiff1b", 0)), 4)
                outs["peaq_mov_adb"][i] = round(float(movs.get("ADBb", 0)), 4)
                outs["peaq_mov_ehs"][i] = round(float(movs.get("EHSb", 0)), 4)
                outs["peaq_mov_noise_loud"][i] = round(float(movs.get("RmsNoiseLoudb", 0)), 4)
            except ValueError:
                logger.info(f"[peaq_adv] {os.path.basename(f)} 数值崩溃(深损伤)，置 None")
            except Exception as e:
                logger.warning(f"[peaq_adv] {os.path.basename(f)} 失败: {e}")
        return outs

    def _compute_songeval(self, files):
        """SongEval 5 维无参考评分（Coherence/Musicality/Memorability/Clarity/Naturalness）。"""
        import torch
        import librosa
        n = len(files)
        names = ["se_coherence", "se_musicality", "se_memorability",
                 "se_clarity", "se_naturalness"]
        outs = {k: [None] * n for k in names}
        muq, model = self.models["songeval"]
        device = next(model.parameters()).device
        for i, f in enumerate(files):
            try:
                wav, _ = librosa.load(f, sr=24000)
                audio = torch.tensor(wav).unsqueeze(0).to(device)
                with torch.no_grad():
                    feat = muq(audio, output_hidden_states=True)["hidden_states"][6]
                    scores = model(feat).squeeze(0).cpu().numpy()
                for k, v in zip(names, scores):
                    outs[k][i] = round(float(v), 3)
            except Exception as e:
                logger.warning(f"[songeval] {os.path.basename(f)} 失败: {e}")
        return outs

    def _compute_bands(self, files, ref_dir, plans=None):
        """多分频带分析：低(<250Hz)/中(250-2kHz)/高(>2kHz)三带各算分带 SISDR。
        用 4 阶 butter SOS 滤波分带后按 SISDR 公式逐带计算，
        可定位"低频不足/高频发闷"类损伤。"""
        import librosa
        n = len(files)
        outs = {k: [None] * n for k in
                ("band_low_sisdr", "band_mid_sisdr", "band_high_sisdr")}
        SR = 16000  # 分带分析统一重采样，2kHz 上界远低于奈奎斯特
        for i, f in enumerate(files):
            plan = (plans or {}).get(f)
            ref = plan.ref_path if plan else self._find_ref(f, ref_dir)
            if not ref:
                continue
            try:
                from scipy.signal import butter, sosfilt
                ry, _ = librosa.load(ref, sr=SR, mono=True)
                dy, _ = librosa.load(f, sr=SR, mono=True)
                m = min(len(ry), len(dy))
                ry, dy = ry[:m], dy[:m]
                sos_low = butter(4, 250 / (SR / 2), btype='lowpass', output='sos')
                sos_high = butter(4, 2000 / (SR / 2), btype='highpass', output='sos')
                sos_mid = butter(4, [250 / (SR / 2), 2000 / (SR / 2)], btype='bandpass', output='sos')
                for key, sos in (("band_low_sisdr", sos_low),
                                 ("band_mid_sisdr", sos_mid),
                                 ("band_high_sisdr", sos_high)):
                    rs, ds = sosfilt(sos, ry), sosfilt(sos, dy)
                    # 标准 SI-SDR：把被测缩放到与参考同尺度后求误差
                    # （纯音量缩放不应计为损伤；此前公式方向写反导致
                    #   缩放类损伤恒约 2.75dB 且三带相同，2026-11-08 修正）
                    alpha = np.dot(ds, rs) / (np.dot(ds, ds) + 1e-12)
                    s_target = alpha * ds
                    err = rs - s_target
                    outs[key][i] = round(float(
                        10 * np.log10((np.dot(s_target, s_target) + 1e-12)
                                      / (np.dot(err, err) + 1e-12))), 2)
            except Exception as e:
                logger.warning(f"[band] {os.path.basename(f)} 失败: {e}")
        return outs

    def _compute_note(self, files, ref_dir, plans=None):
        """
        音符级诊断（KTV 管线）：GAME 分别对参考/被测转谱 → DualDTW 对齐 →
        汇总音符命中率/音高偏差/节奏偏差。重负载（每文件两次 GPU 转谱），
        仅在有参考时可用。
        """
        import subprocess
        import tempfile
        n = len(files)
        outs = {k: [None] * n for k in ("note_f1", "note_pitch_dev", "note_rhythm_dev")}
        labs = Path(_PROJECT_ROOT) / "third_party" / "singing_eval_labs"
        game_repo = labs / "GAME"
        game_model = labs / "models" / "GAME-1.0-small" / "model.pt"
        se_repo = labs / "Singing-Evaluation"
        if not game_model.exists():
            logger.warning("[note] GAME 模型缺失，跳过音符级诊断")
            return outs
        workdir = Path(tempfile.mkdtemp(prefix="note_diag_"))
        sys.path.insert(0, str(se_repo))

        def _transcribe(wav_path, tag):
            mid_path = workdir / f"{tag}.mid"
            if mid_path.exists():
                return str(mid_path)
            src_mid = Path(str(wav_path).rsplit(".", 1)[0] + ".mid")
            env = dict(os.environ, MPLCONFIGDIR="/tmp/mplconfig")
            r = subprocess.run(
                [sys.executable, "infer.py", "extract", str(wav_path),
                 "-m", str(game_model), "--output-formats", "mid"],
                cwd=str(game_repo), env=env, capture_output=True, text=True, timeout=600)
            if src_mid.exists():
                src_mid.replace(mid_path)
            if not mid_path.exists():
                raise RuntimeError(f"GAME 转谱失败: {r.stderr[-200:]}")
            return str(mid_path)

        for i, f in enumerate(files):
            plan = (plans or {}).get(f)
            ref = plan.ref_path if plan else self._find_ref(f, ref_dir)
            if not ref:
                continue
            try:
                ref2 = ref if plan else self._match_sr(ref, f)
                stem = os.path.splitext(os.path.basename(f))[0]
                ref_mid = _transcribe(ref2, f"ref__{stem}")
                deg_mid = _transcribe(f, f"deg__{stem}")
                for mod in ("eval", "report", "run"):
                    sys.modules.pop(mod, None)
                import eval as sev
                outdir = workdir / f"align__{stem}"
                sev.evaluate_midi_pair(ref_mid, deg_mid, str(outdir), sev.EvalConfig())
                with open(outdir / "summary.json", encoding="utf-8") as fh:
                    s = json.load(fh)
                # 上游 Singing-Evaluation 输出 0-100 分制的 pitch_score/rhythm_score，
                # 以及 event_type_counts_scored（match/substitution/deletion/insertion 计数）。
                # 音符命中率 = (match + substitution) / (match + substitution + deletion)
                counts = s.get("event_type_counts_scored", {})
                hit = counts.get("match", 0) + counts.get("substitution", 0)
                miss = counts.get("deletion", 0)
                outs["note_f1"][i] = round(hit / (hit + miss), 3) if (hit + miss) > 0 else None
                ps = s.get("pitch_score")
                rs = s.get("rhythm_score")
                # 转成直觉口径: pitch_score 0-100 → 偏差 = 1 - score/100（0=完美）
                outs["note_pitch_dev"][i] = round(1 - ps / 100.0, 3) if ps is not None else None
                outs["note_rhythm_dev"][i] = round(1 - rs / 100.0, 3) if rs is not None else None
            except Exception as e:
                logger.warning(f"[note] {os.path.basename(f)} 失败: {e}")
        return outs

    # ---------- 主入口 ----------
    def get_mos(self, audio_files: List[str], ref_dir: str, has_reference: bool,
                selected_metrics: Optional[List[str]] = None) -> Dict:
        """
        与 mos_calculator.compute_mos_scores 同构：返回 {原始键: [按文件分数]}。

        原始输出键:
            visqol, peaq_odg, mf0_dev_p90, mf0_voiced_ratio, ab_pq, ab_cu
        """
        if selected_metrics is None:
            selected_metrics = list(MUSIC_DEFAULT_METRICS)
        selected = [m for m in selected_metrics if m in MUSIC_METRICS]
        if not selected:
            selected = list(MUSIC_DEFAULT_METRICS)

        logger.info(f"[MusicMetrics] 计算指标: {selected}, 有参考: {has_reference}")
        self.ensure_loaded(selected)

        results: Dict[str, list] = {}
        n = len(audio_files)

        need_ref = [m for m in selected if m in MUSIC_REF_METRICS and has_reference]
        need_noref = [m for m in selected if m in MUSIC_NOREF_METRICS]

        # 参考统一预解析（指纹匹配 + 时间对齐），全参考指标共享同一结果
        plans = self._resolve_refs(audio_files, ref_dir) if need_ref else {}
        for f, plan in plans.items():
            if plan:
                logger.info(f"[MusicAlign] {os.path.basename(f)} → "
                            f"{plan.meta()['match_ref']} ({plan.method}, "
                            f"offset={plan.offset_in_ref_s:.2f}s, q={plan.align_quality})")

        # 全参考各路（串行：PEAQ/ViSQOL 均为 CPU 重负载，避免线程抢占劣化）
        if need_ref:
            if "visqol" in need_ref:
                results["visqol"] = self._compute_visqol(audio_files, ref_dir, plans)
            if "peaq" in need_ref:
                results["peaq_odg"] = self._compute_peaq(audio_files, ref_dir, plans)
            if "mf0" in need_ref:
                p90, vr = self._compute_mf0(audio_files, ref_dir, plans)
                results["mf0_dev_p90"] = p90
                results["mf0_voiced_ratio"] = vr
            if "peaq_adv" in need_ref:
                results.update(self._compute_peaq_adv(audio_files, ref_dir, plans))
            if "band" in need_ref:
                results.update(self._compute_bands(audio_files, ref_dir, plans))
            if "note" in need_ref:
                results.update(self._compute_note(audio_files, ref_dir, plans))
            # 对齐元数据（无论哪些指标被勾选，只要有全参考解析就输出）
            for key in ALIGN_META_KEYS:
                results[key] = [(plans[f].meta()[key] if plans.get(f) else None)
                                for f in audio_files]

        # 无参考
        if need_noref:
            if "ab_pq" in need_noref or "ab_cu" in need_noref:
                pq, cu = self._compute_audiobox(audio_files)
                if "ab_pq" in need_noref:
                    results["ab_pq"] = pq
                if "ab_cu" in need_noref:
                    results["ab_cu"] = cu
            if "songeval" in need_noref:
                results.update(self._compute_songeval(audio_files))

        # 填充默认形状（保持与人声指标一致的"每键必有列表"约定）
        all_keys = set()
        for grp in MUSIC_METRIC_GROUPS.values():
            all_keys.update(grp)
        for key in all_keys:
            if key not in results:
                results[key] = [None] * n

        return results

    def compute_final_scores(self, results: Dict, has_reference: bool,
                             selected_metrics: Optional[List[str]] = None) -> List[float]:
        """音乐综合得分：归一化后按可靠度加权。"""
        if selected_metrics is None:
            selected_metrics = list(MUSIC_DEFAULT_METRICS)
        selected = [m for m in selected_metrics if m in MUSIC_METRICS]

        raw_key = {
            "visqol": "visqol",
            "peaq": "peaq_odg",
            "mf0": "mf0_dev_p90",
            "ab_pq": "ab_pq",
            "ab_cu": "ab_cu",
            "peaq_adv": "peaq_mov_nmr",
            "songeval": "se_clarity",
            "band": "band_mid_sisdr",
            "note": "note_f1",
        }

        n = None
        for v in results.values():
            if isinstance(v, list):
                n = len(v)
                break
        if not n:
            return []

        finals: List[float] = []
        for i in range(n):
            pairs = []
            for m in selected:
                if m in MUSIC_REF_METRICS and not has_reference:
                    continue
                w = MUSIC_METRIC_RELIABILITY[m]
                if w <= 0:
                    continue  # 诊断性指标不参与综合
                key = raw_key[m]
                vals = results.get(key) or []
                raw = vals[i] if i < len(vals) else None
                if raw is None:
                    continue
                norm = normalize_music_score(m, raw)
                if norm is not None:
                    pairs.append((norm, w))
            finals.append(round(sum(s * w for s, w in pairs) / sum(w for _, w in pairs), 3)
                          if pairs else None)
        return finals


# 模块级单例（与 mos_compute 同风格）
music_metrics = MusicMetrics.get_instance()


def compute_music_scores(audio_files: List[str], ref_dir: str, has_reference: bool,
                         selected_metrics: Optional[List[str]] = None) -> Dict:
    """音乐指标计算入口（含综合得分），与 compute_mos_scores 同构。"""
    results = music_metrics.get_mos(audio_files, ref_dir, has_reference, selected_metrics)
    results["final_scores"] = music_metrics.compute_final_scores(
        results, has_reference, selected_metrics)
    return results


def compute_music_scores_sync(audio_files: List[str], ref_dir,
                              selected_metrics: Optional[List[str]] = None) -> Dict:
    """
    平台任务线程入口：ref_dir 可为目录列表（如 [任务上传目录, 平台参考库]），
    参考按同名文件查找并排除被测文件自身，找到即视为有参考。
    """
    results = music_metrics.get_mos(audio_files, ref_dir, has_reference=True,
                                    selected_metrics=selected_metrics)
    results["final_scores"] = music_metrics.compute_final_scores(
        results, has_reference=True, selected_metrics=selected_metrics)
    return results
