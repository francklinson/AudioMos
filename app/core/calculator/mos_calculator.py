"""
@file: audio_mos_optimized.py
@time: 2026/5/14
@desc: 优化版MOS分计算模块
基于原audio_mos.py进行性能优化:
1. 并行计算多个模型
2. 音频文件缓存
3. 批处理优化
4. 性能监控
"""
import os
import sys
import time
import asyncio
import threading
import importlib.util
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Optional, Tuple
from pathlib import Path

# 添加本地包路径 - 从 algorithms 目录导入
# 当前文件位置: app/core/calculator/mos_calculator.py
# 需要到达: app/algorithms/
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
_ALGORITHMS_DIR = os.path.join(_PROJECT_ROOT, 'app', 'algorithms')
sys.path.insert(0, _PROJECT_ROOT)  # 用于 `from app.core._executor` 统一线程池导入
sys.path.insert(0, _ALGORITHMS_DIR)
sys.path.insert(0, os.path.join(_ALGORITHMS_DIR, 'speechmetrics'))
# nisqa的predict.py在algorithms/nisqa/目录下，需要添加algorithms目录到路径
sys.path.insert(0, _ALGORITHMS_DIR)
sys.path.insert(0, os.path.join(_ALGORITHMS_DIR, 'wenet'))
sys.path.insert(0, os.path.join(_ALGORITHMS_DIR, 'scoreq'))
sys.path.insert(0, os.path.join(_ALGORITHMS_DIR, 'utmos'))

import pandas as pd
import numpy as np
import soundfile as sf
import librosa
import onnxruntime as ort
import warnings
import logging
import torch
import torch.cuda as cuda

# 模块级日志记录器 - 使用 audiomos 名称以匹配项目日志配置
logger = logging.getLogger('audiomos')

warnings.filterwarnings("ignore")

# ============ CUDA延迟初始化（不在模块加载时设置环境变量）============
_CUDA_INITIALIZED = False


def init_cuda_from_config():
    """
    从config.yaml读取CUDA配置并初始化。
    延迟到首次需要时调用，避免模块import时产生全局副作用。
    """
    global _CUDA_INITIALIZED
    if _CUDA_INITIALIZED:
        return
    _CUDA_INITIALIZED = True

    # CUDA设备配置
    # 优先级: 环境变量 CUDA_VISIBLE_DEVICES > config.yaml cuda.device_id > 默认不设置
    # 注意: 仅当用户显式配置 device_id 且未启用多卡策略时才掩码到单卡。
    # 多卡自动使用策略（multi_gpu_enabled）下不掩码，保留全部GPU可见，
    # 由 GPUDeviceManager 在任务级按空闲显存选择最闲卡并 set_device。
    _cuda_device_id = None
    _multi_gpu_enabled = False
    _config_paths = [
        os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "config", "config.yaml"),
        os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "config.yaml"),
    ]
    for _cfg_path in _config_paths:
        if os.path.exists(_cfg_path):
            try:
                import yaml
                with open(_cfg_path, 'r') as _f:
                    _config = yaml.safe_load(_f)
                _cuda_cfg = _config.get('cuda', {})
                if _cuda_cfg.get('enabled', True):
                    _cuda_device_id = _cuda_cfg.get('device_id', None)
                    _multi_gpu_enabled = _cuda_cfg.get('multi_gpu_enabled', False)
                break
            except Exception:
                pass

    # 仅在未启用多卡策略时才把进程掩码到单卡；
    # 启用多卡策略时保留全部GPU可见，由任务级 set_device 选择
    if (_cuda_device_id is not None
            and not _multi_gpu_enabled
            and 'CUDA_VISIBLE_DEVICES' not in os.environ):
        os.environ['CUDA_VISIBLE_DEVICES'] = str(_cuda_device_id)

    # 启用cuDNN
    torch.backends.cudnn.enabled = True

    # 初始化CUDA上下文
    try:
        if torch.cuda.is_available():
            _device_count = torch.cuda.device_count()
            # 仅在真正多卡且启用多卡策略时不在启动时绑定某张卡，
            # 避免提前占用单卡显存（由任务级 set_device 选择）；
            # 单卡场景下初始化默认设备上下文
            _truly_multi_gpu = _multi_gpu_enabled and _device_count > 1
            if not _truly_multi_gpu:
                _ = torch.zeros(1).cuda()
            _device_name = torch.cuda.get_device_name(0)
            _cudnn_version = torch.backends.cudnn.version()
            _cudnn_status = "启用" if torch.backends.cudnn.enabled else "禁用"
            _mode = "多卡自动选择" if _truly_multi_gpu else "单卡"
            print(f"✓ CUDA初始化完成(模式={_mode}): {_device_name} "
                  f"(共{_device_count}个GPU, cuDNN{_cudnn_status}, 版本{_cudnn_version})")
    except Exception as e:
        print(f"⚠️ CUDA初始化警告: {e}")

# 尝试导入各模块
try:
    import speechmetrics.speechmetrics as speechmetrics
except ImportError:
    try:
        import speechmetrics
    except ImportError:
        speechmetrics = None
        print("警告: speechmetrics未安装，STOI/SISDR评分将不可用")

try:
    import scoreq
except ImportError:
    scoreq = None
    print("警告: scoreq未安装，Scoreq评分将不可用")

# 导入UTMOS - 路径已在顶部添加
try:
    from utmos_score import UTMOSCore, UTMOS_AVAILABLE
except ImportError as e:
    UTMOS_AVAILABLE = False
    print(f"警告: utmos_score未导入，UTMOS评分将不可用 - {e}")

# 导入 SAM-Audio Judge（恒等口径无参考评分，约 6GB 权重按需加载）
sys.path.insert(0, os.path.join(_ALGORITHMS_DIR, 'sam_judge'))
try:
    from sam_judge_score import SamJudgeScore, SAM_JUDGE_AVAILABLE
except ImportError as e:
    SAM_JUDGE_AVAILABLE = False
    print(f"警告: sam_judge_score未导入，SAM-Audio Judge评分将不可用 - {e}")

# SAM-Audio Judge 四个结果键（模块导入失败时也有定义，final_scores 加权用）
SAM_JUDGE_RESULT_KEYS = ('judge_overall', 'judge_recall', 'judge_precision', 'judge_faithfulness')

# 导入 SNR 成分分析指标（docs/snr_scoring_deploy_plan_v2.md；8391 客户端，无本地权重）
sys.path.insert(0, os.path.join(_ALGORITHMS_DIR, 'snr'))
try:
    from snr_metrics import SnrMetrics
    SNR_METRICS_AVAILABLE = True
except ImportError as e:
    SNR_METRICS_AVAILABLE = False
    print(f"警告: snr_metrics未导入，SNR成分分析指标将不可用 - {e}")

# SNR 成分分析结果键（None 哨兵：0 dB 是合法实测值，不可走 0.0=失败通道；
# 这些键永不进 final_scores 加权——dB 语义混入 0-5 加权均值必然扭曲）
SNR_RESULT_KEYS = ('noise_floor_snr', 'speech_ratio', 'vocals_resid_snr',
                   'vocals_resid_snr_p10', 'resid_energy_share', 'residual_attribution')

try:
    import pesq
    PESQ_AVAILABLE = True
except ImportError:
    PESQ_AVAILABLE = False
    print("警告: pesq模块未安装，PESQ评分将不可用")

try:
    from nisqa.predict import nisqa_predict
    NISQA_AVAILABLE = True
except ImportError as e:
    NISQA_AVAILABLE = False
    print(f"警告: nisqa模块未安装，NISQA评分将不可用 - {e}")

# ModelScope兼容补丁（解决datasets版本兼容性问题）
try:
    import datasets
    if not hasattr(datasets, 'LargeList'):
        class _LargeListStub(list):
            pass
        datasets.LargeList = _LargeListStub
        print("已应用ModelScope兼容补丁 (datasets.LargeList)")
except ImportError:
    pass

# 尝试导入modelscope
try:
    from modelscope import pipeline
    MODELSCOPE_AVAILABLE = True
    print("✓ ModelScope可用")
except ImportError as e:
    MODELSCOPE_AVAILABLE = False
    print(f"警告: modelscope模块未安装或导入失败，TCF评分将不可用 - {e}")

WENET_AVAILABLE = False
try:
    # 路径已在顶部添加
    import wenet
    if hasattr(wenet, 'load_model'):
        # 添加 wenet_local 路径
        sys.path.insert(0, os.path.join(_ALGORITHMS_DIR, 'wenet', 'wenet_local'))
        from wer import wer
        WENET_AVAILABLE = True
    else:
        print("警告: wenet库不完整，WER评分将不可用")
except ImportError as e:
    print(f"警告: wenet模块未安装，WER评分将不可用 - {e}")

# 注意：兼容性补丁已在文件顶部应用，不需要再次导入 app.compat
# 如果之前已成功导入 modelscope，保持 MODELSCOPE_AVAILABLE = True
# 如果之前导入失败，MODELSCOPE_AVAILABLE 已经为 False
if not MODELSCOPE_AVAILABLE:
    print("警告: modelscope模块未安装，音色还原度评分将不可用")


# ============ 全局共享线程池（统一模块，消除多模块独立线程池的资源争用） ============
# 使用importlib加载统一线程池模块，避免多环境sys.path不一致导致的导入失败
_shared_executor = None
def get_shared_executor(max_workers: int = 8) -> ThreadPoolExecutor:
    global _shared_executor
    if _shared_executor is not None:
        return _shared_executor
    try:
        spec = importlib.util.spec_from_file_location(
            "_executor",
            os.path.join(_PROJECT_ROOT, "app", "core", "_executor.py")
        )
        if spec and spec.loader:
            _exec_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(_exec_mod)
            _shared_executor = _exec_mod.get_shared_executor(max_workers=max_workers)
            return _shared_executor
    except Exception:
        pass
    # 回退到本地创建
    _shared_executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix='audiomos_shared')
    return _shared_executor


# ============ 性能监控 ============
class PerformanceTimer:
    """简单的性能计时器"""
    def __init__(self):
        self.timings: Dict[str, List[float]] = {}
        self._lock = threading.Lock()
    
    def record(self, stage: str, elapsed: float):
        """记录耗时"""
        with self._lock:
            if stage not in self.timings:
                self.timings[stage] = []
            self.timings[stage].append(elapsed)
    
    def get_report(self) -> Dict:
        """获取性能报告"""
        report = {}
        with self._lock:
            for stage, times in self.timings.items():
                report[stage] = {
                    "total_sec": round(sum(times), 3),
                    "avg_sec": round(sum(times) / len(times), 3) if times else 0,
                    "count": len(times)
                }
        return report
    
    def reset(self):
        """重置"""
        with self._lock:
            self.timings.clear()


# 全局计时器
perf_timer = PerformanceTimer()


def timed_execution(stage_name: str):
    """执行时间装饰器"""
    def decorator(func):
        def wrapper(*args, **kwargs):
            start = time.time()
            result = func(*args, **kwargs)
            elapsed = time.time() - start
            perf_timer.record(stage_name, elapsed)
            return result
        return wrapper
    return decorator


# ============ 基于内容匹配的参考文件查找（带缓存，消除重复DTW扫描） ============

# 进程级匹配结果缓存：{(input_wav_file_abs, ref_dir_abs): (ref_file, match_info)}
# 同一文件在同一评分任务中被 RefScore/WER/TCF 多次调用时，只跑一次DTW
_ref_match_cache = {}
_ref_match_cache_lock = threading.Lock()

# 参考匹配快速路径监控统计
# 跟踪正则快速路径命中/回退DTW的比例，用于性能监控
_ref_match_stats = {
    'regex_hit': 0,       # 正则快速路径命中（免DTW）
    'regex_miss': 0,      # 正则未命中，需回退DTW
    'dtw_triggered': 0,   # 实际触发DTW的次数
    'dtw_success': 0,     # DTW匹配成功
    'dtw_failed': 0,      # DTW匹配失败
}
_ref_match_stats_lock = threading.Lock()


def get_ref_match_stats() -> dict:
    """获取参考匹配快速路径命中统计（用于性能监控）"""
    with _ref_match_stats_lock:
        return dict(_ref_match_stats)


def reset_ref_match_stats():
    """重置参考匹配统计"""
    with _ref_match_stats_lock:
        _ref_match_stats.update({k: 0 for k in _ref_match_stats})

def get_ref_file_by_content(input_wav_file, ref_dir, use_cache=True):
    """
    使用DTW+嵌入匹配查找对应的参考文件（带缓存，消除重复扫描）。

    Args:
        input_wav_file: 测试音频文件路径
        ref_dir: 参考音频目录
        use_cache: 是否使用缓存（默认True，同一文件二次调用直接返回缓存结果）

    Returns:
        (ref_file_path, match_info) 或 (None, None)
        match_info: {"ref_id": str, "confidence": float, "offset": float, ...}
    """
    input_basename = os.path.basename(input_wav_file)
    input_stem = os.path.splitext(input_basename)[0]

    # 构建缓存键（绝对路径防重复）
    cache_key = None
    if use_cache:
        cache_key = (os.path.abspath(input_wav_file),
                     os.path.abspath(ref_dir) if ref_dir else '')
        with _ref_match_cache_lock:
            if cache_key in _ref_match_cache:
                cached = _ref_match_cache[cache_key]
                logger.debug(f"[参考匹配-缓存命中] {input_basename} -> "
                             f"{os.path.basename(cached[0]) if cached[0] else 'None'}")
                return cached

    # 从切分文件名尾部匹配参考音频名（支持任意参考文件命名）
    # 如 dut_2m_降噪开_我的录音.wav → 查找 ref_dir/我的录音.wav
    # 如 dut_2m_降噪开_ref_001.wav → 查找 ref_dir/ref_001.wav
    # 仅在已注册的参考音频中匹配，未注册的手动放置文件不参与
    if ref_dir and os.path.isdir(ref_dir):
        try:
            from reference_matcher import get_registered_ref_files
            # 仅 speech 类型参考参与人声匹配（音乐参考会被误切分，2026-11）
            ref_files = get_registered_ref_files(ref_dir, audio_type='speech')  # [(filename, abspath)]
            for ref_filename, ref_candidate in ref_files:
                ref_stem = os.path.splitext(ref_filename)[0]
                if input_stem.endswith('_' + ref_stem) or input_stem.endswith('-' + ref_stem) or input_stem == ref_stem:
                    if os.path.exists(ref_candidate):
                        logger.info(f"[参考匹配-切分映射] {input_basename} -> {ref_filename}")
                        with _ref_match_stats_lock:
                            _ref_match_stats['regex_hit'] += 1
                        result = (ref_candidate, {"method": "split_mapping", "ref_name": ref_filename})
                        if use_cache and cache_key:
                            with _ref_match_cache_lock:
                                _ref_match_cache[cache_key] = result
                        return result
        except Exception as e:
            logger.debug(f"[参考匹配] 扫描参考目录异常: {e}")

    # 文件名后缀匹配未命中 → 记录统计，准备回退到DTW
    with _ref_match_stats_lock:
        _ref_match_stats['regex_miss'] += 1
    logger.warning(f"[参考匹配] 文件名 '{input_basename}' 未匹配到参考目录中的任何文件，"
                   f"即将回退到全范围DTW扫描（耗时操作）")

    # 优化版多级回退匹配（DTW全范围扫描，耗时操作）
    with _ref_match_stats_lock:
        _ref_match_stats['dtw_triggered'] += 1
    try:
        from matching_optimizer import OptimizedMatcher

        opt_matcher = OptimizedMatcher(ref_dir=ref_dir)
        match_result = opt_matcher.match_with_fallback(input_wav_file)

        if match_result["matched"] and match_result["ref_file"]:
            ref_file = match_result["ref_file"]
            ref_name = match_result.get("ref_name", os.path.basename(ref_file))
            method = match_result["method"]
            confidence = match_result["confidence"]
            offset = match_result["offset"]
            snr = match_result.get("snr", 0)

            logger.info(f"[参考匹配-优化] ✓ 优化匹配成功: {input_basename} -> {ref_name} "
                        f"(method={method}, confidence={confidence:.3f}, "
                        f"offset={offset:.2f}s, snr={snr:.1f}dB)")
            with _ref_match_stats_lock:
                _ref_match_stats['dtw_success'] += 1
            result = (ref_file, {
                "method": f"optimized_{method}",
                "ref_name": ref_name,
                "confidence": confidence,
                "offset": offset,
                "snr": snr,
                "detail": match_result.get("detail", {})
            })
            if use_cache and cache_key:
                with _ref_match_cache_lock:
                    _ref_match_cache[cache_key] = result
            return result
        else:
            logger.warning(f"[参考匹配-优化] ✗ 优化匹配也失败: {input_basename}")
            with _ref_match_stats_lock:
                _ref_match_stats['dtw_failed'] += 1
    except ImportError as e:
        logger.debug(f"[参考匹配-优化] 优化匹配模块不可用: {e}")
    except Exception as e:
        logger.error(f"[参考匹配-优化] 优化匹配异常: {e}")

    result = (None, None)
    if use_cache and cache_key:
        with _ref_match_cache_lock:
            _ref_match_cache[cache_key] = result  # 缓存失败结果，避免重试
    return result


def get_ref_ground_truth_text(ref_dir: str, ref_filename: str) -> Optional[str]:
    """
    从参考音频元数据中获取ground truth文本（用于WER计算）

    Args:
        ref_dir: 参考音频目录
        ref_filename: 参考音频文件名

    Returns:
        ground truth文本或None
    """
    import json
    metadata_file = os.path.join(ref_dir, ".metadata.json")
    if not os.path.exists(metadata_file):
        return None

    try:
        with open(metadata_file, 'r', encoding='utf-8') as f:
            metadata = json.load(f)

        audios = metadata.get("audios", {})
        for audio_id, info in audios.items():
            if info.get("filename") == ref_filename:
                gt_text = info.get("ground_truth_text")
                if gt_text:
                    logger.debug(f"[WER文本] 从元数据获取ground truth: {ref_filename} -> {gt_text[:30]}...")
                    return gt_text
    except Exception as e:
        logger.warning(f"[WER文本] 读取元数据失败: {e}")

    # 回退到硬编码的默认文本（兼容旧模式）
    fallback_texts = {
        'ref_001.wav': '他为儿子买了一整根甘蔗市区的停车收费将大幅提高他醒来后发现自己脸上有黑眼圈',
        'ref_002.wav': '大风刮倒了一处在建厂房姚大爷觉得车夫的想法蛮有道理汹涌的河水顺利而下流的很快',
        'ref_003.wav': '坚持终于让他有所收获据说这是当地最古老的小区你就是那个爱打篮球的人',
        'ref_004.wav': '总理对任何事情都要刨根问底渐渐的他还真就睡着了这身衣服就像被大雨淋过似的'
    }
    return fallback_texts.get(ref_filename)


# ============ 音频缓存 ============
class AudioCache:
    """音频文件缓存"""
    def __init__(self, max_size: int = 100):
        self.max_size = max_size
        self._cache: Dict[str, Tuple[np.ndarray, int]] = {}
        self._access_order: List[str] = []
        self._lock = threading.Lock()
    
    def get(self, file_path: str) -> Optional[Tuple[np.ndarray, int]]:
        """获取缓存的音频"""
        with self._lock:
            if file_path in self._cache:
                # 更新访问顺序
                self._access_order.remove(file_path)
                self._access_order.append(file_path)
                return self._cache[file_path]
            return None
    
    def put(self, file_path: str, audio: np.ndarray, sr: int):
        """缓存音频"""
        with self._lock:
            if file_path in self._cache:
                self._access_order.remove(file_path)
            elif len(self._cache) >= self.max_size:
                # LRU淘汰
                oldest = self._access_order.pop(0)
                del self._cache[oldest]
            
            self._cache[file_path] = (audio.copy(), sr)
            self._access_order.append(file_path)
    
    def clear(self):
        """清空缓存"""
        with self._lock:
            self._cache.clear()
            self._access_order.clear()


# 全局音频缓存
audio_cache = AudioCache(max_size=50)


def preload_audio_cache(file_paths: List[str], sr: int = 16000):
    """
    预热音频缓存：在评分开始前将所有音频加载到缓存
    避免各评分模块重复读盘+重采样
    """
    count = 0
    for fp in file_paths:
        try:
            if os.path.exists(fp):
                load_audio_cached(fp, sr=sr)
                count += 1
        except Exception:
            pass
    if count > 0:
        logger.debug(f"[音频缓存] 预热完成: {count}/{len(file_paths)} 个文件")


def clear_audio_cache():
    """清空音频缓存（新任务开始时调用）"""
    audio_cache.clear()


def load_audio_cached(file_path: str, sr: int = None) -> Tuple[np.ndarray, int]:
    """带缓存的音频加载"""
    cache_key = f"{file_path}_{sr}"
    cached = audio_cache.get(cache_key)
    if cached is not None:
        return cached
    
    audio, orig_sr = sf.read(file_path)
    if len(audio.shape) > 1:
        audio = audio[:, 0]  # 取第一个声道
    
    if sr is not None and orig_sr != sr:
        audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=sr)
        orig_sr = sr
    
    audio_cache.put(cache_key, audio, orig_sr)
    return audio, orig_sr


# ============ 优化的MOS计算类 ============

class DNSMOScore:
    """优化的DNSMOS评分"""

    def __init__(self) -> None:
        import time
        print("\n[DNSMOS] 初始化DNSMOS模型...")
        start_time = time.time()
        
        # 获取项目根目录
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        # 优先检查 models/dnsmos/，然后检查 app/algorithms/dnsmos/
        p808_model_path = os.path.join(project_root, 'models', 'dnsmos', 'DNSMOS', 'model_v8.onnx')
        primary_model_path = os.path.join(project_root, 'models', 'dnsmos', 'pDNSMOS', 'sig_bak_ovr.onnx')
        
        print(f"[DNSMOS] 检查模型路径...")
        print(f"  项目模型路径: {os.path.join(project_root, 'models', 'dnsmos')}")
        
        if not os.path.exists(p808_model_path):
            print(f"  ⚠ 项目路径不存在，尝试备用路径...")
            p808_model_path = os.path.join(project_root, 'app', 'algorithms', 'dnsmos', 'DNSMOS', 'model_v8.onnx')
            primary_model_path = os.path.join(project_root, 'app', 'algorithms', 'dnsmos', 'pDNSMOS', 'sig_bak_ovr.onnx')
            print(f"  备用路径: {os.path.join(project_root, 'app', 'algorithms', 'dnsmos')}")
        
        # 检查模型文件是否存在
        if not os.path.exists(primary_model_path):
            raise FileNotFoundError(f"DNSMOS Primary模型未找到: {primary_model_path}")
        if not os.path.exists(p808_model_path):
            raise FileNotFoundError(f"DNSMOS P808模型未找到: {p808_model_path}")
        
        print(f"  ✓ Primary模型: {primary_model_path}")
        print(f"  ✓ P808模型: {p808_model_path}")
        
        # 使用CUDA加速
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if cuda.is_available() else ['CPUExecutionProvider']
        print(f"[DNSMOS] 使用ONNX Runtime providers: {providers}")
        
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.intra_op_num_threads = 4
        
        print(f"[DNSMOS] 加载ONNX模型...")
        load_start = time.time()
        self.onnx_sess = ort.InferenceSession(primary_model_path, sess_options=sess_options, providers=providers)
        self.p808_onnx_sess = ort.InferenceSession(p808_model_path, sess_options=sess_options, providers=providers)
        load_time = time.time() - load_start
        
        self.INPUT_LENGTH = 9.01
        self.SAMPLING_RATE = 16000
        
        init_time = time.time() - start_time
        print(f"[DNSMOS] 模型初始化完成 (耗时: {init_time:.2f}s)")
        print(f"  ✓ DNSMOS评分器就绪")
    
    @staticmethod
    def __audio_melspec(audio, n_mels=120, frame_size=320, hop_length=160, sr=16000, to_db=True):
        mel_spec = librosa.feature.melspectrogram(
            y=audio, sr=sr, n_fft=frame_size + 1, 
            hop_length=hop_length, n_mels=n_mels
        )
        if to_db:
            mel_spec = (librosa.power_to_db(mel_spec, ref=np.max) + 40) / 40
        return mel_spec.T
    
    @staticmethod
    def __get_polyfit_val(sig, bak, ovr, is_personalized_MOS):
        if is_personalized_MOS:
            p_ovr = np.poly1d([-0.00533021, 0.005101, 1.18058466, -0.11236046])
            p_sig = np.poly1d([-0.01019296, 0.02751166, 1.19576786, -0.24348726])
            p_bak = np.poly1d([-0.04976499, 0.44276479, -0.1644611, 0.96883132])
        else:
            p_ovr = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
            p_sig = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
            p_bak = np.poly1d([-0.13166888, 1.60915514, -0.39604546])
        
        return p_sig(sig), p_bak(bak), p_ovr(ovr)
    
    def _load_and_prepare_audio(self, fpath):
        """加载并准备音频（使用缓存，避免重复I/O）"""
        # 使用缓存加载，sr=16000 直接返回重采样后的数据
        audio, fs = load_audio_cached(fpath, sr=self.SAMPLING_RATE)

        len_samples = int(self.INPUT_LENGTH * fs)
        while len(audio) < len_samples:
            audio = np.append(audio, audio)

        num_hops = int(np.floor(len(audio) / fs) - self.INPUT_LENGTH) + 1
        return audio, len_samples, num_hops

    def _run_segment_sequential(self, audio, len_samples, num_hops,
                                is_personalized_MOS=None):
        """逐段串行推理（回退模式）"""
        hop_len_samples = int(self.SAMPLING_RATE)
        predicted_mos_sig_seg = []
        predicted_mos_bak_seg = []
        predicted_mos_ovr_seg = []
        predicted_p808_mos = []

        for idx in range(num_hops):
            audio_seg = audio[int(idx * hop_len_samples): int((idx + self.INPUT_LENGTH) * hop_len_samples)]
            if len(audio_seg) < len_samples:
                continue

            input_features = np.array(audio_seg).astype('float32')[np.newaxis, :]
            p808_input_features = np.array(self.__audio_melspec(audio=audio_seg[:-160])).astype('float32')[np.newaxis, :, :]

            p808_mos = self.p808_onnx_sess.run(None, {'input_1': p808_input_features})[0][0][0]
            mos_sig_raw, mos_bak_raw, mos_ovr_raw = self.onnx_sess.run(None, {'input_1': input_features})[0][0]
            mos_sig, mos_bak, mos_ovr = self.__get_polyfit_val(mos_sig_raw, mos_bak_raw, mos_ovr_raw, is_personalized_MOS)

            predicted_mos_sig_seg.append(mos_sig)
            predicted_mos_bak_seg.append(mos_bak)
            predicted_mos_ovr_seg.append(mos_ovr)
            predicted_p808_mos.append(p808_mos)

        return predicted_mos_sig_seg, predicted_mos_bak_seg, predicted_mos_ovr_seg, predicted_p808_mos

    def _run_segment_batch(self, audio, len_samples, num_hops,
                           is_personalized_MOS=None):
        """
        批处理模式: 收集所有段→一次ONNX推理
        消除Python循环中N次ONNX Runtime调用的框架开销
        """
        hop_len_samples = int(self.SAMPLING_RATE)

        # 收集所有段的输入张量
        all_audio_segs = []
        all_p808_segs = []
        valid_indices = []
        for idx in range(num_hops):
            audio_seg = audio[int(idx * hop_len_samples): int((idx + self.INPUT_LENGTH) * hop_len_samples)]
            if len(audio_seg) < len_samples:
                continue
            all_audio_segs.append(np.array(audio_seg).astype('float32'))
            all_p808_segs.append(
                np.array(self.__audio_melspec(audio=audio_seg[:-160])).astype('float32')
            )
            valid_indices.append(idx)

        if not valid_indices:
            return [], [], [], []

        try:
            # 堆叠为batch: [N, L] 和 [N, T, n_mels]
            batch_input = np.stack(all_audio_segs)       # [N, 144160]
            batch_p808 = np.stack(all_p808_segs)          # [N, T, 120]

            # 一次ONNX推理全部段
            p808_out = self.p808_onnx_sess.run(None, {'input_1': batch_p808})[0]
            primary_out = self.onnx_sess.run(None, {'input_1': batch_input})[0]

            # 解析输出
            N = len(valid_indices)
            # p808_out shape: [N, 1, 1] 或 [N, 1]; 提取标量
            if p808_out.ndim == 3:
                p808_mos_all = p808_out[:, 0, 0]
            elif p808_out.ndim == 2:
                p808_mos_all = p808_out[:, 0]
            else:
                p808_mos_all = p808_out.flatten()

            # primary_out shape: [N, 3] (sig, bak, ovr)
            mos_sig_raw_all = primary_out[:, 0]
            mos_bak_raw_all = primary_out[:, 1]
            mos_ovr_raw_all = primary_out[:, 2]

            # 逐段应用polyfit（矢量化的poly1d操作）
            predicted_mos_sig_seg = []
            predicted_mos_bak_seg = []
            predicted_mos_ovr_seg = []
            predicted_p808_mos = []
            for i in range(N):
                mos_sig, mos_bak, mos_ovr = self.__get_polyfit_val(
                    mos_sig_raw_all[i], mos_bak_raw_all[i], mos_ovr_raw_all[i],
                    is_personalized_MOS
                )
                predicted_mos_sig_seg.append(mos_sig)
                predicted_mos_bak_seg.append(mos_bak)
                predicted_mos_ovr_seg.append(mos_ovr)
                predicted_p808_mos.append(float(p808_mos_all[i]))

            logger.debug(f"[DNSMOS批处理] 批大小={N}, 各段均已批处理推理")
            return predicted_mos_sig_seg, predicted_mos_bak_seg, predicted_mos_ovr_seg, predicted_p808_mos

        except Exception as batch_err:
            # batch推理失败（如模型固定batch dim=1），回退到逐段串行
            logger.debug(f"[DNSMOS批处理] 批处理失败({batch_err})，回退到串行模式")
            return self._run_segment_sequential(audio, len_samples, num_hops, is_personalized_MOS)

    @timed_execution("dnsmos")
    def get_mos(self, file_list):
        """计算dnsmos - 批处理+自动回退"""
        file_num = len(file_list)
        ovrl = [0.0 for _ in range(file_num)]
        sig = [0.0 for _ in range(file_num)]
        bak = [0.0 for _ in range(file_num)]
        p808mos = [0.0 for _ in range(file_num)]

        for file_index, clip in enumerate(file_list):
            try:
                audio, len_samples, num_hops = self._load_and_prepare_audio(clip)
                # 优先批处理，自动回退串行
                sig_seg, bak_seg, ovr_seg, p808_seg = self._run_segment_batch(
                    audio, len_samples, num_hops
                )
                ovrl[file_index] = float(np.mean(ovr_seg)) if ovr_seg else 0.0
                sig[file_index] = float(np.mean(sig_seg)) if sig_seg else 0.0
                bak[file_index] = float(np.mean(bak_seg)) if bak_seg else 0.0
                p808mos[file_index] = float(np.mean(p808_seg)) if p808_seg else 0.0
            except Exception as e:
                print(f"DNSMOS计算失败 {clip}: {e}")

        return {'OVRL': ovrl, 'SIG': sig, 'BAK': bak, 'P808_MOS': p808mos}


# DNSMOS-C / DNSMOSPro 子指标配置：(选择键, 模型根目录, checkpoint 子目录)
# 每个模型按训练数据集暴露 3 个 checkpoint，共 6 个无参考 MOS 子指标。
DNSMOSC_PRO_VARIANTS = [
    ('dnsmosc_nisqa',     'DNSMOS-C', 'NISQA'),
    ('dnsmosc_bvcc',      'DNSMOS-C', 'BVCC'),
    ('dnsmosc_tencent',   'DNSMOS-C', 'Tencent'),
    ('dnsmospro_nisqa',   'DNSMOSPro', 'NISQA'),
    ('dnsmospro_bvcc',    'DNSMOSPro', 'BVCC'),
    ('dnsmospro_vcc2018', 'DNSMOSPro', 'VCC2018'),
]

# 默认勾选的 DNSMOS-C/Pro 子键（2026-12-11 收敛：拾音器实验补测 |r|——
# dnsmospro_bvcc 0.833 为全场第二强单指标，默认保留；
# 其余 5 个 |r| 0.37~0.61 低于现有默认集中位数，改为显式勾选，
# 与前端 MOS_DEFAULT_METRICS 口径一致；横向对比/交叉验证场景手动勾选。）
DNSMOSC_PRO_DEFAULT_KEYS = ['dnsmospro_bvcc']

# 所有无参考指标键（含 DNSMOS-C / DNSMOSPro 子指标），用于 compute_mos_scores 入口过滤
NO_REF_METRICS = ['dnsmos', 'nisqa', 'scoreq', 'utmos', 'sam_judge', 'snr_metrics'] + [v[0] for v in DNSMOSC_PRO_VARIANTS]

# ── 客观指标可靠度表（用于最终分加权，而非等权均值）──────────────────
# 来源：主观听音试验「工业拾音器拾音对比--人声」(mos_ref, N=8 条件) 中各客观指标
# 与主观 MOS 均值的 |Pearson r|。计算指标可由用户自由勾选子集，运行时仅对
# 「已选中且该文件实际产出非0值」的指标做可靠度归一化加权，缺哪个就剔除哪个。
# 设计要点：
#   - 负相关指标(utmos/dis_pred/SIG/col_pred)采用「低权重计入」：保留其微小贡献、
#     不翻转方向、不剔除，按可靠度自然压到接近 0，避免小样本噪声被翻转放大。
#   - PESQ 在「实地录制、同内容不同源」场景原理性失效(r≈0.09)，给最低可靠度；
#     其低相关不是代码 bug(匹配本身正确)，故不改匹配管线，仅在此降权。
#   - DNSMOS-C / DNSMOSPro 子指标已补测（同实验 N=8 条件相关性），见各键注释。
METRIC_RELIABILITY: Dict[str, float] = {
    # DNSMOS 系（背景噪声/整体质量维度，相关性最高）
    'BAK':       0.949,
    'OVRL':      0.746,
    'P808_MOS':  0.840,
    'SIG':       0.143,   # 负相关，低权重计入
    # NISQA 系
    'noi_pred':  0.869,
    'loud_pred': 0.624,
    'mos_pred':  0.482,
    'dis_pred':  0.439,   # 负相关，低权重计入
    'col_pred':  0.055,   # 负相关，低权重计入
    # 无参考单值
    'scoreq':    0.698,
    'utmos':     0.220,   # 负相关，低权重计入
    # SAM-Audio Judge（恒等口径）——2026-12-02 已实测补测（拾音器实验 6 听音人 × 8 条件）：
    # overall r=+0.12 / recall r=+0.21 / precision r=-0.30 / faithfulness r=+0.43，
    # 全部不显著（p>0.17），且音量归一化后 overall 反转为负相关。
    # 根因：恒等口径衡量「像不像理想的语音提取结果」，合成/TTS 音频虚高（clean.wav 得 5.12）、
    # 真实录音因环境噪底被系统性低估（ref_001 得 1.34）。已于前端下线（2026-12-02），
    # 不再计入综合分加权；后端管线保留，语音分离/降噪 A/B 场景可经 API 显式勾选。
    'judge_overall':      0.0,
    'judge_recall':       0.0,
    'judge_precision':    0.0,
    'judge_faithfulness': 0.0,
    # 有参考（实地录制场景普遍不适用的侵入式指标）
    'pesq':      0.086,
    'STOI':      0.588,
    'SISDR':     0.495,
    'tcf':       0.245,
    # WER/WCORR 在本实验近常量(无区分度)，给低可靠度；值>0 才计入的规则保留
    'wer':       0.100,
    'wcorr':     0.100,
    # DNSMOS-C / DNSMOSPro 子指标（实测补测，来源同上 N=8 条件相关性）
    'dnsmosc_nisqa':     0.570,
    'dnsmosc_bvcc':      0.608,
    'dnsmosc_tencent':   0.402,
    'dnsmospro_nisqa':   0.594,
    'dnsmospro_bvcc':    0.833,
    'dnsmospro_vcc2018': 0.374,
}
# 未列入表的指标兜底可靠度（保持向后兼容：新指标不至于被完全忽略）
METRIC_RELIABILITY_DEFAULT = 0.5


def _weighted_mean(pairs: List[Tuple[float, float]]) -> float:
    """对 (score, weight) 列表做归一化加权均值；权重全 0 时退化为等权均值。"""
    if not pairs:
        return 0.0
    scores = np.array([p[0] for p in pairs], dtype=float)
    weights = np.array([p[1] for p in pairs], dtype=float)
    total = float(weights.sum())
    if total <= 0:
        return float(np.mean(scores))
    return float(np.sum(scores * weights) / total)


class DnsmosCProScore:
    """DNSMOS-C / DNSMOSPro 评分（torch.jit 脚本化模型）

    两个模型结构同源：输入 16kHz 单声道音频裁剪/补齐到 10s，经 STFT(log 幅度)
    后输入 CNN，输出高斯分布 (mean, variance)；mean 即标量 MOS(1~5)。
    本类只上报 mean（不上报 variance）。

    与现有 DNSMOScore(ONNX) 的差异：本类用 torch.jit.load 直接加载脚本化模型，
    无需 gin-config，无需重建网络。
    """

    SR = 16000
    INPUT_SAMPLES = 160_000  # 10s @16kHz

    def __init__(self, variant: str, ckpt_root: str, ckpt_subdir: str) -> None:
        import time
        print(f"\n[{variant}] 初始化模型 ({ckpt_root}/{ckpt_subdir})...")
        start_time = time.time()

        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        model_path = os.path.join(project_root, 'models', ckpt_root, ckpt_subdir, 'model_best.pt')

        print(f"[{variant}] 模型路径: {model_path}")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"{variant} 模型未找到: {model_path}")

        # CUDA 加速（沿用项目现有 torch.cuda 判断）
        device = torch.device('cuda' if cuda.is_available() else 'cpu')
        print(f"[{variant}] 使用设备: {device}")

        self.device = device
        self.variant = variant
        self.model = torch.jit.load(model_path, map_location='cpu').to(device).eval()

        init_time = time.time() - start_time
        print(f"[{variant}] 模型初始化完成 (耗时: {init_time:.2f}s)")

    @staticmethod
    def _stft(samples: np.ndarray,
              win_length: int = 320, hop_length: int = 160, n_fft: int = 320,
              use_log: bool = True, use_magnitude: bool = True) -> np.ndarray:
        """STFT → log 幅度谱，移植自源码 utils.stft（训练默认参数）。"""
        if use_log and not use_magnitude:
            raise ValueError('Log is only available if the magnitude is to be computed.')
        spec = librosa.stft(y=samples, win_length=win_length,
                            hop_length=hop_length, n_fft=n_fft)
        spec = spec.T
        if use_magnitude:
            spec = np.abs(spec)
        if use_log:
            spec = np.clip(spec, 10 ** (-7), 10 ** 7)
            spec = np.log10(spec)
        return spec

    @staticmethod
    def _repetitive_crop(samples: np.ndarray, length: int) -> np.ndarray:
        """重复填充至指定长度（短音频重复自身），移植自源码 Audio.repetitive_crop。"""
        new_samples = samples
        while len(new_samples) < length:
            new_samples = np.concatenate((new_samples, new_samples))
        return new_samples[:length]

    def _predict_one(self, file_path: str) -> float:
        """单文件推理，返回 MOS mean。"""
        # 复用全局音频缓存（已处理多声道取首声道 + 重采样到 16kHz）
        audio, _ = load_audio_cached(file_path, sr=self.SR)
        audio = np.asarray(audio, dtype=np.float32)
        audio = self._repetitive_crop(audio, self.INPUT_SAMPLES)

        spec = self._stft(audio)
        spec_t = torch.from_numpy(spec).float().to(self.device)[None, None, ...]  # [1,1,T,F]

        with torch.no_grad():
            output = self.model(spec_t)
        pred = output[-1] if isinstance(output, tuple) else output
        pred = pred.squeeze().detach().cpu().numpy()
        return float(pred[0])  # mean（predictions[:,0]）

    @timed_execution("dnsmosc_pro")
    def get_mos(self, file_list) -> dict:
        """计算单个子指标 - 使用共享线程池并行多文件。"""
        score_list = [0.0 for _ in range(len(file_list))]

        def process_single(file_path, idx):
            try:
                return idx, self._predict_one(file_path)
            except Exception as e:
                print(f"{self.variant} 计算失败 {file_path}: {e}")
                return idx, 0.0

        executor = get_shared_executor()
        futures = [executor.submit(process_single, f, i) for i, f in enumerate(file_list)]
        for future in futures:
            idx, score = future.result()
            score_list[idx] = score

        return {self.variant: score_list}


class NisqaMosScore:
    """优化的NISQA评分"""

    def __init__(self):
        import time
        print("\n[NISQA] 初始化NISQA模型...")
        start_time = time.time()
        
        if not NISQA_AVAILABLE:
            raise ImportError("nisqa未安装")
        
        # 获取项目根目录
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        
        # 检查模型路径
        model_path_project = os.path.join(project_root, 'models', 'nisqa', 'weights', 'nisqa_3000.tar')
        model_path_algo = os.path.join(project_root, 'app', 'algorithms', 'nisqa', 'weights', 'nisqa_3000.tar')
        
        print(f"[NISQA] 检查模型路径...")
        if os.path.exists(model_path_project):
            self.nisqa_model = model_path_project
            print(f"  ✓ 使用项目路径模型: {model_path_project}")
        elif os.path.exists(model_path_algo):
            self.nisqa_model = model_path_algo
            print(f"  ✓ 使用算法路径模型: {model_path_algo}")
        else:
            # 使用默认文件名，让nisqa自己查找
            self.nisqa_model = 'nisqa_3000.tar'
            print(f"  ⚠ 本地模型未找到，使用默认配置: {self.nisqa_model}")
        
        self.nisqa_mode = "predict_list"
        
        init_time = time.time() - start_time
        print(f"[NISQA] 模型初始化完成 (耗时: {init_time:.2f}s)")
        print(f"  ✓ NISQA评分器就绪")
    
    @timed_execution("nisqa")
    def get_mos(self, file_dir_list) -> dict:
        """计算nisqa分 - 使用列表模式批量处理"""
        file_num = len(file_dir_list)
        
        # 使用predict_list模式一次性处理所有文件
        nisqa_prediction = nisqa_predict(
            mode=self.nisqa_mode,
            deg_list=file_dir_list,
            model=self.nisqa_model,
            bs=10,  # 增加batch size
            num_workers=0  # 使用主进程加载（多线程环境下num_workers>0会死锁）
        )
        
        ret = nisqa_prediction.to_dict(orient='list')
        ret.pop("deg", None)
        
        # 验证输出长度
        for k, v in ret.items():
            if len(v) != file_num:
                print(f"Length of {k}: {len(v)} does not match input length {file_num}")
                if len(v) < file_num:
                    v.extend([0.0] * (file_num - len(v)))
                else:
                    v = v[:file_num]
                ret[k] = v
        
        return ret


class ScoreqScore:
    """优化的Scoreq评分"""

    # 本地模型目录（与DNSMOS同模式，优先于 ~/.cache/scoreq/）
    _LOCAL_MODEL_DIR = os.path.join(_PROJECT_ROOT, 'models', 'scoreq', 'onnx')

    @classmethod
    def _local_model_path(cls, data_domain, mode):
        """返回本地模型路径；不存在或文件过小（下载残片）则返回None"""
        domain_part = 'telephone' if data_domain == 'natural' else 'synthetic'
        mode_part = 'adapt_nr' if mode == 'nr' else 'fixed_nmr'
        path = os.path.join(cls._LOCAL_MODEL_DIR, f"{mode_part}_{domain_part}.onnx")
        # 完整模型约378MB，小于100MB视为下载中断的残片
        if os.path.exists(path) and os.path.getsize(path) > 100 * 1024 * 1024:
            return path
        return None

    def __init__(self, data_domain='natural', mode='nr'):
        if scoreq is None:
            raise ImportError("scoreq未安装")
        # 优先使用本地 models/scoreq/onnx/ 下的模型，绕过 ~/.cache/scoreq/ 下载缓存
        local_path = self._local_model_path(data_domain, mode)
        if local_path:
            import onnxruntime as _ort
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if cuda.is_available() else ['CPUExecutionProvider']
            self.session = _ort.InferenceSession(local_path, providers=providers)
            # scoreq包的predict逻辑只依赖session和load_processing，直接注入
            self.pred_mos_ins = scoreq.Scoreq.__new__(scoreq.Scoreq)
            self.pred_mos_ins.data_domain = data_domain
            self.pred_mos_ins.mode = mode
            self.pred_mos_ins.use_onnx = True
            self.pred_mos_ins.model = None
            self.pred_mos_ins.session = self.session
            self.pred_mos_ins.device = self.session.get_providers()[0]
            print(f"[Scoreq] 使用本地模型: {local_path}")
        else:
            self.pred_mos_ins = scoreq.Scoreq(data_domain=data_domain, mode=mode)
    
    @timed_execution("scoreq")
    def get_mos(self, file_dir_list):
        """计算scoreq分 - 使用共享线程池并行"""
        score_list = [0.0 for _ in range(len(file_dir_list))]

        def process_single(file_path, idx):
            try:
                return idx, self.pred_mos_ins.predict(file_path)
            except Exception as e:
                print(f"Scoreq计算失败 {file_path}: {e}")
                return idx, 0.0

        # 使用全局共享线程池（复用，避免每次创建销毁）
        executor = get_shared_executor()
        futures = [executor.submit(process_single, f, i) for i, f in enumerate(file_dir_list)]
        for future in futures:
            idx, score = future.result()
            score_list[idx] = score

        return {"scoreq": score_list}


class RefScore:
    """优化的带参考评分"""
    
    def __init__(self):
        if speechmetrics is None:
            raise ImportError("speechmetrics未安装")
        self.metrics = speechmetrics.load(["stoi", "sisdr"])
    
    @staticmethod
    def get_ref_file(input_wav_file, ref_dir):
        """获取参考文件 - 支持多种匹配方式（含内容匹配）"""
        # 先尝试内容增强匹配（包含文件名匹配和指纹匹配）
        ref_file, match_info = get_ref_file_by_content(input_wav_file, ref_dir)
        if ref_file is not None:
            logger.info(f"[RefScore] 匹配参考文件(方法={match_info.get('method')}): "
                         f"{os.path.basename(input_wav_file)} -> {os.path.basename(ref_file)}")
            return ref_file
        return None

    @timed_execution("ref_score")
    def get_mos(self, file_list, ref_dir):
        """计算stoi、sisdr、pesq分 — 多文件并行"""
        file_num = len(file_list)
        STOI = [0.0 for _ in range(file_num)]
        SISDR = [0.0 for _ in range(file_num)]
        PESQ = [0.0 for _ in range(file_num)]

        logger.info(f"\n[RefScore] 开始计算参考相关指标，文件数: {file_num}")
        logger.info(f"[RefScore] 参考音频目录: {ref_dir}")

        if not os.path.exists(ref_dir):
            logger.warning(f"[RefScore] ❌ 参考目录不存在: {ref_dir}")
            return {'STOI': STOI, 'SISDR': SISDR, 'pesq': PESQ}

        ref_files = [f for f in os.listdir(ref_dir) if f.endswith(('.wav', '.mp3', '.flac'))]
        logger.info(f"[RefScore] 参考目录中的音频文件: {ref_files}")

        def _process_one_file(file_index: int, file: str) -> tuple:
            """处理单个文件的STOI/SISDR/PESQ"""
            try:
                path_to_reference = self.get_ref_file(file, ref_dir)
                if path_to_reference is None:
                    return file_index, 0.0, 0.0, 0.0

                # stoi + sisdr（speechmetrics内部已优化）
                scores = self.metrics(file, path_to_reference)
                stoi_val = float(scores['stoi'].mean())
                sisdr_val = float(scores['sisdr'].mean())

                # pesq（CPU计算密集，释放GIL，适合线程并行）
                pesq_val = 0.0
                if PESQ_AVAILABLE:
                    est, _ = load_audio_cached(file, sr=16000)
                    ref, _ = load_audio_cached(path_to_reference, sr=16000)
                    rms_ref = np.sqrt(np.mean(ref**2))
                    rms_est = np.sqrt(np.mean(est**2))
                    if rms_est > 0:
                        gain = rms_ref / rms_est
                        est = est * gain
                    pesq_val = float(pesq.pesq(fs=16000, ref=ref, deg=est, mode='wb'))

                return file_index, stoi_val, sisdr_val, pesq_val
            except Exception as e:
                logger.error(f"[RefScore] ❌ {os.path.basename(file)} 计算失败: {e}")
                return file_index, 0.0, 0.0, 0.0

        # 使用共享线程池并行处理所有文件（PESQ是CPU密集但释放GIL，多线程有效）
        ref_executor = get_shared_executor()
        futures = {
            ref_executor.submit(_process_one_file, i, f): i
            for i, f in enumerate(file_list)
        }
        matched_count = 0
        for future in as_completed(futures):
            idx, stoi, sisdr, pesq_val = future.result()
            STOI[idx] = stoi
            SISDR[idx] = sisdr
            PESQ[idx] = pesq_val
            if stoi > 0 or pesq_val > 0:
                matched_count += 1

        logger.info(f"\n[RefScore] 计算完成: {matched_count}/{file_num} 个文件匹配到参考, "
                     f"STOI非零: {sum(1 for s in STOI if s != 0)}, "
                     f"SISDR非零: {sum(1 for s in SISDR if s != 0)}, "
                     f"PESQ非零: {sum(1 for p in PESQ if p != 0)}")
        return {'STOI': STOI, 'SISDR': SISDR, 'pesq': PESQ}


class WerScore:
    """优化的WER评分"""
    
    def __init__(self):
        import time
        print("\n[WeNet] 初始化WeNet模型...")
        start_time = time.time()
        
        if not WENET_AVAILABLE:
            raise ImportError("wenet未安装")
        
        # 项目路径下的模型目录(优先)
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        project_model_path = os.path.join(project_root, "models", "wenet")
        
        # 本地缓存路径(备选)
        local_model_path = os.path.expanduser("~/.wenet/wenetspeech")
        
        print(f"[WeNet] 检查模型路径...")
        print(f"  项目模型路径: {project_model_path}")
        print(f"  本地缓存路径: {local_model_path}")
        
        load_start = time.time()
        # 优先使用项目路径下的模型
        if os.path.exists(project_model_path) and os.path.exists(os.path.join(project_model_path, "final.pt")):
            print(f"  ✓ 找到项目路径模型")
            print(f"[WeNet] 加载模型...")
            self.model = wenet.load_model(project_model_path)
            load_time = time.time() - load_start
            print(f"  ✓ 模型加载完成 (耗时: {load_time:.2f}s)")
        elif os.path.exists(local_model_path):
            print(f"  ✓ 找到本地缓存模型")
            print(f"[WeNet] 加载模型...")
            self.model = wenet.load_model(local_model_path)
            load_time = time.time() - load_start
            print(f"  ✓ 模型加载完成 (耗时: {load_time:.2f}s)")
        else:
            print(f"  ⚠ 本地模型未找到，将从网络下载...")
            print(f"[WeNet] 下载并加载模型...")
            self.model = wenet.load_model("wenetspeech")
            load_time = time.time() - load_start
            print(f"  ✓ 模型下载并加载完成 (耗时: {load_time:.2f}s)")
        
        init_time = time.time() - start_time
        print(f"[WeNet] 模型初始化完成 (总耗时: {init_time:.2f}s)")
        print(f"  ✓ WeNet语音识别器就绪")
    
    def __get_ref_gt_text(self, input_wav_file, ref_dir=None):
        """获取参考文本 - 优先从元数据获取，回退到硬编码默认值"""
        # 先尝试从参考音频匹配获取文本
        if ref_dir:
            ref_file, match_info = get_ref_file_by_content(input_wav_file, ref_dir)
            if ref_file:
                ref_filename = os.path.basename(ref_file)
                gt_text = get_ref_ground_truth_text(ref_dir, ref_filename)
                if gt_text:
                    logger.info(f"[WER] 获取ground truth文本: {ref_filename} -> {gt_text[:30]}...")
                    return gt_text

        # 回退到硬编码默认文本
        fallback_texts = {
            '001': '他为儿子买了一整根甘蔗市区的停车收费将大幅提高他醒来后发现自己脸上有黑眼圈',
            '002': '大风刮倒了一处在建厂房姚大爷觉得车夫的想法蛮有道理汹涌的河水顺利而下流的很快',
            '003': '坚持终于让他有所收获据说这是当地最古老的小区你就是那个爱打篮球的人',
            '004': '总理对任何事情都要刨根问底渐渐的他还真就睡着了这身衣服就像被大雨淋过似的'
        }
        input_file_name = os.path.basename(input_wav_file).removesuffix('.wav')
        suffix = input_file_name[-3:]
        text = fallback_texts.get(suffix)
        if text:
            logger.debug(f"[WER] 使用硬编码ground truth: suffix={suffix}")
        else:
            logger.warning(f"[WER] 未找到ground truth文本 for {input_wav_file}，WER将返回0")
        return text
    
    @timed_execution("wer")
    def get_wer(self, file_dir_list, ref_dir=None, precomputed_wer: Optional[Dict[str, Tuple[float, float]]] = None):
        """计算wer - 多文件并行转写

        Args:
            precomputed_wer: 本任务预检测阶段产出的 WER 缓存 {ref_name: (wer, wcorr)}。
                传入时按任务隔离读取，避免多任务并发时全局缓存相互污染。
        """
        file_num = len(file_dir_list)
        wer_data = [0.0 for _ in range(file_num)]
        wcorr = [0.0 for _ in range(file_num)]

        # 优先使用按任务传入的 WER 缓存（线程安全，无全局污染）；
        # 未传入时回退到全局缓存（兼容旧调用方，单任务串行场景安全）。
        _precomputed_wer = None
        if precomputed_wer is not None:
            _precomputed_wer = precomputed_wer.get
        else:
            try:
                from segmentation_optimizer import get_wer_from_cache
                _precomputed_wer = get_wer_from_cache
            except ImportError:
                pass

        def _process_one_file(file_index: int, file: str) -> tuple:
            """单个文件的ASR转写+WER计算"""
            try:
                # 先检查是否已有预计算的WER（ASR语义匹配的副产品）
                if _precomputed_wer is not None:
                    file_basename = os.path.basename(file)
                    file_stem = os.path.splitext(file_basename)[0]
                    # 按任务传入的缓存键为「切分文件词干」{test_stem}_{ref_stem}，
                    # 与切分文件名精确一致，可直接精确命中；不再用 ref_name 后缀
                    # 模糊匹配（多个测试音频共享同一参考时会互相覆盖）。
                    if precomputed_wer is not None:
                        cached = precomputed_wer.get(file_stem)
                        if cached is not None:
                            logger.debug(f"[WER-缓存] {file_basename} -> {file_stem}: "
                                        f"WER={cached[0]:.3f}, WCorr={cached[1]:.3f}")
                            return file_index, cached[0], cached[1]
                    else:
                        # 回退全局缓存（旧调用方，键为 ref_name）；保留后缀模糊匹配
                        try:
                            from segmentation_optimizer import _wer_cache as _wc, _wer_cache_lock
                            with _wer_cache_lock:
                                cached_keys = list(_wc.keys())
                        except Exception:
                            cached_keys = None
                        if cached_keys:
                            for ref_name in cached_keys:
                                ref_stem = os.path.splitext(ref_name)[0]
                                if file_stem.endswith('_' + ref_stem) or file_stem.endswith('-' + ref_stem) or file_stem == ref_stem:
                                    cached = _precomputed_wer(ref_name)
                                    if cached is not None:
                                        logger.debug(f"[WER-缓存] {file_basename} -> {ref_name}: "
                                                    f"WER={cached[0]:.3f}, WCorr={cached[1]:.3f}")
                                        return file_index, cached[0], cached[1]

                # 缓存未命中，执行ASR转写
                result = self.model.transcribe(file)
                ref = self.__get_ref_gt_text(file, ref_dir=ref_dir)
                if ref is None:
                    return file_index, 0.0, 0.0

                if hasattr(result, 'text'):
                    text = result.text
                elif isinstance(result, dict):
                    text = result['text']
                else:
                    text = str(result)

                from wer import wer
                tmp_wer, tmp_wcorr = wer(ref, text)
                return file_index, tmp_wer, tmp_wcorr
            except Exception as e:
                logger.error(f"WER计算失败 {file}: {e}")
                return file_index, 0.0, 0.0

        # 使用共享线程池并行转写（WeNet模型GPU推理为主，但多文件可交错CPU/GPU）
        wer_executor = get_shared_executor()
        futures = {
            wer_executor.submit(_process_one_file, i, f): i
            for i, f in enumerate(file_dir_list)
        }
        for future in as_completed(futures):
            idx, w, c = future.result()
            wer_data[idx] = w
            wcorr[idx] = c

        return {'wer': wer_data, 'wcorr': wcorr}


class ToneColorFidelityScore:
    """优化的音色还原度评分 - 支持多模型加权评估"""

    # GPU显存预算比例：超过此阈值时将新模型加载到CPU而非GPU
    # 避免6个TCF管线同时占用GPU导致OOM
    _GPU_MEM_BUDGET_RATIO = 0.80  # 80%阈值，可通过类变量覆盖
    # TCF模型最大并发数：限制同时推理的模型数量以控制峰值显存
    # 3路并发约需9-12GB显存（RTX 3090 24GB足够）
    _TCF_MAX_CONCURRENT = 3

    def __init__(self):
        import time
        logger.info("[TCF] 初始化音色还原度评分模型...")
        start_time = time.time()

        if not MODELSCOPE_AVAILABLE:
            raise ImportError("modelscope未安装")

        # 多模型配置，权重根据ERR值得到，ERR越大错误率越高权重越低
        # 项目路径下的模型目录(优先)
        # 计算项目根目录: app/algorithms/tcf/ -> 项目根目录
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

        logger.info(f"[TCF] 使用单模型 CAM++ (轻量高效, VoxCeleb1 EER=0.65%, 7.2M参数, 1.72G FLOPs)")

        # 3D-Speaker 公开基准 (VoxCeleb1-O EER%):
        #   ERes2NetV2 (17.8M): 0.61%  ← 精度最高但慢
        #   CAM++      (7.2M):  0.65%  ← 精度接近、速度最快 ← 选用
        #   ERes2Net   (6.6M):  0.84%  ← 精度中等
        #   ECAPA-TDNN (20.8M): 0.86%  ← 已删除
        #   ResNet34   (6.3M):  1.05%  ← 已删除
        #   Res2Net    (—):     —      ← 已删除
        # CAM++ 在 CNCeleb(中文)上 EER=6.78%，速度比 ERes2NetV2 快3倍
        self.sv_model_dict = {
            "campplus": {
                "model_id": "damo/speech_campplus_sv_zh-cn_16k-common",
                "project_path": os.path.join(project_root, "models", "tcf", "campplus"),
                "cache_path": os.path.expanduser("~/.cache/modelscope/hub/damo/speech_campplus_sv_zh-cn_16k-common"),
                "weight": 9.35,  # 10 - 0.65(EER)
                "revision": "v1.0.0"
            },
        }

        self._pipeline_cache = {}
        self._init_error = None
    
    def _check_and_fix_tcf_config(self, model_path: str) -> None:
        """检查并修复 eres2netv2 的 configuration.json（ModelScope 官方配置缺少必需字段）"""
        config_file = os.path.join(model_path, "configuration.json")
        if not os.path.exists(config_file):
            return
        
        try:
            import json
            with open(config_file, 'r') as f:
                cfg = json.load(f)
            
            model_cfg = cfg.get('model', {})
            mc = model_cfg.get('model_config', {})
            
            # eres2netv2 需要这些字段，但 ModelScope Hub 官方配置缺失
            required_fields = {
                'embed_dim': 192,
                'baseWidth': 26,
                'scale': 2,
                'expansion': 2
            }
            
            missing = {k: v for k, v in required_fields.items() if k not in mc}
            if missing:
                logger.info(f"[TCF] 修复 eres2netv2 configuration.json，补充缺失字段: {list(missing.keys())}")
                mc.update(missing)
                with open(config_file, 'w') as f:
                    json.dump(cfg, f, indent=4, ensure_ascii=False)
        except Exception as e:
            logger.warning(f"[TCF] 检查/修复 configuration.json 失败: {e}")

    def _check_model_exists(self, model_config: dict) -> tuple:
        """检查模型是否存在，返回(是否存在, 实际路径, 是否项目路径)"""
        # 优先检查项目路径
        if os.path.exists(model_config["project_path"]):
            config_file = os.path.join(model_config["project_path"], "configuration.json")
            if os.path.exists(config_file):
                return True, model_config["project_path"], True
        
        # 其次检查本地缓存
        if os.path.exists(model_config["cache_path"]):
            config_file = os.path.join(model_config["cache_path"], "configuration.json")
            if os.path.exists(config_file):
                return True, model_config["cache_path"], False
        
        return False, None, False
    
    def _get_pipeline(self, alg: str):
        """获取或创建指定算法的pipeline"""
        if alg not in self._pipeline_cache:
            model_config = self.sv_model_dict[alg]
            exists, model_path, is_project = self._check_model_exists(model_config)

            if not exists:
                raise FileNotFoundError(
                    f"TCF模型 [{alg}] 不存在。\n"
                    f"  项目路径: {model_config['project_path']}\n"
                    f"  缓存路径: {model_config['cache_path']}\n"
                    f"  离线部署前请将模型放入以上任一目录。\n"
                    f"  下载方式: python download_tcf_models.py"
                )

            location = "项目路径" if is_project else "本地缓存"
            logger.info(f"[TCF] 使用{location}模型 [{alg}]: {model_path}")

            # 修复 eres2netv2 的 configuration.json（ModelScope 官方配置缺少必需字段）
            if alg == 'eres2netv2':
                self._check_and_fix_tcf_config(model_path)

            # 加载前清理CUDA缓存，释放之前模型占用的显存
            device = 'cuda' if cuda.is_available() else 'cpu'
            mem_free_gb = mem_total_gb = None
            if cuda.is_available():
                cuda.empty_cache()
                try:
                    mem_free, mem_total = cuda.mem_get_info()
                    mem_free_gb = mem_free / (1024 ** 3)
                    mem_total_gb = mem_total / (1024 ** 3)
                    mem_used_ratio = 1.0 - (mem_free / mem_total)
                    # GPU显存预算管理：使用率超过80%时自动回退到CPU
                    if mem_used_ratio > self._GPU_MEM_BUDGET_RATIO:
                        device = 'cpu'
                        logger.warning(
                            f"[TCF] GPU显存使用率{mem_used_ratio:.0%}>"
                            f"{self._GPU_MEM_BUDGET_RATIO:.0%}, "
                            f"模型[{alg}]将在CPU上加载"
                        )
                    logger.info(f"[TCF] GPU显存: {mem_free_gb:.1f}GB 可用 / "
                                f"{mem_total_gb:.1f}GB 总量 "
                                f"(使用率: {mem_used_ratio:.0%}, "
                                f"预算: {self._GPU_MEM_BUDGET_RATIO:.0%})")
                except Exception:
                    dev_info = f"device={device}"
                    if mem_free_gb is not None:
                        dev_info += f", mem_free={mem_free_gb:.1f}GB"
                    logger.info(f"[TCF] GPU显存检查: {dev_info}")

            try:
                # 使用catch_warnings抑制废弃API警告（防止 pynvml 等 FutureWarning 在
                # PYTHONWARNINGS=error 环境下变成致命异常，导致 pipeline 创建失败）
                import warnings as _warnings
                with _warnings.catch_warnings():
                    _warnings.simplefilter("ignore")
                    self._pipeline_cache[alg] = pipeline(
                        task='speaker-verification',
                        model=model_path,
                        device=device
                    )
                logger.info(f"[TCF] ✓ [{alg}] pipeline 创建成功 (device={device})")
            except Exception as e:
                import traceback
                err_detail = traceback.format_exc()
                if cuda.is_available() and mem_free_gb is not None:
                    logger.error(
                        f"[TCF] ✗ 模型 [{alg}] 初始化失败\n"
                        f"  设备: {device}\n"
                        f"  GPU显存: {mem_free_gb:.1f}GB 可用 / {mem_total_gb:.1f}GB 总量\n"
                        f"  错误类型: {type(e).__name__}\n"
                        f"  错误信息: {e}\n"
                        f"  详细堆栈:\n{err_detail}"
                    )
                else:
                    logger.error(
                        f"[TCF] ✗ 模型 [{alg}] 初始化失败\n"
                        f"  设备: {device}\n"
                        f"  错误类型: {type(e).__name__}\n"
                        f"  错误信息: {e}\n"
                        f"  详细堆栈:\n{err_detail}"
                    )
                raise

        return self._pipeline_cache[alg]
    
    @staticmethod
    def _compare_speakers(features1, features2):
        """计算余弦相似度"""
        similarity = np.dot(features1, features2) / (
            np.linalg.norm(features1) * np.linalg.norm(features2)
        )
        return similarity
    
    @staticmethod
    def get_ref_file(input_wav_file, ref_dir):
        """获取参考文件 - 支持多种匹配方式（含内容匹配，与RefScore保持一致）"""
        # 使用增强版匹配（文件名 + 内容匹配）
        ref_file, match_info = get_ref_file_by_content(input_wav_file, ref_dir)
        if ref_file is not None:
            logger.info(f"[TCF] 匹配参考文件(方法={match_info.get('method')}): "
                         f"{os.path.basename(input_wav_file)} -> {os.path.basename(ref_file)}")
            return ref_file
        return None
    
    @timed_execution("tcf")
    def get_mos(self, input_test_file_list, ref_dir):
        """计算音色还原度 - 多模型加权评估"""
        test_file_list = input_test_file_list.copy()
        file_num = len(test_file_list)

        # {file: {algorithm: {"embedding": embedding, "score": score}}}
        file_embedding_score_dict = {}
        total_score_list = [0.0 for _ in range(file_num)]

        # 给待测音频注册
        for test_file in test_file_list:
            file_embedding_score_dict[test_file] = {}

        # 给参考音频注册并加入待分析列表
        # 注意：仅扫描已注册（.metadata.json 中登记）的参考音频，避免手动放入
        # 但未注册的文件污染评分；与 get_ref_file_by_content 的候选集保持一致。
        # 使用绝对路径作为字典键，与 get_ref_file_by_content 返回的绝对路径对齐，
        # 否则 ref_file not in file_embedding_score_dict 会因路径形态不一致
        # （相对 vs 绝对）而误判未匹配，导致 TCF 全为 0。
        try:
            from reference_matcher import get_registered_ref_files
            ref_files_in_dir = get_registered_ref_files(ref_dir, audio_type='speech')  # [(filename, abspath)]
        except Exception:
            ref_files_in_dir = []
        logger.info(f"[TCF] 参考目录: {ref_dir}, 已注册参考音频数: {len(ref_files_in_dir)}")
        if ref_files_in_dir:
            logger.info(f"[TCF] 参考文件列表: {[fn for fn, _ in ref_files_in_dir]}")
        else:
            logger.warning(f"[TCF] 参考目录中无已注册参考音频，TCF评分将全部为0")

        for ref_file, ref_file_full_path in ref_files_in_dir:
            ref_file_full_path = os.path.abspath(ref_file_full_path)
            file_embedding_score_dict[ref_file_full_path] = {}
            test_file_list.append(ref_file_full_path)

        # 预先检查每个测试文件是否能找到参考文件（结果缓存，供评分循环复用，避免二次匹配）
        ref_file_cache = {}  # {test_file: ref_file_path}
        no_ref_files = []
        for file_index in range(file_num):
            file = input_test_file_list[file_index]
            ref_file = self.get_ref_file(file, ref_dir)
            if ref_file is None or ref_file == file or ref_file not in file_embedding_score_dict:
                no_ref_files.append(os.path.basename(file))
            else:
                ref_file_cache[file] = ref_file
        if no_ref_files:
            logger.warning(f"[TCF] 以下文件未找到匹配的参考音频，TCF评分将为0: {no_ref_files}")
            logger.warning(f"[TCF] 文件命名需匹配 ref_ 模式，或包含 _XXX 后缀")

        # ============ 并行计算所有SV模型嵌入向量 ============
        available_algs = []
        failed_algs = []
        file_embedding_lock = threading.Lock()

        def _run_single_model(alg: str) -> tuple:
            """
            运行单个SV模型，返回(alg, embeddings_dict, error_or_None)
            每个模型在独立线程中运行，thread-safe使用 _pipeline_cache
            """
            try:
                logger.info(f"[TCF] [{alg}] 开始并行计算，共{len(test_file_list)}个音频...")
                sv_pipeline = self._get_pipeline(alg)
                result = sv_pipeline(test_file_list, output_emb=True)

                # 构建 {file_path: embedding} 映射
                all_embs = result['embs']
                embeddings = {}
                for i in range(len(all_embs)):
                    embeddings[test_file_list[i]] = all_embs[i]

                # 生产环境(4090 24GB显存)足够容纳所有模型，保留pipeline缓存以提高性能
                # 如需清理缓存（显存不足时），可设置环境变量 TCF_CLEAR_CACHE=1
                if os.environ.get('TCF_CLEAR_CACHE', '0') == '1':
                    if alg in self._pipeline_cache:
                        del self._pipeline_cache[alg]
                        logger.info(f"[TCF] [{alg}] pipeline缓存已清理 (TCF_CLEAR_CACHE=1)")

                logger.info(f"[TCF] ✓ [{alg}] 并行计算完成")
                return alg, embeddings, None
            except Exception as e:
                logger.warning(f"[TCF] ✗ [{alg}] 模型计算失败: {e}")
                return alg, None, e

        # TCF模型并行执行（限制并发数防OOM）
        # _TCF_MAX_CONCURRENT 控制GPU峰值显存，2路并发约需6-8GB
        _max_concurrent = getattr(self, '_TCF_MAX_CONCURRENT', 2)
        _tcf_executor = ThreadPoolExecutor(
            max_workers=_max_concurrent,
            thread_name_prefix='tcf_parallel'
        )
        try:
            tcf_futures = {
                _tcf_executor.submit(_run_single_model, alg): alg
                for alg in self.sv_model_dict.keys()
            }

            for future in as_completed(tcf_futures):
                alg, embeddings, error = future.result()
                if error is None:
                    available_algs.append(alg)
                    with file_embedding_lock:
                        for fpath, emb in embeddings.items():
                            file_embedding_score_dict[fpath][alg] = {"embedding": emb}
                else:
                    failed_algs.append(alg)
        finally:
            _tcf_executor.shutdown(wait=True)

        if not available_algs:
            logger.error(f"[TCF] 所有TCF模型都不可用！失败的模型: {failed_algs}")
            logger.error(f"[TCF] TCF评分全部为0，请检查ModelScope和模型文件配置")
            return {"tcf": total_score_list}

        if failed_algs:
            logger.warning(f"[TCF] 部分模型失败: {failed_algs}, 可用模型: {available_algs}")

        logger.info(f"[TCF] 可用算法模型: {available_algs}")
        logger.info(f"[TCF] 各算法权重: {[(alg, self.sv_model_dict[alg]['weight']) for alg in available_algs]}")

        # 计算加权得分（使用预检阶段缓存的ref_file_cache，避免二次匹配）
        matched_count = 0
        for file_index in range(file_num):
            file = input_test_file_list[file_index]
            ref_file = ref_file_cache.get(file)

            if ref_file is not None and ref_file != file and ref_file in file_embedding_score_dict:
                file_total_score = 0.0
                total_weight = 0.0
                alg_scores = []

                for alg in available_algs:
                    if alg in file_embedding_score_dict[file] and alg in file_embedding_score_dict[ref_file]:
                        # 计算相似度
                        similarity = self._compare_speakers(
                            file_embedding_score_dict[file][alg]["embedding"],
                            file_embedding_score_dict[ref_file][alg]["embedding"]
                        )
                        file_embedding_score_dict[file][alg]["score"] = similarity

                        # 加权累加
                        weight = self.sv_model_dict[alg]["weight"]
                        file_total_score += similarity * weight
                        total_weight += weight
                        alg_scores.append((alg, similarity, weight, similarity * weight))

                # 归一化并存储结果
                if total_weight > 0:
                    final_score = float(file_total_score / total_weight)
                    total_score_list[file_index] = final_score
                    matched_count += 1

                    # 使用debug级别记录详细结果
                    logger.debug(f"[TCF] 文件: {os.path.basename(file)}, 参考: {os.path.basename(ref_file)}, TCF={final_score:.4f}")
                    for alg, sim, w, weighted in alg_scores:
                        logger.debug(f"[TCF]   {alg}: sim={sim:.4f}, w={w}, weighted={weighted:.4f}")
            else:
                logger.warning(f"[TCF] 未找到参考音频文件: {os.path.basename(file)}, TCF=0.0")

        # 汇总统计
        if matched_count == 0:
            logger.error(f"[TCF] 所有测试文件均未匹配到参考音频！TCF评分全部为0")
            logger.error(f"[TCF] 请检查文件命名格式和参考目录配置")
        else:
            non_zero = [s for s in total_score_list if s > 0]
            avg_tcf = np.mean(non_zero) if non_zero else 0.0
            logger.info(f"[TCF] TCF计算完成: {matched_count}/{file_num} 个文件匹配成功, 平均TCF={avg_tcf:.4f}")

        return {"tcf": total_score_list}


# ============ 并行计算控制器 ============

class MOSCompute:
    """并行MOS计算控制器"""

    def __init__(self, max_workers: int = 4):
        self.max_workers = max_workers
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        self.models = {}
        self._init_start_time = None
        # ── 模型生命周期与多卡设备管理 ──
        self._models_lock = threading.RLock()  # 保护 models 字典的卸载/重载
        self._sam_judge_lock = threading.Lock()  # SAM-Judge 懒加载专用锁（构造 ~14s，勿用 _models_lock 避免阻塞并行重载）
        self._models_loaded = False            # 模型是否已加载到显存
        self._active_gpu_id = 0                # 当前模型所在GPU（单卡模式固定0）
        self._multi_gpu_enabled = self._read_multi_gpu_config()
        self._idle_unloaded = False            # 是否因空闲超时被卸载
        logger.info("[MOSCompute] 实例创建完成，等待模型初始化...")

    @staticmethod
    def _read_multi_gpu_config() -> bool:
        """
        判断是否启用多卡策略：
        - config.yaml multi_gpu_enabled 为 True（默认）
        - 且检测到 device_count > 1
        单卡环境即使开启配置也退化为单卡行为（零回归）
        """
        try:
            import yaml as _yaml
            _cfg_paths = [
                os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "config", "config.yaml"),
                os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "config.yaml"),
            ]
            _enabled = True
            for _p in _cfg_paths:
                if os.path.exists(_p):
                    with open(_p, 'r') as _f:
                        _cfg = _yaml.safe_load(_f) or {}
                    _enabled = bool(_cfg.get('cuda', {}).get('multi_gpu_enabled', True))
                    break
            if not _enabled:
                return False
            # 检测GPU数量：仅多卡才启用
            if torch.cuda.is_available() and torch.cuda.device_count() > 1:
                return True
            return False
        except Exception:
            return False

    def _select_task_device(self) -> int:
        """
        为当前评分任务选择GPU设备：
        - 单卡/未启用多卡: 返回0（保持原行为）
        - 多卡: 通过GPUDeviceManager选最闲卡并set_device
        返回选中的gpu_id（CPU模式返回-1）。
        """
        if not self._multi_gpu_enabled:
            return 0
        try:
            # 延迟导入，避免backend/app未在sys.path时import失败
            from app.core.gpu_device_manager import get_gpu_device_manager, init_gpu_device_manager
            mgr = get_gpu_device_manager()
            if mgr is None:
                # 兜底：若main.py未初始化（如独立脚本调用），此处按需初始化
                mgr = init_gpu_device_manager()
            if mgr is None or not mgr.cuda_available:
                return -1
            # 仅多卡环境才真正选卡，单卡直接返回0
            if not mgr.multi_gpu:
                return 0
            gpu_id = mgr.get_device_for_task()
            if gpu_id >= 0:
                mgr.set_active_device(gpu_id)
            return gpu_id
        except Exception as e:
            logger.warning(f"[MOSCompute] 多卡设备选择失败，回退到GPU0: {e}")
            return 0

    def init_models(self):
        """初始化所有模型"""
        # 确保CUDA按配置初始化（延迟加载，避免import时全局副作用）
        init_cuda_from_config()
        with self._models_lock:
            if self._models_loaded and self.models:
                logger.info(f"[MOS模型初始化] 模型已加载，跳过重复初始化: {list(self.models.keys())}")
                return {'success': [], 'failed': [], 'skipped': []}

        self._init_start_time = time.time()
        logger.info("=" * 60)
        logger.info("[MOS模型初始化] 开始初始化所有MOS计算模型")
        logger.info(f"[MOS模型初始化] 当前已加载模型: {list(self.models.keys())}")
        logger.info("=" * 60)

        init_stats = {'success': [], 'failed': [], 'skipped': []}

        # 无参考模型
        logger.info("[MOS模型初始化] === 无参考模型初始化 ===")

        try:
            logger.info("[MOS模型初始化] 正在加载 DNSMOS 模型...")
            model_start = time.time()
            self.models['dnsmos'] = DNSMOScore()
            model_time = time.time() - model_start
            init_stats['success'].append(('DNSMOS', model_time))
            logger.info(f"[MOS模型初始化] ✓ DNSMOS 模型加载成功 (耗时: {model_time:.2f}s)")
        except Exception as e:
            init_stats['failed'].append(('DNSMOS', str(e)))
            logger.error(f"[MOS模型初始化] ✗ DNSMOS 模型加载失败: {e}")

        try:
            logger.info("[MOS模型初始化] 正在加载 NISQA 模型...")
            model_start = time.time()
            self.models['nisqa'] = NisqaMosScore()
            model_time = time.time() - model_start
            init_stats['success'].append(('NISQA', model_time))
            logger.info(f"[MOS模型初始化] ✓ NISQA 模型加载成功 (耗时: {model_time:.2f}s)")
        except Exception as e:
            init_stats['failed'].append(('NISQA', str(e)))
            logger.error(f"[MOS模型初始化] ✗ NISQA 模型加载失败: {e}")

        try:
            logger.info("[MOS模型初始化] 正在加载 Scoreq 模型...")
            model_start = time.time()
            self.models['scoreq'] = ScoreqScore()
            model_time = time.time() - model_start
            init_stats['success'].append(('Scoreq', model_time))
            logger.info(f"[MOS模型初始化] ✓ Scoreq 模型加载成功 (耗时: {model_time:.2f}s)")
        except Exception as e:
            init_stats['failed'].append(('Scoreq', str(e)))
            logger.error(f"[MOS模型初始化] ✗ Scoreq 模型加载失败: {e}")

        # SAM-Audio Judge（约 6GB 权重，默认不勾选）——懒加载：
        # init 不构造，勾选该指标的任务首次评分时经 _ensure_sam_judge() 加载。
        # 收益：启动/闲时释放后重载不占 6GB 常驻，不含 sam_judge 的任务免付 ~14s 冷启动。
        # 模块缺失时此处不报错（懒加载路径会在使用时给出明确失败并补零降级）。
        if SAM_JUDGE_AVAILABLE:
            init_stats['skipped'].append(('SAM-Judge', '懒加载（勾选时首次构造）'))
        else:
            init_stats['skipped'].append(('SAM-Judge', '模块未安装'))
            logger.warning("[MOS模型初始化] ⚠ SAM-Audio Judge 模块未安装，勾选该指标时将补零降级")

        # 有参考模型
        logger.info("[MOS模型初始化] === 有参考模型初始化 ===")

        try:
            logger.info("[MOS模型初始化] 正在加载 RefScore 模型 (PESQ/STOI/SISDR)...")
            model_start = time.time()
            self.models['ref_score'] = RefScore()
            model_time = time.time() - model_start
            init_stats['success'].append(('RefScore', model_time))
            logger.info(f"[MOS模型初始化] ✓ RefScore 模型加载成功 (耗时: {model_time:.2f}s)")
        except Exception as e:
            init_stats['failed'].append(('RefScore', str(e)))
            logger.error(f"[MOS模型初始化] ✗ RefScore 模型加载失败: {e}")

        try:
            logger.info("[MOS模型初始化] 正在加载 WER 模型 (WeNet)...")
            model_start = time.time()
            self.models['wer'] = WerScore()
            model_time = time.time() - model_start
            init_stats['success'].append(('WER', model_time))
            logger.info(f"[MOS模型初始化] ✓ WER 模型加载成功 (耗时: {model_time:.2f}s)")
        except Exception as e:
            init_stats['failed'].append(('WER', str(e)))
            logger.error(f"[MOS模型初始化] ✗ WER 模型加载失败: {e}")

        try:
            logger.info("[MOS模型初始化] 正在加载 TCF 模型 (音色还原度，6个子模型)...")
            model_start = time.time()
            self.models['tcf'] = ToneColorFidelityScore()
            model_time = time.time() - model_start
            init_stats['success'].append(('TCF', model_time))
            logger.info(f"[MOS模型初始化] ✓ TCF 模型加载成功 (耗时: {model_time:.2f}s)")
        except Exception as e:
            init_stats['failed'].append(('TCF', str(e)))
            logger.error(f"[MOS模型初始化] ✗ TCF 模型加载失败: {e}")
            import traceback
            logger.error(f"[MOS模型初始化] TCF错误详情: {traceback.format_exc()}")

        # UTMOS模型
        logger.info("[MOS模型初始化] === UTMOS模型初始化 ===")
        try:
            if UTMOS_AVAILABLE:
                logger.info("[MOS模型初始化] 正在加载 UTMOS 模型...")
                model_start = time.time()
                self.models['utmos'] = UTMOSCore()
                model_time = time.time() - model_start
                init_stats['success'].append(('UTMOS', model_time))
                logger.info(f"[MOS模型初始化] ✓ UTMOS 模型加载成功 (耗时: {model_time:.2f}s)")
            else:
                init_stats['skipped'].append(('UTMOS', '模块未安装'))
                logger.warning("[MOS模型初始化] ⚠ UTMOS模块未安装，跳过加载")
        except Exception as e:
            init_stats['failed'].append(('UTMOS', str(e)))
            logger.error(f"[MOS模型初始化] ✗ UTMOS 模型加载失败: {e}")
            import traceback
            logger.error(f"[MOS模型初始化] UTMOS错误详情: {traceback.format_exc()}")

        # DNSMOS-C / DNSMOSPro（6 个子指标，逐个加载，任一失败不阻断其余）
        logger.info("[MOS模型初始化] === DNSMOS-C / DNSMOSPro 模型初始化 ===")
        for variant, ckpt_root, ckpt_subdir in DNSMOSC_PRO_VARIANTS:
            try:
                logger.info(f"[MOS模型初始化] 正在加载 {variant} ({ckpt_root}/{ckpt_subdir})...")
                model_start = time.time()
                self.models[variant] = DnsmosCProScore(variant, ckpt_root, ckpt_subdir)
                model_time = time.time() - model_start
                init_stats['success'].append((variant, model_time))
                logger.info(f"[MOS模型初始化] ✓ {variant} 模型加载成功 (耗时: {model_time:.2f}s)")
            except Exception as e:
                init_stats['failed'].append((variant, str(e)))
                logger.error(f"[MOS模型初始化] ✗ {variant} 模型加载失败: {e}")

        # 汇总统计
        total_time = time.time() - self._init_start_time
        logger.info("=" * 60)
        logger.info("[MOS模型初始化] 初始化完成统计")
        logger.info(f"[MOS模型初始化] 总耗时: {total_time:.2f}s")
        logger.info(f"[MOS模型初始化] 成功: {len(init_stats['success'])}个 - {[m[0] for m in init_stats['success']]}")
        if init_stats['failed']:
            logger.warning(f"[MOS模型初始化] 失败: {len(init_stats['failed'])}个 - {[m[0] for m in init_stats['failed']]}")
        if init_stats['skipped']:
            logger.info(f"[MOS模型初始化] 跳过: {len(init_stats['skipped'])}个 - {[m[0] for m in init_stats['skipped']]}")
        logger.info(f"[MOS模型初始化] 当前已加载模型: {list(self.models.keys())}")
        logger.info("=" * 60)

        with self._models_lock:
            self._models_loaded = True
            self._idle_unloaded = False

        return init_stats

    # ── 模型生命周期：闲时卸载 / 按需重载 ──────────────
    def unload_all_models(self) -> None:
        """
        闲时释放策略：把所有已加载模型实例从显存卸载（销毁实例+清空缓存）。
        真正释放模型权重占用的显存（而非仅清缓存碎片），适用于长期空闲场景。
        下次评分任务到来时由 ensure_models_loaded() 按需重新加载（有冷启动延迟）。
        """
        with self._models_lock:
            if not self.models:
                logger.info("[闲时释放] 模型未加载，无需卸载")
                return
            loaded_names = list(self.models.keys())
            logger.info(f"[闲时释放] 开始卸载 {len(loaded_names)} 个模型: {loaded_names}")
            # 销毁模型实例，触发显存释放
            for name in list(self.models.keys()):
                try:
                    inst = self.models.pop(name, None)
                    # 部分模型持有大张量，显式删除引用加速GC
                    del inst
                except Exception as e:
                    logger.warning(f"[闲时释放] 卸载模型 {name} 异常: {e}")
            self.models.clear()
            self._models_loaded = False
            self._idle_unloaded = True

        # 显存清理（在锁外执行，避免长时间持锁）
        try:
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                allocated_mb = torch.cuda.memory_allocated() / 1024 ** 2
                logger.info(f"[闲时释放] ✓ 卸载完成，当前显存占用: {allocated_mb:.1f}MB")
        except Exception as e:
            logger.warning(f"[闲时释放] 显存清理异常: {e}")

    def ensure_models_loaded(self) -> None:
        """
        评分任务前确保模型已加载。
        - 若被闲时卸载过（_idle_unloaded），重新加载全部模型
        - 多卡模式下，重载前先选择最闲卡并set_device，使模型加载到该卡
        """
        with self._models_lock:
            already = self._models_loaded and bool(self.models)
        if already:
            return

        logger.info("[模型加载] 检测到模型未加载（闲时卸载或首任务），开始重新加载...")
        # 多卡模式：重载前选最闲卡
        if self._multi_gpu_enabled:
            gpu_id = self._select_task_device()
            if gpu_id >= 0:
                self._active_gpu_id = gpu_id
                logger.info(f"[模型加载] 多卡模式，模型将加载到 GPU{gpu_id}")
        self.init_models()

    def _ensure_sam_judge(self):
        """按需构造 SAM-Judge 模型（勾选该指标的任务首次评分时调用）。

        - 专用锁只串行化 sam_judge 自身的重复构造，不持 _models_lock
          （构造 ~14s，持主锁会阻塞并行的 ensure_models_loaded/unload）。
        - 调用方须先执行 ensure_models_loaded()，保证多卡场景下
          与其他模型落在同一张「最闲卡」。
        - 构造失败向上抛，由 compute_sam_judge 捕获后补零降级；
          失败不缓存——下次任务会重试而不是永久禁用。
        """
        with self._sam_judge_lock:
            if 'sam_judge' not in self.models:
                if not SAM_JUDGE_AVAILABLE:
                    raise ImportError("sam_audio 未安装，SAM-Audio Judge 评分不可用")
                logger.info("[SAM-Judge] 首次使用，按需加载模型...")
                self.models['sam_judge'] = SamJudgeScore()
            return self.models['sam_judge']

    def _ensure_snr_metrics(self):
        """按需构造 SNR 成分分析客户端（8391 HTTP 客户端，构造即返回）。

        与 sam_judge 不同，这里不加载任何本地权重——模型住在 8391 进程。
        8391 未运行时构造成功但首次调用抛错，由 compute_snr_metrics 捕获
        后逐文件降级为 None（设计文档 V6 降级路径）。失败不缓存原因：
        服务中途启动即可恢复。
        """
        with self._sam_judge_lock:   # 复用同一把懒构造锁（仅串行化构造，开销可忽略）
            if 'snr_metrics' not in self.models:
                if not SNR_METRICS_AVAILABLE:
                    raise ImportError("snr_metrics 未导入，SNR 成分分析不可用")
                self.models['snr_metrics'] = SnrMetrics()
            return self.models['snr_metrics']

    def compute_all_no_ref(self, audio_files: List[str], selected_metrics: Optional[List[str]] = None) -> Dict:
        """
        并行计算所有无参考指标（NISQA / DNSMOS / Scoreq / UTMOS 四路并行）

        优化策略:
        1. NISQA/DNSMOS/Scoreq/UTMOS全部同时并行
        2. NISQA内部批处理已由自身优化
        3. DNSMOS内部批处理（段级batch）已由自身优化
        """
        # 闲时释放后首任务按需重载；多卡模式下选最闲卡
        self.ensure_models_loaded()
        file_num = len(audio_files)

        if selected_metrics is None:
            selected_metrics = ['dnsmos', 'nisqa', 'scoreq', 'utmos'] + list(DNSMOSC_PRO_DEFAULT_KEYS)

        metric_defaults = {
            'nisqa': lambda: {'mos_pred': [0.0]*file_num, 'noi_pred': [0.0]*file_num,
                              'dis_pred': [0.0]*file_num, 'col_pred': [0.0]*file_num,
                              'loud_pred': [0.0]*file_num},
            'dnsmos': lambda: {'OVRL': [0.0]*file_num, 'SIG': [0.0]*file_num,
                               'BAK': [0.0]*file_num, 'P808_MOS': [0.0]*file_num},
            'scoreq': lambda: {'scoreq': [0.0]*file_num},
            'utmos':  lambda: {'utmos': [0.0]*file_num},
            'sam_judge': lambda: {'judge_overall': [0.0]*file_num, 'judge_recall': [0.0]*file_num,
                                  'judge_precision': [0.0]*file_num, 'judge_faithfulness': [0.0]*file_num},
            # SNR 成分分析：None 哨兵（0 dB 合法，不可走 0.0=失败通道）
            'snr_metrics': lambda: {k: [None]*file_num for k in SNR_RESULT_KEYS},
        }
        # DNSMOS-C / DNSMOSPro 子指标：选择键 == 结果键，单值列表
        for vk, _, _ in DNSMOSC_PRO_VARIANTS:
            metric_defaults[vk] = (lambda k: (lambda: {k: [0.0]*file_num}))(vk)

        # 定义各个指标的计算闭包
        def compute_nisqa():
            if 'nisqa' not in selected_metrics or 'nisqa' not in self.models:
                return metric_defaults['nisqa']()
            try:
                return self.models['nisqa'].get_mos(audio_files)
            except Exception as e:
                print(f"NISQA计算失败: {e}")
                return metric_defaults['nisqa']()

        def compute_dnsmos():
            if 'dnsmos' not in selected_metrics or 'dnsmos' not in self.models:
                return metric_defaults['dnsmos']()
            try:
                return self.models['dnsmos'].get_mos(audio_files)
            except Exception as e:
                print(f"DNSMOS计算失败: {e}")
                return metric_defaults['dnsmos']()

        def compute_scoreq():
            if 'scoreq' not in selected_metrics or 'scoreq' not in self.models:
                return metric_defaults['scoreq']()
            try:
                return self.models['scoreq'].get_mos(audio_files)
            except Exception as e:
                print(f"Scoreq计算失败: {e}")
                return metric_defaults['scoreq']()

        def compute_utmos():
            if 'utmos' not in selected_metrics or 'utmos' not in self.models:
                return metric_defaults['utmos']()
            try:
                return self.models['utmos'].predict_files(audio_files)
            except Exception as e:
                print(f"UTMOS计算失败: {e}")
                return metric_defaults['utmos']()

        def compute_sam_judge():
            if 'sam_judge' not in selected_metrics:
                return metric_defaults['sam_judge']()
            try:
                # 先走幂等的 ensure_models_loaded（多卡选最闲卡），再按需构造
                self.ensure_models_loaded()
                model = self._ensure_sam_judge()
                return model.get_mos(audio_files)
            except Exception as e:
                print(f"SAM-Judge计算失败: {e}")
                return metric_defaults['sam_judge']()

        def compute_snr_metrics():
            if 'snr_metrics' not in selected_metrics:
                return metric_defaults['snr_metrics']()
            try:
                model = self._ensure_snr_metrics()
                return model.get_mos(audio_files)
            except Exception as e:
                # 8391 不可用/部分调用失败 → 全列 None 降级，其余指标不受影响（V6）
                print(f"SNR成分分析计算失败: {e}")
                return metric_defaults['snr_metrics']()

        # DNSMOS-C / DNSMOSPro 子指标闭包工厂
        def _make_compute_dnsmosc_pro(vk):
            def _compute():
                if vk not in selected_metrics or vk not in self.models:
                    return metric_defaults[vk]()
                try:
                    return self.models[vk].get_mos(audio_files)
                except Exception as e:
                    print(f"{vk}计算失败: {e}")
                    return metric_defaults[vk]()
            return _compute

        compute_dnsmosc_pro = {vk: _make_compute_dnsmosc_pro(vk) for vk, _, _ in DNSMOSC_PRO_VARIANTS}

        # 各路并行提交到共享线程池
        logger.info(f"[并行无参考] 开始并行计算: {selected_metrics}")
        futures = {}
        if 'nisqa' in selected_metrics and 'nisqa' in self.models:
            futures['nisqa'] = self.executor.submit(compute_nisqa)
        if 'dnsmos' in selected_metrics and 'dnsmos' in self.models:
            futures['dnsmos'] = self.executor.submit(compute_dnsmos)
        if 'scoreq' in selected_metrics and 'scoreq' in self.models:
            futures['scoreq'] = self.executor.submit(compute_scoreq)
        if 'utmos' in selected_metrics and 'utmos' in self.models:
            futures['utmos'] = self.executor.submit(compute_utmos)
        # 懒加载：首次勾选时 self.models 尚无实例，由 compute_sam_judge 内部按需构造
        if 'sam_judge' in selected_metrics:
            futures['sam_judge'] = self.executor.submit(compute_sam_judge)
        # SNR 成分分析：8391 客户端懒构造（内部自带并发护栏，串行逐文件）
        if 'snr_metrics' in selected_metrics:
            futures['snr_metrics'] = self.executor.submit(compute_snr_metrics)
        # 6 个子指标各自独立提交
        for vk, _, _ in DNSMOSC_PRO_VARIANTS:
            if vk in selected_metrics and vk in self.models:
                futures[vk] = self.executor.submit(compute_dnsmosc_pro[vk])

        # 收集结果
        results = {}
        for name, future in futures.items():
            try:
                results.update(future.result())
            except Exception as e:
                logger.error(f"{name}计算异常: {e}")
                results.update(metric_defaults[name]())

        # 确保未提交的指标有默认值
        for m in selected_metrics:
            defaults = metric_defaults[m]()
            for k, v in defaults.items():
                if k not in results:
                    results[k] = v

        return results
    
    def compute_all_with_ref(self, audio_files: List[str], ref_dir: str, selected_metrics: Optional[List[str]] = None, precomputed_wer: Optional[Dict[str, Tuple[float, float]]] = None) -> Dict:
        """
        并行计算所有有参考指标（RefScore / WER / TCF 三路并行）

        Args:
            precomputed_wer: 本任务预检测阶段产出的 WER 缓存，按任务隔离传入避免全局污染。
        """
        # 闲时释放后首任务按需重载；多卡模式下选最闲卡
        self.ensure_models_loaded()
        results = {}
        file_num = len(audio_files)
        defaults = {}

        # 如果没有指定计算项目，使用默认全部
        if selected_metrics is None:
            selected_metrics = ['pesq', 'stoi', 'sisdr', 'wer', 'tcf']

        metrics = selected_metrics.copy()
        logger.info(f"[compute_all_with_ref] 并行计算有参考指标: {metrics}")

        need_ref = any(m in metrics for m in ['pesq', 'stoi', 'sisdr'])
        need_wer = 'wer' in metrics
        need_tcf = 'tcf' in metrics

        # 任务闭包
        def _compute_ref():
            if not need_ref or 'ref_score' not in self.models:
                return {}
            try:
                ref_scores = self.models['ref_score'].get_mos(audio_files, ref_dir)
                if 'pesq' not in metrics and 'pesq' in ref_scores:
                    ref_scores.pop('pesq', None)
                if 'stoi' not in metrics and 'STOI' in ref_scores:
                    ref_scores.pop('STOI', None)
                if 'sisdr' not in metrics and 'SISDR' in ref_scores:
                    ref_scores.pop('SISDR', None)
                return ref_scores
            except Exception as e:
                logger.error(f"RefScore计算失败: {e}")
                return {}

        def _compute_wer():
            if not need_wer or 'wer' not in self.models:
                return {}
            try:
                return self.models['wer'].get_wer(audio_files, ref_dir=ref_dir, precomputed_wer=precomputed_wer)
            except Exception as e:
                logger.error(f"WER计算失败: {e}")
                return {}

        def _compute_tcf():
            if not need_tcf or 'tcf' not in self.models:
                return {}
            try:
                return self.models['tcf'].get_mos(audio_files, ref_dir)
            except Exception as e:
                logger.error(f"TCF计算失败: {e}")
                return {}

        # 三路并行提交到共享线程池
        ref_future = self.executor.submit(_compute_ref)
        wer_future = self.executor.submit(_compute_wer) if need_wer else None
        tcf_future = self.executor.submit(_compute_tcf) if need_tcf else None

        # 收集结果（ref总在最前面，但实际计算是并行的）
        ref_result = ref_future.result()
        results.update(ref_result)
        if need_ref and 'STOI' not in results:
            defaults.update({'STOI': [0.0]*file_num, 'SISDR': [0.0]*file_num, 'pesq': [0.0]*file_num})

        if wer_future:
            wer_result = wer_future.result()
            results.update(wer_result)
            if 'wer' not in results:
                defaults.update({'wer': [0.0]*file_num, 'wcorr': [0.0]*file_num})

        if tcf_future:
            tcf_result = tcf_future.result()
            results.update(tcf_result)
            if 'tcf' not in results:
                defaults.update({'tcf': [0.0]*file_num})

        results.update({k: v for k, v in defaults.items() if k not in results})

        print(f"[compute_all_with_ref] 最终结果(填充前): {results}")
        
        # 确保有默认值 - 只填充缺失的键，不覆盖已有值
        if any(m in metrics for m in ['pesq', 'stoi', 'sisdr']):
            if 'STOI' not in results:
                results['STOI'] = [0.0]*file_num
            if 'SISDR' not in results:
                results['SISDR'] = [0.0]*file_num
            if 'pesq' not in results:
                results['pesq'] = [0.0]*file_num
        if 'wer' in metrics:
            if 'wer' not in results:
                results['wer'] = [0.0]*file_num
            if 'wcorr' not in results:
                results['wcorr'] = [0.0]*file_num
        if 'tcf' in metrics and 'tcf' not in results:
            results['tcf'] = [0.0]*file_num

        print(f"[compute_all_with_ref] 返回结果: {results}")
        return results
    
    def compute_final_scores(self, results: Dict, audio_files: List[str], has_reference: bool, selected_metrics: Optional[List[str]] = None) -> List[float]:
        """计算最终得分 - 使用字典键名访问，确保正确的指标映射，支持动态计算项目

        关键规则：
        - 有参考指标（pesq/stoi/sisdr/wer/tcf）中，如果某个指标值为0且未找到参考，则不参与final score计算
        - 无参考指标始终参与计算
        - 加权策略：每个参与计算的指标按 METRIC_RELIABILITY 给的可靠度加权（归一化），
          而非等权均值。可靠度来源于客观指标与主观 MOS 的相关性（见 METRIC_RELIABILITY 注释）。
          计算指标可由用户自由勾选子集，运行时仅对「已选中且实际产出非0值」的指标归一化加权。
        """
        file_num = len(audio_files)
        final_scores = []

        # 如果没有指定计算项目，使用默认全部
        if selected_metrics is None:
            selected_metrics = ['pesq', 'stoi', 'sisdr', 'wer', 'tcf', 'dnsmos', 'nisqa', 'scoreq', 'utmos'] + list(DNSMOSC_PRO_DEFAULT_KEYS)

        # 安全的获取指标值
        def get_value(key, idx, default=0.0):
            if key in results and idx < len(results[key]):
                val = results[key][idx]
                return float(val) if isinstance(val, (int, float)) else default
            return default

        # 可靠度查询
        def rel(key: str) -> float:
            return METRIC_RELIABILITY.get(key, METRIC_RELIABILITY_DEFAULT)

        for i in range(file_num):
            pairs: List[Tuple[float, float]] = []  # (归一化后分数, 可靠度权重)

            # NISQA指标 (0-5)；v != 0.0 统一剔除失败补零（2026-11-21 P0-4 口径）
            if 'nisqa' in selected_metrics:
                for k in ('mos_pred', 'noi_pred', 'dis_pred', 'col_pred', 'loud_pred'):
                    v = get_value(k, i)
                    if v is not None and v != 0.0:
                        pairs.append((v, rel(k)))

            # DNSMOS指标 (0-5)
            if 'dnsmos' in selected_metrics:
                for k in ('OVRL', 'SIG', 'BAK', 'P808_MOS'):
                    v = get_value(k, i)
                    if v is not None and v != 0.0:
                        pairs.append((v, rel(k)))

            # ScoreQ (0-5)
            if 'scoreq' in selected_metrics:
                v = get_value('scoreq', i)
                if v is not None and v != 0.0:
                    pairs.append((v, rel('scoreq')))

            # UTMOS (0-5)
            if 'utmos' in selected_metrics:
                v = get_value('utmos', i)
                if v is not None and v != 0.0:
                    pairs.append((v, rel('utmos')))

            # SAM-Audio Judge（恒等口径，1~5 MOS 分）——补测主观相关性前，
            # 仅 judge_overall 计入加权：0.5 兜底 × 四维 = 2.0 总权重牵引过大，
            # 且 recall/precision/faithfulness 与 overall 高度相关。
            # 其余三维照常输出到结果，只是不进综合分。
            if 'sam_judge' in selected_metrics:
                v = get_value('judge_overall', i)
                # 可靠度已归零（实测不相关）：权重 0 不追加 pair，
                # 避免极端情况下混入 _weighted_mean 的等权退化分支
                if v is not None and v != 0.0 and rel('judge_overall') > 0:
                    pairs.append((v, rel('judge_overall')))

            # DNSMOS-C / DNSMOSPro 子指标（1~5 MOS 分，直接并入加权）
            for vk, _, _ in DNSMOSC_PRO_VARIANTS:
                if vk in selected_metrics:
                    v = get_value(vk, i)
                    if v is not None and v != 0.0:
                        pairs.append((v, rel(vk)))

            # 有参考指标 — 只有has_reference=True且值非0时参与计算
            if has_reference:
                # STOI: -1~1 映射到 0-5（值>0才参与）
                if 'stoi' in selected_metrics:
                    stoi = get_value('STOI', i)
                    if stoi is not None and stoi != 0.0:
                        pairs.append(((stoi + 1) * 2.5, rel('STOI')))

                # SISDR: 使用sigmoid归一化到0-5（值>0才参与）
                # 与 compute_final_mos_scores 统一：5 / (1 + exp(-sisdr/10))
                if 'sisdr' in selected_metrics:
                    sisdr = get_value('SISDR', i)
                    if sisdr is not None and sisdr != 0.0:
                        pairs.append((5 / (1 + np.exp(-sisdr/10)), rel('SISDR')))

                # PESQ: 经mos_lqo映射到0-5（值>0才参与）
                # 与 compute_final_mos_scores 统一：(mos_lqo - 1) * (5 / 3.64)
                if 'pesq' in selected_metrics:
                    pesq = get_value('pesq', i)
                    if pesq is not None and pesq != 0.0:
                        mos_lqo = 0.999 + 4 / (1 + np.exp(-1.4945 * pesq + 4.6607))
                        pairs.append(((mos_lqo - 1) * (5 / 3.64), rel('pesq')))

                # WER: 0-1 映射到 0-5 (越低越好)（值>0才参与）
                if 'wer' in selected_metrics:
                    wer = get_value('wer', i)
                    if wer is not None and wer != 0.0:
                        pairs.append(((1 - wer) * 5, rel('wer')))

                    # WCORR: 0-1 映射到 0-5
                    wcorr = get_value('wcorr', i)
                    if wcorr is not None and wcorr != 0.0:
                        pairs.append((wcorr * 5, rel('wcorr')))

                # TCF: 0-1 映射到 0-5（值>0才参与）
                if 'tcf' in selected_metrics:
                    tcf = get_value('tcf', i)
                    if tcf is not None and tcf != 0.0:
                        pairs.append((tcf * 5, rel('tcf')))

            # 计算最终得分（可靠度归一化加权均值）
            # 2026-11-21 评审修复（P0-4）：全部指标缺失时返回 None 而非 0.0
            if not pairs:
                final_scores.append(None)
                continue
            tmp = _weighted_mean(pairs)

            # 打印调试信息
            logger.debug(f"FinalScore计算 - 文件{i}: has_ref={has_reference}, 选择项目={selected_metrics}")
            logger.debug(f"  有效指标({len(pairs)}个): {[(f'{s:.2f}', f'{w:.3f}') for s, w in pairs]}")
            logger.debug(f"  最终得分: {tmp:.2f}")

            final_scores.append(tmp)

        return final_scores
    
    def get_performance_report(self) -> Dict:
        """获取性能报告"""
        return perf_timer.get_report()
    
    def reset_performance(self):
        """重置性能统计"""
        perf_timer.reset()


# 全局并行计算实例
mos_compute = MOSCompute(max_workers=4)


def compute_mos_scores(
    audio_files: List[str],
    ref_dir: str,
    has_reference: bool = True,
    selected_metrics: Optional[List[str]] = None,
    precomputed_wer: Optional[Dict[str, Tuple[float, float]]] = None
) -> Dict:
    """
    优化版MOS分数计算入口

    Args:
        audio_files: 音频文件路径列表
        ref_dir: 参考音频目录
        has_reference: 是否有参考音频
        selected_metrics: 用户选择的计算项目列表
        precomputed_wer: 本任务预检测阶段产出的 WER 缓存，按任务隔离传入避免全局污染。

    Returns:
        评分结果字典
    """
    # 确保模型已初始化
    print(f"[compute_mos_scores] 检查模型状态，当前models: {list(mos_compute.models.keys())}")
    if not mos_compute.models:
        print("[compute_mos_scores] 模型未初始化，调用init_models...")
        mos_compute.init_models()
        print(f"[compute_mos_scores] init_models完成，当前models: {list(mos_compute.models.keys())}")
    else:
        print("[compute_mos_scores] 模型已初始化，跳过init_models")

    # 如果没有指定计算项目，使用默认全部
    if selected_metrics is None:
        selected_metrics = ['pesq', 'stoi', 'sisdr', 'wer', 'tcf', 'dnsmos', 'nisqa', 'scoreq', 'utmos'] + list(DNSMOSC_PRO_DEFAULT_KEYS)

    # 预热音频缓存：将所有测试音频+参考音频一次性加载到缓存
    logger.info(f"[音频缓存] 预热缓存：{len(audio_files)}个测试文件")
    all_audio_paths = list(audio_files)
    if has_reference and os.path.isdir(ref_dir):
        ref_audio_files = [
            os.path.join(ref_dir, f) for f in os.listdir(ref_dir)
            if f.endswith(('.wav', '.mp3', '.flac'))
        ]
        all_audio_paths.extend(ref_audio_files)
    preload_audio_cache(all_audio_paths, sr=16000)

    results = {}
    file_num = len(audio_files)

    # 计算无参考指标(并行)
    no_ref_metrics = [m for m in selected_metrics if m in NO_REF_METRICS]
    if no_ref_metrics:
        no_ref_results = mos_compute.compute_all_no_ref(audio_files, no_ref_metrics)
        results.update(no_ref_results)
    else:
        # 填充0值
        results.update({
            'OVRL': [0.0]*file_num, 'SIG': [0.0]*file_num, 'BAK': [0.0]*file_num, 'P808_MOS': [0.0]*file_num,
            'mos_pred': [0.0]*file_num, 'noi_pred': [0.0]*file_num, 'dis_pred': [0.0]*file_num,
            'col_pred': [0.0]*file_num, 'loud_pred': [0.0]*file_num,
            'scoreq': [0.0]*file_num, 'utmos': [0.0]*file_num,
            'judge_overall': [0.0]*file_num, 'judge_recall': [0.0]*file_num,
            'judge_precision': [0.0]*file_num, 'judge_faithfulness': [0.0]*file_num,
            **{k: [None]*file_num for k in SNR_RESULT_KEYS}   # None 哨兵口径
        })

    # 计算有参考指标(并行)
    print(f"[compute_mos_scores] has_reference={has_reference}, selected_metrics={selected_metrics}")
    if has_reference:
        ref_metrics = [m for m in selected_metrics if m in ['pesq', 'stoi', 'sisdr', 'wer', 'tcf']]
        print(f"[compute_mos_scores] ref_metrics={ref_metrics}")
        if ref_metrics:
            logger.info(f"[MOS计算] 开始计算有参考指标: {ref_metrics}")
            ref_results = mos_compute.compute_all_with_ref(audio_files, ref_dir, ref_metrics, precomputed_wer=precomputed_wer)
            logger.info(f"[MOS计算] 有参考指标计算完成，共 {len(ref_results)} 个指标")
            results.update(ref_results)
        else:
            print(f"[compute_mos_scores] 无参考指标需要计算，填充0值")
            # 填充0值
            results.update({
                'STOI': [0.0]*file_num, 'SISDR': [0.0]*file_num, 'pesq': [0.0]*file_num,
                'wer': [0.0]*file_num, 'wcorr': [0.0]*file_num, 'tcf': [0.0]*file_num
            })
    else:
        print(f"[compute_mos_scores] 无参考音频，填充0值")
        # 填充0值
        results.update({
            'STOI': [0.0]*file_num, 'SISDR': [0.0]*file_num, 'pesq': [0.0]*file_num,
            'wer': [0.0]*file_num, 'wcorr': [0.0]*file_num, 'tcf': [0.0]*file_num
        })

    # 计算最终得分
    final_scores = mos_compute.compute_final_scores(results, audio_files, has_reference, selected_metrics)
    results['final_scores'] = final_scores

    return results


def compute_final_mos_scores(results: Dict, audio_files: List[str], has_reference: bool,
                             selected_metrics: Optional[List[str]] = None,
                             weights: Optional[Dict] = None) -> List[float]:
    """统一最终得分计算（与原版 mos_calculator.py / mos.py 内联公式保持一致）

    与 MOSCompute.compute_final_scores 的差异：PESQ 与 SISDR 的归一化
    采用原版公式，确保优化版与原版给出一致的最终分。
      - SISDR: 5 / (1 + exp(-sisdr / 10))
      - PESQ:  mos_lqo = 0.999 + 4/(1+exp(-1.4945*pesq+4.6607))，
               再 (mos_lqo - 1) * (5 / 3.64)
    """
    if selected_metrics is None:
        selected_metrics = ['pesq', 'stoi', 'sisdr', 'wer', 'tcf', 'dnsmos', 'nisqa', 'scoreq', 'utmos'] + list(DNSMOSC_PRO_DEFAULT_KEYS)
    file_num = len(audio_files)

    def _gv(key, idx):
        # 2026-11-21 评审修复（P0-4）：缺失/失败的指标返回 None 而非 0.0。
        # 原实现把「计算失败」当「音质极差 0 分」计入加权综合分，
        # 一次模型 OOM 可让整批文件综合分凭空掉 1.2 分且无任何标记。
        if key in results and idx < len(results[key]):
            val = results[key][idx]
            return float(val) if isinstance(val, (int, float)) else None
        return None

    def _rel(key: str) -> float:
        return METRIC_RELIABILITY.get(key, METRIC_RELIABILITY_DEFAULT)

    final_scores = []
    for i in range(file_num):
        pairs: List[Tuple[float, float]] = []  # (归一化后分数, 可靠度权重)
        # v != 0.0 统一剔除失败补零（2026-11-21 P0-4 口径）
        if 'nisqa' in selected_metrics:
            pairs.extend([(v, _rel(k)) for k in ['mos_pred', 'noi_pred', 'dis_pred', 'col_pred', 'loud_pred']
                          if (v := _gv(k, i)) is not None and v != 0.0])
        if 'dnsmos' in selected_metrics:
            pairs.extend([(v, _rel(k)) for k in ['OVRL', 'SIG', 'BAK', 'P808_MOS']
                          if (v := _gv(k, i)) is not None and v != 0.0])
        if 'scoreq' in selected_metrics:
            v = _gv('scoreq', i)
            if v is not None and v != 0.0:
                pairs.append((v, _rel('scoreq')))
        if 'utmos' in selected_metrics:
            v = _gv('utmos', i)
            if v is not None and v != 0.0:
                pairs.append((v, _rel('utmos')))
        # SAM-Audio Judge（恒等口径）：补测主观相关性前仅 judge_overall 计入加权
        # （0.5×4 维牵引过大且三维间高度相关），其余三维只出分不计权
        if 'sam_judge' in selected_metrics:
            v = _gv('judge_overall', i)
            # 可靠度已归零（实测不相关）：权重 0 不追加 pair，
            # 避免极端情况下混入 _weighted_mean 的等权退化分支
            if v is not None and v != 0.0 and _rel('judge_overall') > 0:
                pairs.append((v, _rel('judge_overall')))
        # DNSMOS-C / DNSMOSPro 子指标：已是 1~5 MOS 分，直接并入加权
        for vk, _, _ in DNSMOSC_PRO_VARIANTS:
            if vk in selected_metrics:
                v = _gv(vk, i)
                if v is not None and v != 0.0:
                    pairs.append((v, _rel(vk)))
        if has_reference:
            stoi = _gv('STOI', i)
            if stoi is not None and stoi != 0.0:
                pairs.append(((stoi + 1) * 2.5, _rel('STOI')))
            sisdr = _gv('SISDR', i)
            if sisdr is not None and sisdr != 0.0:
                pairs.append((5 / (1 + np.exp(-sisdr / 10)), _rel('SISDR')))
            pesq_val = _gv('pesq', i)
            if pesq_val is not None and pesq_val != 0.0:
                mos_lqo = 0.999 + 4 / (1 + np.exp(-1.4945 * pesq_val + 4.6607))
                pairs.append(((mos_lqo - 1) * (5 / 3.64), _rel('pesq')))
            wer = _gv('wer', i)
            if wer is not None and wer != 0.0:
                pairs.append(((1 - wer) * 5, _rel('wer')))
            wcorr = _gv('wcorr', i)
            if wcorr is not None and wcorr != 0.0:
                pairs.append((wcorr * 5, _rel('wcorr')))
            tcf = _gv('tcf', i)
            if tcf is not None and tcf != 0.0:
                pairs.append((tcf * 5, _rel('tcf')))
        # 2026-11-21 评审修复（P0-4）：全部指标缺失/失败时返回 None（结果表显示为缺项），
        # 而不是 _weighted_mean([]) 的 0.0——后者把「计算失败」伪装成「音质极差」。
        final_scores.append(_weighted_mean(pairs) if pairs else None)
    return final_scores


def get_performance_report() -> Dict:
    """获取性能报告"""
    return mos_compute.get_performance_report()


def reset_performance_tracking():
    """重置性能跟踪"""
    mos_compute.reset_performance()
