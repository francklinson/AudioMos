"""
GPU显存监控守护线程
长期运行防护,防止显存泄漏

显存统计口径：本进程在指定 GPU 上的占用（NVML 按进程查询，
必要时回退 torch.cuda.memory_allocated），不再看整卡总显存——
同机其他服务的显存增长与本服务无关，不应触发本服务的清理告警。
"""
import os
import time
import threading
import logging
from typing import Optional, Callable, Dict, List, Any

logger = logging.getLogger("audiomos")


class GPUMemoryMonitor:
    """GPU显存监控守护线程"""
    
    def __init__(
        self,
        check_interval: float = 60.0,
        gpu_id: int = 0,  # 监控指定的GPU ID
        warning_threshold_mb: float = 20_000,
        critical_threshold_mb: float = 23_000,
        cleanup_callback: Optional[Callable] = None,
    ):
        """
        Args:
            check_interval: 检查间隔(秒)
            gpu_id: 监控的GPU设备ID(默认0)
            warning_threshold_mb: 警告阈值(MB)
            critical_threshold_mb: 严重阈值(MB)
            cleanup_callback: 清理回调函数
        """
        self.gpu_id = gpu_id
        self.check_interval = check_interval
        self.warning_threshold_mb = warning_threshold_mb
        self.critical_threshold_mb = critical_threshold_mb
        self.cleanup_callback = cleanup_callback
        self._running = False
        self._thread = None
        self._history: List[Dict[str, Any]] = []  # 显存历史记录
        self._cuda_available = False
        self._pid = os.getpid()
        self._nvml_note_logged = False  # 是否已记录过 NVML 回退日志
        
        # 检查CUDA可用性
        try:
            import torch
            self._cuda_available = torch.cuda.is_available()
            if self._cuda_available:
                logger.info(f"[GPU监控] CUDA可用 - 设备: {torch.cuda.get_device_name(self.gpu_id)} (GPU ID: {self.gpu_id})")
            else:
                logger.warning("[GPU监控] CUDA不可用,监控线程将跳过启动")
        except ImportError:
            logger.warning("[GPU监控] torch未安装,监控线程将跳过启动")
            self._cuda_available = False
        
    def start(self):
        """启动监控线程"""
        if not self._cuda_available:
            logger.warning("[GPU监控] CUDA不可用,监控线程跳过启动")
            return
        
        self._running = True
        self._thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._thread.start()
        logger.info(
            f"[GPU监控] 监控线程已启动 "
            f"(GPU ID={self.gpu_id}, 间隔={self.check_interval}s, "
            f"警告阈值={self.warning_threshold_mb:.0f}MB, "
            f"严重阈值={self.critical_threshold_mb:.0f}MB)"
        )
        
    def stop(self):
        """停止监控线程"""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5.0)
        logger.info("[GPU监控] 监控线程已停止")
        
    def _get_process_memory_mb(self) -> Optional[float]:
        """获取本进程在指定 GPU 上的显存占用(MB)。

        优先走 NVML 按进程查询（不触碰 CUDA 上下文、只统计本进程）；
        NVML 不可用时回退 torch.cuda.memory_allocated（仅统计 torch
        已分配部分，不含 CUDA context 和其他运行时，偏保守但不会
        把别人的显存算进来）。查询失败返回 None，调用方跳过本轮判断。
        """
        try:
            from app.core.nvml_utils import get_nvml_helper
            nvml = get_nvml_helper()
            if nvml.available:
                used_bytes = nvml.get_process_used_memory_bytes(self.gpu_id, self._pid)
                if used_bytes is not None:
                    return used_bytes / 1024**2
        except Exception as e:
            if not self._nvml_note_logged:
                logger.warning(f"[GPU监控] NVML 进程显存查询失败,回退torch统计: {e}")
                self._nvml_note_logged = True
        # 回退：torch 已分配显存（本进程口径）
        try:
            import torch
            return torch.cuda.memory_allocated(self.gpu_id) / 1024**2
        except Exception:
            return None

    def _get_total_memory_mb(self) -> Optional[float]:
        """获取指定 GPU 总显存(MB)，优先 NVML，失败返回 None。"""
        try:
            from app.core.nvml_utils import get_nvml_helper
            nvml = get_nvml_helper()
            if nvml.available:
                total_bytes = nvml.get_total_memory_bytes(self.gpu_id)
                if total_bytes is not None:
                    return total_bytes / 1024**2
        except Exception:
            pass
        return None

    def _monitor_loop(self):
        """监控循环(后台线程)"""
        import torch
        
        while self._running:
            try:
                # 本进程在指定GPU上的显存占用（NVML按进程统计，回退torch）
                allocated_mb = self._get_process_memory_mb()
                if allocated_mb is None:
                    # 查询失败（如GPU刚被卸载），跳过本轮，不写入历史
                    time.sleep(self.check_interval)
                    continue

                reserved_mb = allocated_mb  # 口径统一为本进程占用，不再单独读reserved
                total_mb = self._get_total_memory_mb()
                if total_mb is None:
                    total_mb = 24_000  # NVML失败时的兜底估计，仅用于利用率展示
                
                # 记录历史
                self._history.append({
                    "timestamp": time.time(),
                    "allocated_mb": allocated_mb,
                    "reserved_mb": reserved_mb,
                    "utilization_pct": (allocated_mb / total_mb) * 100,
                    "gpu_id": self.gpu_id,
                })
                
                # 保留最近1小时数据(最多60条)
                if len(self._history) > 60:
                    self._history.pop(0)
                
                # ── 状态判断 ──
                if allocated_mb > self.critical_threshold_mb:
                    logger.critical(
                        f"[GPU监控] ⚠️ GPU {self.gpu_id} 显存严重超限: {allocated_mb:.1f}MB "
                        f"(阈值={self.critical_threshold_mb:.1f}MB, "
                        f"利用率={allocated_mb/total_mb*100:.1f}%)"
                    )
                    
                    # 触发紧急清理
                    if self.cleanup_callback:
                        logger.critical("[GPU监控] 执行紧急清理回调...")
                        try:
                            self.cleanup_callback()
                        except Exception as e:
                            logger.error(f"[GPU监控] 清理回调执行失败: {e}")
                    
                    # 强制清理缓存池（empty_cache 的 device 参数仅在 PyTorch 2.4+ 支持，旧版本降级为不传 device）
                    try:
                        torch.cuda.empty_cache(self.gpu_id)
                    except TypeError:
                        torch.cuda.empty_cache()
                    logger.critical(f"[GPU监控] 已强制清理GPU {self.gpu_id} 缓存池碎片")
                    
                    # 再次检查
                    allocated_after = torch.cuda.memory_allocated(self.gpu_id) / 1024**2
                    freed_mb = allocated_mb - allocated_after
                    logger.critical(
                        f"[GPU监控] GPU {self.gpu_id} 清理后显存: {allocated_after:.1f}MB "
                        f"(释放碎片: {freed_mb:.1f}MB)"
                    )
                    
                elif allocated_mb > self.warning_threshold_mb:
                    logger.warning(
                        f"[GPU监控] ⚠️ GPU {self.gpu_id} 显存占用偏高: {allocated_mb:.1f}MB "
                        f"(阈值={self.warning_threshold_mb:.1f}MB, "
                        f"利用率={allocated_mb/total_mb*100:.1f}%)"
                    )
                    
                    # 定期生成报告(每5次检查)
                    if len(self._history) % 5 == 0:
                        self._generate_report()
                
                # ── 检测显存增长趋势 ──
                if len(self._history) >= 10:
                    recent = self._history[-10:]
                    time_span = recent[-1]["timestamp"] - recent[0]["timestamp"]
                    if time_span <= 0:
                        time_span = self.check_interval * 9
                    growth_rate = (
                        (recent[-1]["allocated_mb"] - recent[0]["allocated_mb"])
                        / time_span * 60  # MB/min
                    )

                    if growth_rate > 100:  # 每分钟增长>100MB
                        logger.warning(
                            f"[GPU监控] 检测到本进程显存持续增长: {growth_rate:.1f}MB/min"
                        )
                        logger.warning("[GPU监控] 可能存在显存泄漏,建议重启服务")

                        # 触发预防性清理
                        if self.cleanup_callback:
                            logger.warning("[GPU监控] 执行预防性清理...")
                            self.cleanup_callback()
                
            except Exception as e:
                logger.error(f"[GPU监控] 监控异常: {e}")
                import traceback
                logger.error(f"[GPU监控] 错误详情: {traceback.format_exc()}")
                
            time.sleep(self.check_interval)
    
    def _generate_report(self):
        """生成显存趋势报告"""
        if len(self._history) < 5:
            return
        
        recent = self._history[-5:]
        
        logger.info("[GPU监控] 显存趋势报告(最近5分钟):")
        for i, record in enumerate(recent, 1):
            logger.info(
                f"  {i}. {record['allocated_mb']:.1f}MB "
                f"/ {record['reserved_mb']:.1f}MB "
                f"(利用率: {record['utilization_pct']:.1f}%)"
            )
        
        # 计算变化趋势
        change = recent[-1]["allocated_mb"] - recent[0]["allocated_mb"]
        trend = "稳定" if abs(change) < 50 else ("增长" if change > 0 else "下降")
        
        logger.info(f"[GPU监控] 趋势: {trend} (变化{change:.1f}MB)")
    
    def get_status(self) -> Dict[str, Any]:
        """获取当前显存状态"""
        try:
            import torch
            
            if not torch.cuda.is_available():
                return {
                    "cuda_available": False,
                    "message": "CUDA不可用"
                }
            
            allocated_mb = torch.cuda.memory_allocated(self.gpu_id) / 1024**2
            reserved_mb = torch.cuda.memory_reserved(self.gpu_id) / 1024**2
            total_mb = torch.cuda.get_device_properties(self.gpu_id).total_memory / 1024**2
            
            return {
                "cuda_available": True,
                "gpu_id": self.gpu_id,
                "device_name": torch.cuda.get_device_name(self.gpu_id),
                "total_mb": round(total_mb, 1),
                "allocated_mb": round(allocated_mb, 1),
                "reserved_mb": round(reserved_mb, 1),
                "utilization_pct": round((allocated_mb / total_mb) * 100, 1),
                "history_length": len(self._history),
                "thresholds": {
                    "warning_mb": self.warning_threshold_mb,
                    "critical_mb": self.critical_threshold_mb,
                },
                "status": (
                    "critical" if allocated_mb > self.critical_threshold_mb
                    else "warning" if allocated_mb > self.warning_threshold_mb
                    else "normal"
                ),
            }
        except Exception as e:
            logger.error(f"[GPU监控] 获取状态失败: {e}")
            return {
                "cuda_available": False,
                "error": str(e)
            }
    
    def get_history(self, last_n: int = 10) -> List[Dict[str, Any]]:
        """获取最近N次显存记录"""
        return self._history[-last_n:] if len(self._history) >= last_n else self._history


# ── 紧急清理回调函数 ──
def emergency_gpu_cleanup():
    """紧急显存清理(当严重超限时执行)"""
    import torch

    # 清理前先看本进程实际占用（NVML口径），若本来就没占多少则跳过，
    # 避免误触发时空转刷日志
    import os
    used_before_mb = None
    try:
        from app.core.nvml_utils import get_nvml_helper
        nvml = get_nvml_helper()
        if nvml.available:
            # 不知道当前模型在哪张卡，取所有卡上本进程占用之和
            total = 0
            for gid in range(nvml.device_count):
                v = nvml.get_process_used_memory_bytes(gid, os.getpid())
                if v:
                    total += v
            used_before_mb = total / 1024**2
    except Exception:
        pass

    if used_before_mb is not None and used_before_mb < 512:
        logger.info(
            f"[GPU紧急清理] 本进程显存占用仅 {used_before_mb:.1f}MB，无需清理"
            "（历史误报多为其他进程占用，监控已改为按进程统计）"
        )
        return

    logger.critical("[GPU紧急清理] 开始清理...")

    # 1. 清理缓存池碎片
    torch.cuda.empty_cache()

    # 2. 同步GPU操作(确保所有操作完成)
    torch.cuda.synchronize()

    # 3. 再次清理
    torch.cuda.empty_cache()

    allocated_mb = torch.cuda.memory_allocated() / 1024**2
    logger.critical(f"[GPU紧急清理] 清理完成 - 当前显存: {allocated_mb:.1f}MB")


# ── 全局实例 ──
gpu_monitor: Optional[GPUMemoryMonitor] = None


def init_gpu_monitor(gpu_id: int = 0):
    """初始化GPU监控实例"""
    global gpu_monitor
    
    if gpu_monitor is not None:
        logger.warning("[GPU监控] 监控实例已存在,跳过重复初始化")
        return gpu_monitor
    
    gpu_monitor = GPUMemoryMonitor(
        check_interval=60.0,       # 每分钟检查一次
        gpu_id=gpu_id,  # 指定GPU ID
        warning_threshold_mb=20_000,  # 20GB警告
        critical_threshold_mb=23_000, # 23GB严重(24GB显存的95%)
        cleanup_callback=emergency_gpu_cleanup,
    )
    
    return gpu_monitor


def get_gpu_monitor() -> Optional[GPUMemoryMonitor]:
    """获取GPU监控实例"""
    return gpu_monitor