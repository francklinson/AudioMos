"""
GPU 设备管理器 — 多卡自动使用策略

职责:
1. 启动时枚举所有可见 GPU；单卡环境退化为现有行为（零回归风险）
2. get_idle_gpu(): 按各卡空闲显存排序，返回最闲的一张卡 id
3. get_device_for_task(): 为每个评分任务分配一张最闲卡（单任务内单卡执行）

设计原则:
- 仅在检测到多卡（device_count > 1）时启用多卡逻辑；单卡环境完全保持原行为
- 线程安全：评分任务在线程池中并发提交，设备分配需加锁
- 不修改 CUDA_VISIBLE_DEVICES：保留全部卡可见，由本管理器按需 set_device

显存/设备名查询改走 NVML（app/core/nvml_utils.py），不再调用
torch.cuda.mem_get_info / get_device_properties。
原因：torch.cuda 的这两个 API 会在被查询的卡上初始化 CUDA primary
context，每张卡因此常驻 ~300-600MB 显存——即使从未在该卡加载模型。
NVML 与 PyTorch CUDA 上下文互相独立，查询不占显存。
设备数量仍用 torch.cuda.device_count()（它内部已优先走 NVML 且不建 context）。
"""
import threading
import logging
from typing import List, Optional, Dict

from app.core.nvml_utils import get_nvml_helper

logger = logging.getLogger("audiomos")


class GPUDeviceManager:
    """多卡设备管理器单例"""

    def __init__(self):
        self._lock = threading.Lock()
        self._cuda_available = False
        self._device_count = 0
        self._multi_gpu = False  # 是否启用多卡策略
        self._probe()

    def _probe(self):
        """启动时探测 GPU 环境"""
        try:
            import torch
            self._cuda_available = torch.cuda.is_available()
            if self._cuda_available:
                self._device_count = torch.cuda.device_count()
                self._multi_gpu = self._device_count > 1
                # 设备名走 NVML，避免 get_device_name 在每张卡建 CUDA 上下文
                names = []
                nvml = get_nvml_helper()
                for i in range(self._device_count):
                    name = nvml.get_device_name(i)
                    names.append(f"GPU{i}:{name if name else 'unknown'}")
                logger.info(
                    f"[GPU设备管理] CUDA可用，检测到 {self._device_count} 张GPU: {names}"
                )
                if self._multi_gpu:
                    logger.info("[GPU设备管理] 多卡环境，启用自动选择最闲卡策略")
                else:
                    logger.info("[GPU设备管理] 单卡环境，保持现有设备行为")
            else:
                logger.warning("[GPU设备管理] CUDA不可用，使用CPU模式")
        except ImportError:
            logger.warning("[GPU设备管理] torch未安装，使用CPU模式")
            self._cuda_available = False

    # ── 属性 ────────────────────────────────────────────
    @property
    def cuda_available(self) -> bool:
        return self._cuda_available

    @property
    def device_count(self) -> int:
        return self._device_count

    @property
    def multi_gpu(self) -> bool:
        """是否启用多卡策略（device_count > 1）"""
        return self._multi_gpu

    # ── 显存探测 ────────────────────────────────────────
    def get_gpu_free_memory_mb(self, gpu_id: int) -> Optional[float]:
        """
        获取指定GPU的空闲显存(MB)，失败返回None。
        优先走 NVML（不建 CUDA 上下文，不占显存）；
        NVML 不可用时回退 torch.cuda.mem_get_info（会在该卡建上下文）。
        """
        if not self._cuda_available or gpu_id >= self._device_count:
            return None
        # 优先 NVML
        nvml = get_nvml_helper()
        free_bytes = nvml.get_free_memory_bytes(gpu_id)
        if free_bytes is not None:
            return free_bytes / (1024 ** 2)
        # 回退：torch（会在该卡建 CUDA 上下文，仅作兜底）
        try:
            import torch
            free, _total = torch.cuda.mem_get_info(gpu_id)
            return free / (1024 ** 2)
        except Exception as e:
            logger.debug(f"[GPU设备管理] 获取GPU{gpu_id}显存失败: {e}")
            return None

    def get_all_gpu_status(self) -> List[Dict]:
        """获取所有GPU的显存状态（用于日志/监控）。走 NVML，不占显存。"""
        if not self._cuda_available:
            return []
        status = []
        nvml = get_nvml_helper()
        for i in range(self._device_count):
            free_bytes = nvml.get_free_memory_bytes(i)
            total_bytes = nvml.get_total_memory_bytes(i)
            name = nvml.get_device_name(i)
            free_mb = free_bytes / (1024 ** 2) if free_bytes is not None else None
            total_mb = total_bytes / (1024 ** 2) if total_bytes is not None else None
            status.append({
                "gpu_id": i,
                "name": name if name else f"GPU{i}",
                "total_mb": round(total_mb, 1) if total_mb is not None else None,
                "free_mb": round(free_mb, 1) if free_mb is not None else None,
                "used_pct": round((1 - free_mb / total_mb) * 100, 1)
                    if (free_mb is not None and total_mb) else None,
            })
        return status

    # ── 设备分配 ────────────────────────────────────────
    def get_idle_gpu(self) -> int:
        """
        返回空闲显存最多的一张GPU id。
        单卡时直接返回0；CPU模式返回-1。
        """
        if not self._cuda_available:
            return -1
        if self._device_count <= 1:
            return 0

        # 多卡：按空闲显存降序选最闲的卡
        best_gpu = 0
        best_free = -1.0
        for i in range(self._device_count):
            free_mb = self.get_gpu_free_memory_mb(i)
            if free_mb is not None and free_mb > best_free:
                best_free = free_mb
                best_gpu = i

        logger.debug(
            f"[GPU设备管理] 选择最闲卡: GPU{best_gpu} "
            f"(空闲 {best_free:.0f}MB)"
        )
        return best_gpu

    def get_device_for_task(self) -> int:
        """
        为一个评分任务分配设备：
        - CPU模式: 返回 -1
        - 单卡: 返回 0
        - 多卡: 返回当前空闲显存最多的卡

        分配后调用方应 torch.cuda.set_device(gpu_id) 再加载/运行模型。
        线程安全：get_idle_gpu 内部读取 mem_get_info 是线程安全的。
        """
        with self._lock:
            return self.get_idle_gpu()

    def set_active_device(self, gpu_id: int) -> None:
        """设置当前线程的默认CUDA设备"""
        if not self._cuda_available or gpu_id < 0:
            return
        try:
            import torch
            if gpu_id < self._device_count:
                torch.cuda.set_device(gpu_id)
        except Exception as e:
            logger.error(f"[GPU设备管理] 设置设备GPU{gpu_id}失败: {e}")


# ── 全局单例 ──
_gpu_device_manager: Optional[GPUDeviceManager] = None
_singleton_lock = threading.Lock()


def init_gpu_device_manager() -> GPUDeviceManager:
    """初始化全局 GPUDeviceManager 单例"""
    global _gpu_device_manager
    with _singleton_lock:
        if _gpu_device_manager is not None:
            logger.warning("[GPU设备管理] 管理器已存在，跳过重复初始化")
            return _gpu_device_manager
        _gpu_device_manager = GPUDeviceManager()
        return _gpu_device_manager


def get_gpu_device_manager() -> Optional[GPUDeviceManager]:
    """获取全局 GPUDeviceManager 单例"""
    return _gpu_device_manager
