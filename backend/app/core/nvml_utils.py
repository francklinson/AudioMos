"""
NVML 显存探测工具（基于 ctypes，不依赖 pynvml）

为什么单独存在：
- 用 torch.cuda.mem_get_info / get_device_properties 查询每张卡显存，
  会让 PyTorch 在该卡上初始化 CUDA primary context，每张卡因此常驻
  ~300-600MB 显存（即使从未在该卡加载模型）。
- 改用 NVML（libnvidia-ml.so.1）直接查询，完全不触碰 PyTorch CUDA
  上下文，因此不会在卡上占显存。NVML 是 NVIDIA 官方监控库，与 PyTorch
  互相独立。

设计：
- 单例句柄：进程内只 init 一次，shutdown 时清理；未 init 或失败时所有
  查询返回 None，调用方回退到 torch.cuda（保持旧行为）。
- 线程安全：NVML C API 在 init 之后查询是线程安全的；init/shutdown
  自身加锁串行化。
"""
import ctypes
import logging
import threading
from typing import List, Optional, Dict

logger = logging.getLogger("audiomos")

# NVML 返回码：成功
_NVML_SUCCESS = 0

# NVML 内存信息结构体（字段顺序固定，勿改）
class _nvmlMemory_t(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


# nvmlProcessMemory_t：按本机驱动实际布局定义（在装 4090 的机器上实测，
# 返回的字节序为 pid 在前、version 在后，与 nvml.h 声明顺序不同，
# 勿按头文件顺序改回——改前请用 _test_process_query() 验证）
class _nvmlProcessMemory_t(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("version", ctypes.c_uint),
        ("usedGpuMemory", ctypes.c_ulonglong),
        ("gpuInstanceId", ctypes.c_uint),
        ("reserved0", ctypes.c_void_p),
        ("reserved1", ctypes.c_ulonglong),
        ("reserved2", ctypes.c_ulonglong),
        ("reserved3", ctypes.c_ulonglong),
    ]


# 列表查询的容器结构（头两个成员即 nvmlDeviceGetComputeRunningProcesses 的出参）
class _nvmlProcessMemorySample_t(ctypes.Structure):
    _anonymous_ = ("info",)
    _fields_ = [
        ("infoCount", ctypes.c_uint),
        ("refCount", ctypes.c_uint),
        ("info", _nvmlProcessMemory_t),
    ]


class NvmlHelper:
    """基于 ctypes 的 NVML 封装单例，仅提供显存/设备名查询。"""

    def __init__(self):
        self._lock = threading.Lock()
        self._handle = None  # CDLL 句柄
        self._initialized = False
        self._device_count = 0

    def init(self) -> bool:
        """加载并初始化 NVML。成功返回 True。重复调用幂等。"""
        with self._lock:
            if self._initialized:
                return True
            try:
                nvml = ctypes.CDLL("libnvidia-ml.so.1")
            except OSError as e:
                logger.debug(f"[NVML] 加载 libnvidia-ml.so.1 失败: {e}")
                return False
            # 显式声明 C 函数签名，避免 64 位平台指针/size_t 参数被隐式截断
            nvml.nvmlInit.restype = ctypes.c_int
            nvml.nvmlShutdown.restype = ctypes.c_int
            nvml.nvmlDeviceGetCount_v2.argtypes = [ctypes.POINTER(ctypes.c_int)]
            nvml.nvmlDeviceGetCount_v2.restype = ctypes.c_int
            nvml.nvmlDeviceGetHandleByIndex_v2.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
            nvml.nvmlDeviceGetHandleByIndex_v2.restype = ctypes.c_int
            nvml.nvmlDeviceGetMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_nvmlMemory_t)]
            nvml.nvmlDeviceGetMemoryInfo.restype = ctypes.c_int
            nvml.nvmlDeviceGetComputeRunningProcesses_v3.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,  # infoCount*（此处借用 sample 结构体首地址）
                ctypes.c_void_p,  # infos 数组
            ]
            nvml.nvmlDeviceGetComputeRunningProcesses_v3.restype = ctypes.c_int
            nvml.nvmlDeviceGetName.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint]
            nvml.nvmlDeviceGetName.restype = ctypes.c_int
            try:
                rc = nvml.nvmlInit()
                if rc != _NVML_SUCCESS:
                    logger.debug(f"[NVML] nvmlInit 失败 rc={rc}")
                    return False
                count = ctypes.c_int(-1)
                rc = nvml.nvmlDeviceGetCount_v2(ctypes.byref(count))
                if rc != _NVML_SUCCESS or count.value < 0:
                    logger.debug(f"[NVML] 获取设备数失败 rc={rc}")
                    nvml.nvmlShutdown()
                    return False
                self._handle = nvml
                self._device_count = count.value
                self._initialized = True
                logger.info(
                    f"[NVML] 初始化成功，检测到 {self._device_count} 张GPU"
                    "（显存查询走NVML，不触发PyTorch CUDA上下文）"
                )
                return True
            except Exception as e:
                logger.debug(f"[NVML] 初始化异常: {e}")
                return False

    def shutdown(self) -> None:
        """关闭 NVML。"""
        with self._lock:
            if not self._initialized or self._handle is None:
                return
            try:
                self._handle.nvmlShutdown()
            except Exception:
                pass
            self._handle = None
            self._initialized = False
            self._device_count = 0

    @property
    def available(self) -> bool:
        return self._initialized

    @property
    def device_count(self) -> int:
        return self._device_count

    def _get_handle(self, gpu_id: int) -> Optional[ctypes.c_void_p]:
        """获取指定 GPU 的设备句柄。"""
        if not self._initialized or self._handle is None:
            return None
        if gpu_id < 0 or gpu_id >= self._device_count:
            return None
        handle = ctypes.c_void_p()
        rc = self._handle.nvmlDeviceGetHandleByIndex_v2(gpu_id, ctypes.byref(handle))
        if rc != _NVML_SUCCESS:
            logger.debug(f"[NVML] 获取GPU{gpu_id}句柄失败 rc={rc}")
            return None
        return handle

    def get_process_used_memory_bytes(self, gpu_id: int, pid: int) -> Optional[int]:
        """返回指定 GPU 上某进程占用的显存(字节)，失败返回 None。

        供监控使用：只统计本进程的显存，避免其他进程（同机其他服务）
        的显存增长误触发本服务的清理/告警。
        """
        handle = self._get_handle(gpu_id)
        if handle is None:
            return None
        nvml = self._handle
        proc_version = ctypes.sizeof(_nvmlProcessMemory_t) | (1 << 16)
        # NVML 返回码：容量不足（首次探测调用在卡上有进程时的预期返回）
        _NVML_ERROR_INSUFFICIENT_SIZE = 7
        try:
            # 第一次调用：容量置 0，只获取实际进程数
            # （返回 INSUFFICIENT_SIZE 表示卡上有进程，属于预期；SUCCESS 表示无进程）
            sample = _nvmlProcessMemorySample_t()
            sample.info.version = proc_version  # 实测驱动忽略该字段，防御性保留
            rc = nvml.nvmlDeviceGetComputeRunningProcesses_v3(
                handle, ctypes.byref(sample), ctypes.byref(sample)
            )
            if rc == _NVML_SUCCESS:
                return 0  # 卡上没有任何计算进程
            if rc != _NVML_ERROR_INSUFFICIENT_SIZE:
                logger.debug(f"[NVML] 获取GPU{gpu_id}进程显存列表失败 rc={rc}")
                return None
            count = sample.infoCount
            if count == 0:
                return 0
            # 第二次调用：按进程数分配数组并填充
            infos = (_nvmlProcessMemory_t * count)()
            for info in infos:
                info.version = proc_version
            rc = nvml.nvmlDeviceGetComputeRunningProcesses_v3(
                handle, ctypes.byref(sample), ctypes.byref(infos)
            )
            if rc != _NVML_SUCCESS:
                logger.debug(f"[NVML] 获取GPU{gpu_id}进程显存列表(重试)失败 rc={rc}")
                return None
            for info in infos[: sample.infoCount]:
                if info.pid == pid:
                    return int(info.usedGpuMemory)
            return 0
        except Exception as e:
            logger.debug(f"[NVML] 查询进程显存异常: {e}")
            return None

    def get_free_memory_bytes(self, gpu_id: int) -> Optional[int]:
        """返回指定 GPU 空闲显存(字节)，失败返回 None。"""
        handle = self._get_handle(gpu_id)
        if handle is None:
            return None
        mem = _nvmlMemory_t()
        rc = self._handle.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(mem))
        if rc != _NVML_SUCCESS:
            logger.debug(f"[NVML] 获取GPU{gpu_id}显存失败 rc={rc}")
            return None
        return int(mem.free)

    def get_total_memory_bytes(self, gpu_id: int) -> Optional[int]:
        """返回指定 GPU 总显存(字节)，失败返回 None。"""
        handle = self._get_handle(gpu_id)
        if handle is None:
            return None
        mem = _nvmlMemory_t()
        rc = self._handle.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(mem))
        if rc != _NVML_SUCCESS:
            return None
        return int(mem.total)

    def get_device_name(self, gpu_id: int) -> Optional[str]:
        """返回指定 GPU 名称，失败返回 None。"""
        handle = self._get_handle(gpu_id)
        if handle is None:
            return None
        buf = ctypes.create_string_buffer(256)
        rc = self._handle.nvmlDeviceGetName(handle, buf, 256)
        if rc != _NVML_SUCCESS:
            return None
        try:
            return buf.value.decode("utf-8", errors="replace")
        except Exception:
            return None


# ── 全局单例 ──
_nvml_helper: Optional[NvmlHelper] = None
_singleton_lock = threading.Lock()


def get_nvml_helper() -> NvmlHelper:
    """获取全局 NvmlHelper 单例（惰性初始化）。"""
    global _nvml_helper
    if _nvml_helper is not None:
        return _nvml_helper
    with _singleton_lock:
        if _nvml_helper is None:
            helper = NvmlHelper()
            helper.init()
            _nvml_helper = helper
        return _nvml_helper


def shutdown_nvml_helper() -> None:
    """关闭全局 NvmlHelper 单例（服务退出时调用）。"""
    global _nvml_helper
    if _nvml_helper is not None:
        _nvml_helper.shutdown()
        _nvml_helper = None
