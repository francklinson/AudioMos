"""
GPU 显存闲时释放守护线程

策略（空闲超时卸载全部模型）：
- 跟踪最后一次评分活动的时刻
- 若超过配置阈值（idle_timeout_seconds，默认 600s=10分钟）无评分任务，
  则调用 mos_compute.unload_all_models() 把所有模型权重从显存卸载，
  并清空 PyTorch 缓存池，最大化释放显存给其他进程
- 下次评分任务到来时由 MOSCompute.ensure_models_loaded() 按需重载（有冷启动延迟）

设计要点：
- 仅在 GPU 可用且配置启用（idle_release_enabled）时启动
- 卸载前二次确认仍处于空闲状态（避免与刚到来的任务竞争）
- 通过 mark_activity() 在任务开始/结束时刷新空闲计时
- 线程安全，daemon 线程，随服务关闭而停止
"""
import time
import threading
import logging
from typing import Optional, Callable

logger = logging.getLogger("audiomos")


class GPUIdleReleaser:
    """GPU显存闲时释放守护线程"""

    def __init__(
        self,
        unload_callback: Callable[[], None],
        is_busy_callback: Optional[Callable[[], bool]] = None,
        idle_timeout: float = 600.0,
        check_interval: float = 60.0,
    ):
        """
        Args:
            unload_callback: 空闲超时时调用的卸载函数（通常为 mos_compute.unload_all_models）
            is_busy_callback: 返回当前是否有任务在处理中（避免卸载正在使用的模型）
            idle_timeout: 空闲超时阈值(秒)，超过则触发卸载
            check_interval: 守护线程检查间隔(秒)
        """
        self._unload_callback = unload_callback
        self._is_busy_callback = is_busy_callback or (lambda: False)
        self._idle_timeout = idle_timeout
        self._check_interval = check_interval
        self._last_activity_time = time.time()
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._unloaded = False  # 是否已处于卸载状态（避免重复卸载）

    def mark_activity(self):
        """标记一次评分活动（任务开始/结束/进度更新时调用），刷新空闲计时"""
        with self._lock:
            self._last_activity_time = time.time()
            # 有活动意味着模型已在使用，重置卸载状态
            if self._unloaded:
                logger.debug("[闲时释放] 检测到新活动，卸载状态重置（模型将由首任务重载）")
                self._unloaded = False

    def _seconds_idle(self) -> float:
        with self._lock:
            return time.time() - self._last_activity_time

    def start(self):
        """启动守护线程"""
        if self._running:
            logger.warning("[闲时释放] 守护线程已在运行，跳过重复启动")
            return
        self._running = True
        self._last_activity_time = time.time()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="gpu-idle-releaser")
        self._thread.start()
        logger.info(
            f"[闲时释放] 守护线程已启动 "
            f"(空闲超时={self._idle_timeout:.0f}s, 检查间隔={self._check_interval:.0f}s)"
        )

    def stop(self):
        """停止守护线程"""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5.0)
        logger.info("[闲时释放] 守护线程已停止")

    def _loop(self):
        """守护循环"""
        while self._running:
            try:
                time.sleep(self._check_interval)
                if not self._running:
                    break

                # 已卸载则无需再次检查，等待新活动重置
                if self._unloaded:
                    continue

                # 有任务在处理中，刷新计时避免误卸载
                if self._is_busy_callback():
                    with self._lock:
                        self._last_activity_time = time.time()
                    continue

                idle_sec = self._seconds_idle()
                if idle_sec >= self._idle_timeout:
                    logger.info(
                        f"[闲时释放] 空闲已达 {idle_sec:.0f}s "
                        f"(阈值={self._idle_timeout:.0f}s)，开始卸载GPU模型..."
                    )
                    # 二次确认：卸载前再次检查是否有任务
                    if self._is_busy_callback():
                        logger.info("[闲时释放] 卸载前检测到任务开始，取消本次卸载")
                        with self._lock:
                            self._last_activity_time = time.time()
                        continue
                    try:
                        self._unload_callback()
                        self._unloaded = True
                        logger.info("[闲时释放] ✓ GPU模型已卸载，显存已释放，等待下次任务按需重载")
                    except Exception as e:
                        logger.error(f"[闲时释放] 卸载失败: {e}")
                        import traceback
                        logger.error(f"[闲时释放] 错误详情: {traceback.format_exc()}")
            except Exception as e:
                logger.error(f"[闲时释放] 守护循环异常: {e}")


# ── 全局单例 ──
_gpu_idle_releaser: Optional[GPUIdleReleaser] = None


def init_gpu_idle_releaser(
    unload_callback: Callable[[], None],
    is_busy_callback: Optional[Callable[[], bool]] = None,
    idle_timeout: float = 600.0,
    check_interval: float = 60.0,
) -> GPUIdleReleaser:
    """初始化全局 GPUIdleReleaser 单例"""
    global _gpu_idle_releaser
    if _gpu_idle_releaser is not None:
        logger.warning("[闲时释放] 实例已存在，跳过重复初始化")
        return _gpu_idle_releaser
    _gpu_idle_releaser = GPUIdleReleaser(
        unload_callback=unload_callback,
        is_busy_callback=is_busy_callback,
        idle_timeout=idle_timeout,
        check_interval=check_interval,
    )
    return _gpu_idle_releaser


def get_gpu_idle_releaser() -> Optional[GPUIdleReleaser]:
    """获取全局 GPUIdleReleaser 单例"""
    return _gpu_idle_releaser


def mark_gpu_activity():
    """便捷函数：标记一次GPU活动（刷新空闲计时）"""
    if _gpu_idle_releaser is not None:
        _gpu_idle_releaser.mark_activity()
