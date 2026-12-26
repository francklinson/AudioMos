"""
任务元数据持久化仓库

职责：
- 把每个 MOS 任务的元数据（状态/用户/指标/结果文件路径等）以每任务一个
  JSON 文件的形式落盘，使任务列表在服务重启后不丢失。
- 结果 xlsx 本身已由 mos.py 存盘，本仓库只索引元数据，用于分页和按日期归类。

存储位置：{result_dir}/_tasks/{task_id}.json
  - 复用 result_dir，集中管理结果与元数据，零额外配置。
  - 以 `_` 开头的目录名与 `{task_id}_results.xlsx` 文件命名空间不冲突。

线程安全：所有写操作经 asyncio.Lock 串行化；文件 IO（同步）放线程池执行，
避免阻塞事件循环。
"""
import asyncio
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

logger = logging.getLogger("audiomos")

# 子目录名（位于 result_dir 之下）
_TASKS_SUBDIR = "_tasks"


class TaskStore:
    """每任务一 JSON 的元数据持久化仓库（单例）"""

    def __init__(self, result_dir: str):
        self._dir = Path(result_dir) / _TASKS_SUBDIR
        self._dir.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()

    def _path(self, task_id: str) -> Path:
        return self._dir / f"{task_id}.json"

    async def save(self, task: dict) -> None:
        """
        保存/覆盖一个任务元数据。task 至少需含 task_id。
        其余字段原样写入（created_at/updated_at/status/user/...）。
        """
        task_id = task.get("task_id")
        if not task_id:
            logger.warning("[TaskStore] 保存失败：缺少 task_id")
            return
        path = self._path(task_id)
        async with self._lock:
            try:
                payload = json.dumps(task, ensure_ascii=False, indent=2)
                await asyncio.to_thread(self._write_file, path, payload)
            except Exception as e:
                logger.error(f"[TaskStore] 保存失败 {task_id}: {e}")

    @staticmethod
    def _write_file(path: Path, payload: str) -> None:
        # 先写临时文件再原子替换，避免写一半被读到
        tmp = path.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(payload)
        os.replace(tmp, path)

    async def delete(self, task_id: str) -> None:
        """删除一个任务的元数据文件。"""
        if not task_id:
            return
        path = self._path(task_id)
        async with self._lock:
            try:
                await asyncio.to_thread(self._safe_unlink, path)
            except Exception as e:
                logger.error(f"[TaskStore] 删除失败 {task_id}: {e}")

    @staticmethod
    def _safe_unlink(path: Path) -> None:
        try:
            if path.exists():
                path.unlink()
        except Exception:
            pass

    async def load_all(self) -> Dict[str, dict]:
        """
        启动时全量读取所有任务元数据到内存。
        返回 {task_id: task_dict}。损坏的文件跳过并告警。
        注意：此方法是协程，需在事件循环中 await。模块顶层恢复请用
        load_all_sync()——因为 mos.py 在运行中的事件循环内被 import，
        无法用 asyncio.run() 调用本方法。
        """
        loop = asyncio.get_event_loop()
        files = await loop.run_in_executor(None, self._list_files)
        if not files:
            return {}

        result: Dict[str, dict] = {}
        for path in files:
            try:
                d = await loop.run_in_executor(None, self._read_file, path)
                if d and d.get("task_id"):
                    result[d["task_id"]] = d
            except Exception as e:
                logger.warning(f"[TaskStore] 读取任务文件失败 {path}: {e}")
        logger.info(f"[TaskStore] 从持久化恢复 {len(result)} 个任务元数据")
        return result

    def load_all_sync(self) -> Dict[str, dict]:
        """
        同步版全量加载（供模块导入期使用，无需事件循环）。
        返回 {task_id: task_dict}。损坏的文件跳过并告警。
        """
        files = self._list_files()
        if not files:
            return {}
        result: Dict[str, dict] = {}
        for path in files:
            try:
                d = self._read_file(path)
                if d and d.get("task_id"):
                    result[d["task_id"]] = d
            except Exception as e:
                logger.warning(f"[TaskStore] 读取任务文件失败 {path}: {e}")
        logger.info(f"[TaskStore] 从持久化恢复 {len(result)} 个任务元数据")
        return result

    def _list_files(self):
        try:
            return sorted(self._dir.glob("*.json"))
        except Exception:
            return []

    @staticmethod
    def _read_file(path: Path) -> Optional[dict]:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)


# ── 全局单例 ──
_task_store: Optional[TaskStore] = None


def init_task_store(result_dir: str) -> TaskStore:
    """初始化全局 TaskStore 单例。"""
    global _task_store
    if _task_store is None:
        _task_store = TaskStore(result_dir)
    return _task_store


def get_task_store() -> Optional[TaskStore]:
    """获取全局 TaskStore 单例。"""
    return _task_store


def to_date_str(ts: str) -> str:
    """
    从 ISO 时间字符串提取自然日期 'YYYY-MM-DD'。
    解析失败回退空字符串（归类时归入"未知"）。
    """
    if not ts:
        return ""
    try:
        # 兼容带微秒/时区的 ISO 格式
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).strftime("%Y-%m-%d")
    except Exception:
        # 取前10字符作为最后兜底
        return ts[:10] if len(ts) >= 10 else ""
