"""
留言板数据持久化层

职责：
- 管理用户提交的改进需求留言（留言板）
- 沿用 task_store / subjective_store 的「每实体一 JSON 文件」模式，
  全部留言聚合到单个 messages.json，写操作经 asyncio.Lock 串行化，
  文件 IO 走 asyncio.to_thread，重启不丢失。

存储布局：
    {data_dir}/
    └── messages.json   # [{id, author, content, created_at, ip}, ...]
"""
import asyncio
import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from app.core.logging_config import logger


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _new_id() -> str:
    return uuid.uuid4().hex[:12]


class FeedbackStore:
    """留言板的文件持久化存储（线程安全）。"""

    def __init__(self, data_dir: str):
        self._dir = Path(data_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._file = self._dir / "messages.json"
        self._lock = asyncio.Lock()

    # ── 底层读写 ──────────────────────────────────────
    def _read_sync(self) -> List[dict]:
        if not self._file.exists():
            return []
        try:
            with open(self._file, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, list) else []
        except Exception as e:
            logger.warning(f"留言板文件读取失败，按空处理: {e}")
            return []

    def _write_sync(self, messages: List[dict]) -> None:
        tmp = self._file.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(messages, f, ensure_ascii=False, indent=2)
        tmp.replace(self._file)

    async def _read(self) -> List[dict]:
        return await asyncio.to_thread(self._read_sync)

    async def _write(self, messages: List[dict]) -> None:
        await asyncio.to_thread(self._write_sync, messages)

    # ── 业务方法 ──────────────────────────────────────
    async def list_messages(self, limit: int = 200) -> List[dict]:
        """返回留言列表（最新在前），最多 limit 条。不分页的兼容接口。"""
        msgs = await self._read()
        msgs.sort(key=lambda m: m.get("created_at", ""), reverse=True)
        return msgs[:limit]

    async def list_messages_paged(
        self, page: int = 1, page_size: int = 10
    ) -> dict:
        """分页返回留言（最新在前）。

        Returns:
            {"messages": [...], "total": int, "page": int,
             "page_size": int, "total_pages": int}
        """
        msgs = await self._read()
        msgs.sort(key=lambda m: m.get("created_at", ""), reverse=True)
        total = len(msgs)
        page_size = max(1, min(page_size, 100))
        total_pages = max(1, (total + page_size - 1) // page_size)
        if page < 1:
            page = 1
        if page > total_pages:
            page = total_pages
        start = (page - 1) * page_size
        page_msgs = msgs[start:start + page_size]
        return {
            "messages": page_msgs,
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
        }

    async def add_message(
        self,
        content: str,
        author: str = "",
        ip: str = "",
    ) -> dict:
        """新增一条留言，返回新留言对象。"""
        async with self._lock:
            msgs = await self._read()
            msg = {
                "id": _new_id(),
                "author": (author or "").strip()[:64] or "匿名用户",
                "content": content.strip()[:2000],
                "created_at": _now_iso(),
                "ip": ip or "",
            }
            msgs.append(msg)
            await self._write(msgs)
            logger.info(f"新增留言 id={msg['id']} author={msg['author']}")
            return msg

    async def delete_message(self, msg_id: str) -> bool:
        """删除一条留言（管理员用），返回是否删除成功。"""
        async with self._lock:
            msgs = await self._read()
            before = len(msgs)
            msgs = [m for m in msgs if m.get("id") != msg_id]
            if len(msgs) == before:
                return False
            await self._write(msgs)
            return True


# ── 单例 ──────────────────────────────────────────────
_store: Optional[FeedbackStore] = None


def init_feedback_store(data_dir: str) -> FeedbackStore:
    """初始化全局留言板存储单例。data_dir 为绝对路径。"""
    global _store
    if _store is None:
        _store = FeedbackStore(data_dir)
    return _store


def get_feedback_store() -> FeedbackStore:
    if _store is None:
        raise RuntimeError("FeedbackStore 尚未初始化，请先调用 init_feedback_store()")
    return _store
