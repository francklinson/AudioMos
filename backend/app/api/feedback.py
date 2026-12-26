"""
留言板 / 更新日志 API 路由

两组端点：
1. 更新日志：读取项目 docs/CHANGELOG.md 原文返回（仅需登录，任意用户可见）
2. 留言板：用户提交改进需求留言；列表对登录用户公开，删除限管理员

留言人标识取登录用户名，原始 IP 记录备查（与听音作答一致）。
"""
import os
from typing import Annotated, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field

from app.api.auth import get_current_active_user, require_admin
from app.core.security import User
from app.core.config import settings
from app.core.logging_config import logger
from app.core.feedback_store import init_feedback_store, get_feedback_store

router = APIRouter(prefix="/feedback", tags=["留言板/更新日志"])

# 模块加载时初始化存储（feedback_dir 已在 config.py 解析为绝对路径）
init_feedback_store(settings.paths.feedback_dir)

# 更新日志 Markdown 文件路径：项目根目录下的 docs/CHANGELOG.md
_PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
CHANGELOG_FILE = os.path.join(_PROJECT_ROOT, "docs", "CHANGELOG.md")


class MessageCreate(BaseModel):
    """新增留言请求体。"""
    content: str = Field(..., min_length=1, max_length=2000, description="留言内容")
    author: Optional[str] = Field(None, max_length=64, description="署名（缺省取登录用户名）")


# ── 更新日志 ──────────────────────────────────────────
@router.get("/changelog")
async def get_changelog(
    current_user: Annotated[User, Depends(get_current_active_user)],
) -> dict:
    """返回项目更新日志（docs/CHANGELOG.md 原文）。文件不存在时返回空串。"""
    try:
        if os.path.isfile(CHANGELOG_FILE):
            with open(CHANGELOG_FILE, "r", encoding="utf-8") as f:
                content = f.read()
        else:
            content = ""
            logger.warning(f"更新日志文件不存在: {CHANGELOG_FILE}")
    except Exception as e:
        logger.error(f"读取更新日志失败: {e}")
        raise HTTPException(status_code=500, detail="读取更新日志失败")
    return {"content": content}


# ── 留言板 ────────────────────────────────────────────
@router.get("/messages")
async def list_messages(
    current_user: Annotated[User, Depends(get_current_active_user)],
    page: int = 1,
    page_size: int = 10,
    limit: Optional[int] = None,
) -> dict:
    """获取留言列表（最新在前）。

    默认分页（page/page_size，最新在前）。传入 limit 时退化为旧的不分页
    行为（最多 limit 条、无分页元信息），保持向后兼容。
    """
    store = get_feedback_store()
    # 列表对普通用户脱敏：不暴露内部 IP
    def _sanitize(msgs):
        return [
            {
                "id": m.get("id"),
                "author": m.get("author"),
                "content": m.get("content"),
                "created_at": m.get("created_at"),
            }
            for m in msgs
        ]

    if limit is not None:
        # 旧接口兼容：不分页，返回最多 limit 条
        limit = max(1, min(limit, 500))
        msgs = await store.list_messages(limit=limit)
        safe = _sanitize(msgs)
        return {"messages": safe, "total": len(safe)}

    page = max(1, page)
    page_size = max(1, min(page_size, 100))
    result = await store.list_messages_paged(page=page, page_size=page_size)
    return {
        "messages": _sanitize(result["messages"]),
        "total": result["total"],
        "page": result["page"],
        "page_size": result["page_size"],
        "total_pages": result["total_pages"],
    }


@router.post("/messages")
async def create_message(
    body: MessageCreate,
    request: Request,
    current_user: Annotated[User, Depends(get_current_active_user)],
) -> dict:
    """提交一条改进需求留言。留言人标识取登录用户名，原始 IP 记录备查。"""
    content = body.content.strip()
    if not content:
        raise HTTPException(status_code=400, detail="留言内容不能为空")
    store = get_feedback_store()
    # 署名优先用请求体，缺省回退登录用户名
    author = (body.author or "").strip() or current_user.username
    ip = request.client.host if request.client else ""
    msg = await store.add_message(content=content, author=author, ip=ip)
    logger.info(f"用户 {current_user.username} 提交留言 id={msg['id']}")
    return {
        "id": msg["id"],
        "author": msg["author"],
        "content": msg["content"],
        "created_at": msg["created_at"],
    }


@router.delete("/messages/{msg_id}")
async def delete_message(
    msg_id: str,
    current_user: Annotated[User, Depends(require_admin)],
) -> dict:
    """删除一条留言（仅管理员）。"""
    store = get_feedback_store()
    ok = await store.delete_message(msg_id)
    if not ok:
        raise HTTPException(status_code=404, detail="留言不存在或已删除")
    logger.info(f"管理员 {current_user.username} 删除留言 id={msg_id}")
    return {"message": "删除成功"}
