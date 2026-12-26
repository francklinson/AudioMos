#!/usr/bin/env python3
"""
本地重跑指定任务（不走 HTTP，直接驱动服务同款代码路径）。

用途：服务未启动时重算历史任务（如修复误切分后重跑故障任务）。
流程与 backend/app/api/mos.py 的 process_audio_task 完全一致：
  预检测(ASR/DTW匹配) → 切分对齐 → MOS评分 → Excel报告落盘 → 任务JSON落盘

用法：
  cd <项目根目录>
  python scripts/rerun_task.py <原task_id> [--user chenyajie]

素材直接复用原任务的上传目录，指标/类型照抄原任务配置。
新任务以新 task_id 落盘，原任务结果保留不动。
"""
import argparse
import asyncio
import json
import os
import sys
import uuid
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.absolute()
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "backend"))
os.environ.setdefault("AUDIOMOS_HOST", "127.0.0.1")

from app.core.config import settings  # noqa: E402
from app.core.logging_config import logger  # noqa: E402


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("orig_task_id", help="要重跑的原任务ID")
    parser.add_argument("--user", default="rerun", help="重跑任务记录的用户名")
    args = parser.parse_args()

    # 读取原任务配置
    orig_meta = Path(settings.paths.result_dir) / "_tasks" / f"{args.orig_task_id}.json"
    if not orig_meta.exists():
        logger.error(f"原任务不存在: {orig_meta}")
        sys.exit(1)
    orig = json.load(open(orig_meta))

    upload_dir = Path(settings.paths.upload_dir) / args.orig_task_id
    if not upload_dir.exists():
        logger.error(f"原任务上传目录不存在: {upload_dir}")
        sys.exit(1)

    # 新任务：新 ID、新上传目录（复制素材，保持原任务完整性）
    new_task_id = str(uuid.uuid4())
    new_upload_dir = Path(settings.paths.upload_dir) / new_task_id
    new_upload_dir.mkdir(parents=True, exist_ok=True)
    import shutil
    for f in orig.get("uploaded_files", []):
        src = upload_dir / f
        if src.exists():
            shutil.copy2(src, new_upload_dir / f)
        else:
            logger.warning(f"素材缺失，跳过: {src}")

    task_data = {
        "task_id": new_task_id,
        "status": "queued",
        "progress": 0,
        "message": "本地重跑，等待处理",
        "uploaded_files": orig.get("uploaded_files", []),
        "result_file": None,
        "created_at": datetime.now().isoformat(),
        "updated_at": datetime.now().isoformat(),
        "user": args.user,
        "selected_metrics": orig.get("selected_metrics"),
        "audio_type": orig.get("audio_type", "voice"),
    }

    # 复刻 upload 端点的任务登记
    from app.api import mos as mos_api
    mos_api.tasks[new_task_id] = task_data
    await mos_api._persist_task(new_task_id)
    logger.info(f"[重跑] 新任务 {new_task_id}（源任务 {args.orig_task_id}，"
                f"{len(task_data['uploaded_files'])} 个文件）")

    # 模型初始化（与服务 lifespan 相同）
    logger.info("[重跑] 初始化 MOS 模型...")
    mos_api.init_models()

    # 驱动任务处理
    from app.core.task_queue import Task, TaskStatus
    queue_task = Task(
        task_id=new_task_id,
        user=args.user,
        status=TaskStatus.PENDING,
        progress=0,
        message="等待处理...",
        data=task_data,
    )
    logger.info("[重跑] 开始处理...")
    await mos_api.process_audio_task(queue_task)

    # 汇报结果
    final = mos_api.tasks.get(new_task_id, {})
    logger.info(f"[重跑] 完成: status={final.get('status')}, "
                f"result_file={final.get('result_file')}, "
                f"ref_match={final.get('ref_match_summary')}")
    if final.get("status") != "completed":
        sys.exit(2)


if __name__ == "__main__":
    asyncio.run(main())
