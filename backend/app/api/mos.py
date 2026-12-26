"""
MOS评分API路由
提供音频上传、处理和结果下载接口
特性:
1. 并行计算MOS评分
2. 性能监控和耗时分析
3. 音频预处理流程
"""
import os
import shutil
import uuid
import time
import json
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Annotated, Dict, Tuple
import asyncio
from concurrent.futures import ThreadPoolExecutor, as_completed

from fastapi import APIRouter, Depends, File, UploadFile, HTTPException, status, BackgroundTasks, WebSocket, WebSocketDisconnect, Form
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.api.auth import get_current_active_user, get_current_user_optional, require_admin, require_audio_token
from app.core.security import User
from app.core.config import settings
from app.core.logging_config import logger
from app.core.task_queue import task_queue, Task, TaskStatus
from app.core.task_store import init_task_store, get_task_store, to_date_str

# 创建线程池用于执行同步任务
executor = ThreadPoolExecutor(max_workers=2)

# 导入MOS计算模块（并行计算方案）
import sys
project_root = str(Path(__file__).parent.parent.parent.parent)
sys.path.insert(0, project_root)
sys.path.insert(0, os.path.join(project_root, 'app', 'algorithms'))
sys.path.insert(0, os.path.join(project_root, 'app', 'algorithms', 'speechmetrics'))
sys.path.insert(0, os.path.join(project_root, 'app', 'core'))

try:
    from calculator.mos_calculator import (
        compute_mos_scores,
        compute_final_mos_scores,
        get_performance_report,
        reset_performance_tracking,
        mos_compute,
    )
    logger.info("✓ MOS计算模块加载完成 (app.core.calculator)")
except ImportError as _e:
    logger.error(f"MOS 计算模块加载失败，请检查依赖（app.core.calculator.mos_calculator）: {_e}")
    raise

# 导入匹配切分（全范围DTW + HPSS精对齐）
from matching_optimizer import cut_all_audio_files_with_optimized_matcher
logger.info("✓ 切分模块加载完成（全范围DTW + HPSS精对齐）")

# 参考音频注册查询（仅已注册的参考音频参与匹配）
from reference_matcher import get_registered_ref_files
import numpy as np
import pandas as pd

from app.core.websocket import ConnectionManager


router = APIRouter(prefix="/mos", tags=["MOS评分"])

# 确保目录存在
Path(settings.paths.upload_dir).mkdir(parents=True, exist_ok=True)
Path(settings.paths.result_dir).mkdir(parents=True, exist_ok=True)
Path(settings.paths.temp_dir).mkdir(parents=True, exist_ok=True)

# 任务存储（内存权威数据源，运行期与 task_store 持久化保持同步）
tasks = {}

# 初始化任务元数据持久化仓库，并从磁盘恢复历史任务（重启不丢）
# 注意：mos.py 在运行中的事件循环内被 import，不能用 asyncio.run()，
# 故用同步版 load_all_sync() 直接读取（启动早期，读文件量小，可接受）
_task_store = init_task_store(settings.paths.result_dir)
try:
    _restored = _task_store.load_all_sync()
    if _restored:
        tasks.update(_restored)
        logger.info(f"[任务恢复] 从持久化恢复 {len(_restored)} 个历史任务")
except Exception as _e:
    logger.warning(f"[任务恢复] 加载历史任务失败: {_e}")


async def _persist_task(task_id: str) -> None:
    """把内存中的任务字典同步落盘到 task_store。"""
    store = get_task_store()
    if store is None or task_id not in tasks:
        return
    try:
        await store.save(dict(tasks[task_id]))
    except Exception as e:
        logger.warning(f"[任务持久化] 保存失败 {task_id}: {e}")

# 性能统计
performance_stats = {}

def _precache_ref_matches(aligned_files, ref_dir):
    """将切分文件名 → 参考音频 映射写入全局缓存，避免评分阶段重复DTW"""
    try:
        from calculator.mos_calculator import _ref_match_cache, _ref_match_cache_lock
        if not ref_dir or not os.path.isdir(ref_dir):
            return
        # 预读参考目录中的所有音频文件（仅已注册且 speech 类型；
        # 与评分阶段 get_ref_file_by_content 的候选集保持一致，
        # 否则音乐参考会经 pre_cache 污染 TCF/RefScore 匹配）
        ref_entries = {}  # stem → full_path
        for fn, fp in get_registered_ref_files(ref_dir, audio_type='speech'):
            ref_entries[os.path.splitext(fn)[0]] = fp

        for fpath in aligned_files:
            if not fpath:
                continue
            stem = os.path.splitext(os.path.basename(fpath))[0]
            for ref_stem, ref_path in ref_entries.items():
                if stem.endswith('_' + ref_stem) or stem.endswith('-' + ref_stem) or stem == ref_stem:
                    key = (os.path.abspath(fpath), os.path.abspath(ref_dir))
                    with _ref_match_cache_lock:
                        if key not in _ref_match_cache:
                            _ref_match_cache[key] = (ref_path, {"method": "pre_cache", "ref_name": os.path.basename(ref_path)})
                    break
        logger.debug(f"[引用缓存] 预加载 {len(aligned_files)} 个文件的参考映射")
    except ImportError:
        pass
    except Exception as e:
        logger.debug(f"[引用缓存] 预加载异常: {e}")

def init_models():
    """初始化所有评分模型（并行计算方案）"""
    logger.info("=" * 60)
    logger.info("[模型初始化] 开始加载MOS评分模型...")
    logger.info("=" * 60)
    logger.info("[模型初始化] 正在初始化并行计算模型...")
    try:
        start_time = time.time()
        mos_compute.init_models()
        elapsed = time.time() - start_time
        logger.info(f"✅ 模型初始化完成 (耗时: {elapsed:.2f}s)")
    except Exception as e:
        logger.error(f"❌ 模型初始化失败: {e}")
        import traceback
        logger.error(f"错误详情: {traceback.format_exc()}")
    logger.info("=" * 60)


class TaskResponse(BaseModel):
    """任务响应模型"""
    task_id: str
    status: str
    progress: int
    message: str
    result_file: Optional[str] = None
    created_at: str
    updated_at: str


class TaskCreateResponse(BaseModel):
    """任务创建响应模型"""
    task_id: str
    files: List[str]
    message: str


@router.post("/upload", response_model=TaskCreateResponse)
async def upload_files(
    current_user: Annotated[User, Depends(get_current_active_user)],
    files: List[UploadFile] = File(...),
    metrics: Optional[str] = Form(None),
    audio_type: Optional[str] = Form("voice")
) -> TaskCreateResponse:
    """
    上传音频文件

    Args:
        current_user: 当前登录用户
        files: 音频文件列表
        metrics: 计算项目配置(JSON字符串)
        audio_type: 音频类型 voice(默认,人声MOS)/music(音乐质量)

    Returns:
        任务创建信息
    """
    task_id = str(uuid.uuid4())
    task_upload_dir = Path(settings.paths.upload_dir) / task_id
    task_upload_dir.mkdir(parents=True, exist_ok=True)

    uploaded_files = []
    # 2026-11-21 评审修复（P0-2/P1-8）：原实现直接用原始 filename 拼路径，
    # 绝对路径会丢弃 base（实测写到 /tmp），../ 可覆盖参考音频等任意文件；
    # 且无单文件大小限制，大文件可把内存吃满。现做 basename 清洗 + 大小上限。
    MAX_FILE_SIZE = 200 * 1024 * 1024  # 单文件 200MB
    for file in files:
        # 检查文件格式
        ext = Path(file.filename).suffix.lower()
        if ext not in settings.audio.supported_formats:
            continue
        safe_name = Path(file.filename).name  # 剥离任何路径成分
        if not safe_name or safe_name in (".", ".."):
            continue

        file_path = task_upload_dir / safe_name
        try:
            content = await file.read()
            if len(content) > MAX_FILE_SIZE:
                logger.warning(f"文件超过大小限制,已跳过: {safe_name} ({len(content)/1024/1024:.0f}MB)")
                continue
            with open(file_path, "wb") as f:
                f.write(content)
            uploaded_files.append(safe_name)
            logger.info(f"文件上传: {file.filename} (任务: {task_id})")
        except Exception as e:
            logger.error(f"文件上传失败 {file.filename}: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"文件上传失败: {file.filename}"
            )

    if not uploaded_files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="没有有效的音频文件(仅支持.wav和.mp3)"
        )

    # 解析计算项目配置
    selected_metrics = None
    if metrics:
        try:
            import json
            selected_metrics = json.loads(metrics)
            logger.info(f"任务 {task_id} 计算项目配置: {selected_metrics}")
        except Exception as e:
            logger.warning(f"解析计算项目配置失败: {e}")

    # 初始化任务状态
    now = datetime.now().isoformat()
    tasks[task_id] = {
        "task_id": task_id,
        "status": "pending",
        "progress": 0,
        "message": "文件上传完成,等待处理",
        "uploaded_files": uploaded_files,
        "result_file": None,
        "created_at": now,
        "updated_at": now,
        "user": current_user.username,
        "selected_metrics": selected_metrics,  # 保存计算项目配置
        "audio_type": audio_type if audio_type in ("voice", "music") else "voice"
    }

    logger.info(f"任务创建: {task_id}, 用户: {current_user.username}, 文件数: {len(uploaded_files)}")

    await _persist_task(task_id)

    return TaskCreateResponse(
        task_id=task_id,
        files=uploaded_files,
        message=f"成功上传 {len(uploaded_files)} 个文件"
    )


@router.post("/process/{task_id}")
async def start_process(
    task_id: str,
    current_user: Annotated[User, Depends(get_current_active_user)]
) -> dict:
    """
    提交音频处理任务到队列
    
    Args:
        task_id: 任务ID
        current_user: 当前登录用户
        
    Returns:
        任务提交信息
    """
    if task_id not in tasks:
        raise HTTPException(status_code=404, detail="任务不存在")
    
    # 检查任务是否已在队列中
    existing_task = await task_queue.get_task(task_id)
    if existing_task and existing_task.status in [TaskStatus.QUEUED, TaskStatus.PROCESSING]:
        return {
            "task_id": task_id,
            "status": existing_task.status.value,
            "message": "任务已在队列中" if existing_task.status == TaskStatus.QUEUED else "任务正在处理中"
        }
    
    # 创建任务对象
    task_data = tasks[task_id]
    task = Task(
        task_id=task_id,
        user=current_user.username,
        status=TaskStatus.PENDING,
        progress=0,
        message="等待处理...",
        data=task_data
    )
    
    # 提交到队列
    success = await task_queue.submit(task)
    if not success:
        raise HTTPException(status_code=400, detail="任务提交失败，可能已存在")
    
    # 更新本地任务状态
    tasks[task_id]["status"] = "queued"
    tasks[task_id]["message"] = f"已加入队列，当前排队位置: {task_queue.get_queue_size()}"
    tasks[task_id]["updated_at"] = datetime.now().isoformat()

    await _persist_task(task_id)

    logger.info(f"任务已提交到队列: {task_id}, 用户: {current_user.username}, 队列大小: {task_queue.get_queue_size()}")
    
    return {
        "task_id": task_id,
        "status": "queued",
        "queue_position": task_queue.get_queue_size(),
        "message": f"任务已加入队列，当前排队位置: {task_queue.get_queue_size()}"
    }


async def process_audio_task(queue_task):
    """
    处理音频任务的核心逻辑 (队列版本)

    Args:
        queue_task: 队列任务对象
    """
    task_id = queue_task.task_id

    # 标记GPU活动，刷新闲时释放计时（避免评分期间误触发卸载）
    try:
        from app.core.gpu_idle_releaser import mark_gpu_activity
        mark_gpu_activity()
    except Exception as e:
        logger.warning(f"标记GPU活动失败，闲时释放可能误触发: {e}")

    try:
        # 从队列任务数据中获取任务信息
        task_data = queue_task.data
        task_upload_dir = Path(settings.paths.upload_dir) / task_id

        # 获取上传的文件列表
        input_files = [str(task_upload_dir / f) for f in task_data.get("uploaded_files", [])]

        # 获取用户选择的计算项目
        selected_metrics = task_data.get("selected_metrics", None)
        if selected_metrics:
            logger.info(f"任务 {task_id} 使用自定义计算项目: {selected_metrics}")
        else:
            logger.info(f"任务 {task_id} 使用默认计算项目")

        # ============ 音乐质量评分分支 ============
        # 音乐任务不走 DTW 切分/对齐（切分是为人声逐句 WER/对齐设计的），
        # 全参考指标直接用上传目录内的同名文件配对（同源素材，M3 已验证）。
        audio_type = task_data.get("audio_type", "voice")
        if audio_type == "music":
            ref_dir = Path(settings.paths.ref_dir)
            await update_task_progress(task_id, 20, "正在计算音乐质量得分...")
            logger.info(f"[音乐任务] {task_id} 跳过切分对齐，直接按同名配对评分")

            from calculator.music_calculator import (
                compute_music_scores_sync, MUSIC_METRICS)
            # 未勾选任何有效音乐指标时回退默认集
            if not (selected_metrics and any(m in MUSIC_METRICS for m in selected_metrics)):
                from app.core.calculator.music_calculator import MUSIC_DEFAULT_METRICS
                selected_metrics = list(MUSIC_DEFAULT_METRICS)

            # 参考查找目录：任务上传目录优先（用户把参考和被测一起上传，
            # 被测文件自身会被排除），其次平台参考库目录（已注册参考音频）
            music_ref_dirs = [str(task_upload_dir)]
            if ref_dir.exists():
                music_ref_dirs.append(str(ref_dir))
            logger.info(f"[音乐任务] 参考查找目录: {music_ref_dirs}")

            loop = asyncio.get_event_loop()
            results = await loop.run_in_executor(
                executor,
                compute_music_scores_sync,
                input_files,
                music_ref_dirs,
                selected_metrics
            )

            # ===== 音乐结果落盘（与人声结果同构） =====
            await update_task_progress(task_id, 90, "正在生成报告...")
            file_names = [os.path.basename(f) for f in input_files]
            music_metric_name_map = {
                'visqol': 'ViSQOL',
                'peaq_odg': 'PEAQb',
                'mf0_dev_p90': '旋律F0偏差',
                'mf0_voiced_ratio': '有声帧占比',
                'ab_pq': 'AudioBox-PQ',
                'ab_cu': 'AudioBox-CU',
                'peaq_mov_bandwidth': '带宽压损(Hz)', 'peaq_mov_nmr': '噪声掩蔽比',
                'peaq_mov_moddiff': '调制差', 'peaq_mov_adb': '失真块占比',
                'peaq_mov_ehs': '谐波结构误差', 'peaq_mov_noise_loud': '噪声响度',
                'se_coherence': 'SE连贯性', 'se_musicality': 'SE音乐性',
                'se_memorability': 'SE记忆度', 'se_clarity': 'SE清晰度',
                'se_naturalness': 'SE自然度',
                'band_low_sisdr': '低频带SISDR', 'band_mid_sisdr': '中频带SISDR',
                'band_high_sisdr': '高频带SISDR',
                'note_f1': '音符命中率', 'note_pitch_dev': '音高偏差',
                'note_rhythm_dev': '节奏偏差',
                'match_method': '匹配方式', 'match_ref': '命中参考',
                'align_offset_s': '参考内偏移(s)', 'align_quality': '对齐质量',
                'final_scores': '综合得分',
            }
            df_data = {"文件名": file_names}
            for method, scores in results.items():
                if method not in music_metric_name_map:
                    logger.info(f"[音乐任务] 跳过未定义列: {method}")
                    continue
                if isinstance(scores, list):
                    if len(scores) != len(file_names):
                        logger.warning(f"[音乐任务] 长度不匹配 {method}: "
                                       f"{len(scores)} vs {len(file_names)}")
                        scores = (scores + [None] * len(file_names))[:len(file_names)]
                    df_data[method] = scores
                else:
                    df_data[method] = [scores] * len(file_names)
            df = pd.DataFrame(df_data)
            logger.info(f"[音乐任务] DataFrame 形状: {df.shape}, 列: {df.columns.tolist()}")

            result_file = Path(settings.paths.result_dir) / f"{task_id}_results.xlsx"
            df.to_excel(result_file, index=False)
            logger.info(f"[音乐任务] 报告已保存: {result_file}")

            tasks[task_id]["status"] = "completed"
            tasks[task_id]["progress"] = 100
            tasks[task_id]["message"] = "处理完成"
            tasks[task_id]["result_file"] = str(result_file)
            tasks[task_id]["updated_at"] = datetime.now().isoformat()
            _read_score_summary(tasks[task_id])
            await _persist_task(task_id)
            logger.info(f"[音乐任务] 任务完成: {task_id}")
            return

        ref_dir = Path(settings.paths.ref_dir)
        logger.info(f"检查参考音频目录: {ref_dir}")

        # 详细检查参考音频目录状态
        # 仅以已注册（.metadata.json 中记录）的参考音频为准，未注册的手动放置文件不参与
        if not ref_dir.exists():
            logger.info(f"参考音频目录不存在: {ref_dir}")
            has_reference = False
        else:
            # 仅统计 speech 类型：音乐参考不算作人声有参考匹配的依据
            registered_refs = get_registered_ref_files(str(ref_dir), audio_type='speech')
            # 统计目录原始音频文件数（仅用于日志，便于发现"放了但没注册"的情况）
            raw_wav_files = [f for f in ref_dir.iterdir()
                             if f.suffix.lower() in ['.wav', '.mp3', '.flac']]
            logger.info(f"参考音频目录存在，目录音频文件数: {len(raw_wav_files)}, "
                        f"已注册数: {len(registered_refs)}")
            if registered_refs:
                logger.info(f"已注册参考音频: {[f for f, _ in registered_refs[:5]]}")  # 只显示前5个
            has_reference = len(registered_refs) > 0

        # 根据用户选择判断是否需要参考音频
        need_ref_metrics = selected_metrics and any(m in ['pesq', 'stoi', 'sisdr', 'wer', 'tcf'] for m in selected_metrics)

        # 预检测阶段产出的本任务 WER 缓存，按任务隔离透传到评分阶段（避免全局污染）
        cached_wer: Dict[str, Tuple[float, float]] = {}

        if has_reference and need_ref_metrics:
            # 有参考音频且用户选择了有参考指标：逐文件检查匹配情况
            # 区分能匹配到参考音频的文件和不能匹配的，分别处理
            matched_files = []
            unmatched_files = []
            # 缓存DTW扫描结果，避免切分阶段重复计算
            cached_dtw_results = {}  # {test_file: [dtw_result_dict, ...]}
            try:
                # 使用OptimizedMatcher做多级匹配（WeNet语义匹配→全范围DTW→嵌入向量）
                from matching_optimizer import OptimizedMatcher
                from concurrent.futures import ThreadPoolExecutor, as_completed

                # 共享OptimizedMatcher实例（带MFCC缓存，减少重复提取）
                _opt_matcher = OptimizedMatcher(ref_dir=str(ref_dir))
                _opt_matcher.build_ref_cache(str(ref_dir))

                def _check_one_file(test_file: str) -> tuple:
                    """单文件匹配：返回(文件路径, 最佳匹配参考路径, 完整段匹配结果列表)"""
                    try:
                        # 使用多级匹配（新：ASR语义匹配优先→DTW声学回退）
                        seg_results = _opt_matcher.get_all_segment_matches(test_file)
                        if seg_results:
                            best = max(seg_results, key=lambda x: x.get('confidence', 0))
                            ref_file = best.get('ref_file', '') or best.get('ref_path', '')
                            ref_name = best.get('ref_name', os.path.basename(ref_file))
                            confidence = best.get('confidence', 0)
                            method = best.get('method', 'unknown')
                            logger.info(f"[预检测] 测试音频 '{os.path.basename(test_file)}' 匹配到参考音频: "
                                        f"'{ref_name}' (method={method}, confidence={confidence:.3f}, "
                                        f"offset={best.get('offset_in_test', 0):.2f}s)")
                            return test_file, ref_file, seg_results
                        else:
                            logger.warning(f"[预检测] 测试音频 '{os.path.basename(test_file)}' 未匹配到任何参考音频")
                            return test_file, None, []
                    except Exception as e:
                        logger.warning(f"[预检测] 音频 '{os.path.basename(test_file)}' 匹配异常: {e}")
                        return test_file, None, []

                # 并行匹配所有测试音频
                _futures = {
                    executor.submit(_check_one_file, f): f
                    for f in input_files
                }
                for _future in as_completed(_futures):
                    test_file, ref_file, seg_results = _future.result()
                    if ref_file is not None:
                        matched_files.append(test_file)
                        if seg_results:
                            cached_dtw_results[test_file] = seg_results
                            # 提取WER（ASR语义匹配的副产品）
                            # 以「切分文件词干」为键：{test_stem}_{ref_stem}，
                            # 与评分阶段 WerScore.get_wer 收到的切分文件名一致。
                            # 不能只按 ref_name 键——同一参考会被多个测试音频
                            # 匹配到，键会互相覆盖，导致所有文件都拿到同一个
                            # WER（参考音频自身的 WER）。
                            test_stem = os.path.splitext(os.path.basename(test_file))[0]
                            for s in seg_results:
                                wer = s.get('wer', 0.0)
                                wcorr = s.get('wcorr', 0.0)
                                ref_name = s.get('ref_name', '')
                                ref_stem = os.path.splitext(ref_name)[0]
                                if wer > 0 and ref_stem:
                                    split_stem = f"{test_stem}_{ref_stem}"
                                    cached_wer[split_stem] = (wer, wcorr)
                    else:
                        unmatched_files.append(test_file)
                if cached_wer:
                    logger.info(f"[预检测] ASR语义匹配WER副产品: {cached_wer}")
                    # 不再写入全局 WER 缓存（多任务并发会相互污染），
                    # 改为按任务经参数链 precomputed_wer 透传到评分阶段。
                logger.info(f"[预检测] 匹配结果: {len(matched_files)}个匹配, "
                            f"{len(unmatched_files)}个未匹配, "
                            f"{len(cached_dtw_results)}个缓存段匹配结果")
                # 匹配情况写入任务字典，前端任务列表可直接看出走了有参考还是无参考分支
                tasks[task_id]["ref_match_summary"] = {
                    "matched": len(matched_files),
                    "unmatched": len(unmatched_files),
                }
            except ImportError as e:
                logger.warning(f"[预检测] 无法导入匹配模块: {e}，回退到传统模式")
                matched_files = list(input_files)
                unmatched_files = []

            if not matched_files:
                # 全部未匹配：直接进入无参考MOS计算分支
                logger.info("执行无参考MOS计算（所有测试音频均未匹配到参考音频）")
                await update_task_progress(task_id, 20, "执行无参考MOS计算（未匹配到参考音频）...")
                aligned_files = input_files
                _precache_ref_matches(aligned_files, str(ref_dir) if ref_dir.exists() else "")
                loop = asyncio.get_event_loop()
                results = await loop.run_in_executor(
                    executor,
                    compute_mos_scores_sync,
                    aligned_files,
                    str(ref_dir) if ref_dir.exists() else "",
                    False,
                    selected_metrics,
                    cached_wer
                )
            elif not unmatched_files:
                # 全部匹配：执行完整的切分→对齐→有参考MOS流程
                logger.info("所有测试音频均已匹配，执行完整切分/对齐/有参考MOS流程")
                await update_task_progress(task_id, 10, "正在切分音频...")
                split_output_dir = Path(settings.paths.temp_dir) / f"{task_id}_split"
                split_output_dir.mkdir(parents=True, exist_ok=True)

                try:
                    # 传入预检测阶段已建好MFCC缓存的_opt_matcher，消除MFCC重复提取
                    split_files = cut_all_audio_files_with_optimized_matcher(
                        matched_files,
                        ref_dir=str(ref_dir),
                        output_dir=str(split_output_dir),
                        cached_dtw_results=cached_dtw_results if cached_dtw_results else None,
                        opt_matcher=_opt_matcher
                    )
                except Exception as e:
                    logger.error(f"音频切分失败: {e}")
                    split_files = input_files

                # 切分为空时说明DTW未找到有效匹配，回退到原始文件
                if not split_files:
                    logger.warning(f"[MOS] 切分结果为空，回退到原始文件")
                    split_files = input_files

                # 切分输出已是样本级对齐的12s段，无需二次对齐
                aligned_files = split_files
                _precache_ref_matches(aligned_files, str(ref_dir))

                await update_task_progress(task_id, 50, "正在计算MOS得分...")
                loop = asyncio.get_event_loop()
                results = await loop.run_in_executor(
                    executor,
                    compute_mos_scores_sync,
                    aligned_files,
                    str(ref_dir),
                    True,
                    selected_metrics,
                    cached_wer
                )
            else:
                # 混合场景：部分文件匹配、部分不匹配
                # 对匹配文件做切分+有参考+无参考，对不匹配文件做无参考
                logger.warning(f"[混合场景] {len(matched_files)}个匹配 + {len(unmatched_files)}个不匹配")
                logger.info(f"[混合场景] 匹配文件: {[os.path.basename(f) for f in matched_files]}")
                logger.info(f"[混合场景] 未匹配文件: {[os.path.basename(f) for f in unmatched_files]}")
                logger.info(f"[混合场景] 匹配文件走切分→有参考MOS，不匹配文件走无参考MOS")

                # 切分匹配文件
                await update_task_progress(task_id, 10, "正在切分匹配的音频...")
                split_output_dir = Path(settings.paths.temp_dir) / f"{task_id}_split"
                split_output_dir.mkdir(parents=True, exist_ok=True)

                try:
                    split_files = cut_all_audio_files_with_optimized_matcher(
                        matched_files,
                        ref_dir=str(ref_dir),
                        output_dir=str(split_output_dir),
                        cached_dtw_results=cached_dtw_results if cached_dtw_results else None,
                        opt_matcher=_opt_matcher
                    )
                except Exception as e:
                    logger.error(f"音频切分失败: {e}")
                    split_files = []

                if not split_files:
                    logger.warning(f"[混合场景] 切分结果为空，全部回退到无参考MOS")
                    aligned_files = input_files
                    _precache_ref_matches(aligned_files, str(ref_dir) if ref_dir.exists() else "")
                    await update_task_progress(task_id, 20, "执行无参考MOS计算（切分失败回退）...")
                    loop = asyncio.get_event_loop()
                    results = await loop.run_in_executor(
                        executor,
                        compute_mos_scores_sync,
                        aligned_files,
                        str(ref_dir) if ref_dir.exists() else "",
                        False,
                        selected_metrics,
                        cached_wer
                    )
                else:
                    # 合并：切分段 + 未匹配原始文件
                    # 切分段通过文件名标记可自动匹配到参考（get_ref_file_by_content）
                    # 未匹配文件会自然得到 ref_scores=0
                    aligned_files = split_files + unmatched_files
                    _precache_ref_matches(aligned_files, str(ref_dir))
                    logger.info(f"[混合场景] 对齐文件列表: {len(split_files)}个切分段 + "
                                f"{len(unmatched_files)}个未匹配 = {len(aligned_files)}个")

                    await update_task_progress(task_id, 50, "正在计算MOS得分...")
                    loop = asyncio.get_event_loop()
                    results = await loop.run_in_executor(
                        executor,
                        compute_mos_scores_sync,
                        aligned_files,
                        str(ref_dir),
                        True,
                        selected_metrics,
                        cached_wer
                    )
        else:
            # 无参考音频或用户未选择有参考指标：直接处理原始文件
            if not ref_dir.exists():
                logger.info(f"未找到参考音频原因: 目录 {ref_dir} 不存在")
            elif not has_reference:
                logger.info(f"未找到参考音频原因: 目录 {ref_dir} 存在但没有音频文件(.wav/.mp3/.flac)")
            else:
                logger.info(f"用户未选择有参考指标，跳过切分对齐")
            logger.info("执行无参考MOS计算")
            await update_task_progress(task_id, 20, "执行无参考MOS计算...")

            # 直接使用原始文件，不进行切分和对齐
            aligned_files = input_files
            _precache_ref_matches(aligned_files, str(ref_dir) if ref_dir.exists() else "")

            # Step 3: MOS评分计算（无参考）
            await update_task_progress(task_id, 50, "正在计算MOS得分...")
            # 使用线程池执行同步计算，避免阻塞事件循环
            loop = asyncio.get_event_loop()
            results = await loop.run_in_executor(
                executor,
                compute_mos_scores_sync,
                aligned_files,
                str(ref_dir) if ref_dir.exists() else "",
                False,
                selected_metrics,  # 传递计算项目配置
                cached_wer
            )
        
        # Step 4: 生成Excel报告
        await update_task_progress(task_id, 90, "正在生成报告...")

        file_names = [os.path.basename(f) for f in aligned_files]
        df_data = {"文件名": file_names}

        logger.info(f"生成报告 - 文件数量: {len(file_names)}, 结果项数量: {len(results)}, 选择指标: {selected_metrics}")
        
        # 调试：打印results中的tcf值
        if 'tcf' in results:
            logger.info(f"【调试】results中tcf的值: {results['tcf']}")
        else:
            logger.info(f"【调试】results中不包含tcf键，所有键: {list(results.keys())}")

        # 定义指标名称映射（结果键名 -> 显示名称）
        metric_name_map = {
            'pesq': 'PESQ',
            'stoi': 'STOI',
            'sisdr': 'SISDR',
            'wer': 'WER',
            'wcorr': 'WCORR',
            'tcf': '音色还原度',
            'dnsmos': 'DNSMOS',
            'nisqa': 'NISQA',
            'scoreq': 'Scoreq',
            'utmos': 'UTMOS',
            'dnsmosc_nisqa': 'DNSMOS-C/NISQA',
            'dnsmosc_bvcc': 'DNSMOS-C/BVCC',
            'dnsmosc_tencent': 'DNSMOS-C/Tencent',
            'dnsmospro_nisqa': 'DNSMOSPro/NISQA',
            'dnsmospro_bvcc': 'DNSMOSPro/BVCC',
            'dnsmospro_vcc2018': 'DNSMOSPro/VCC2018',
            'judge_overall': 'SAM-Judge总体',
            'judge_recall': 'SAM-Judge保留度',
            'judge_precision': 'SAM-Judge干净度',
            'judge_faithfulness': 'SAM-Judge忠实度',
            # SNR 成分分析（dB 语义，None=计算失败/信息量不足，永不进综合分）
            'noise_floor_snr': '噪底SNR(dB)',
            'speech_ratio': '语音帧占比',
            'vocals_resid_snr': '人声残留SNR(dB)',
            'vocals_resid_snr_p10': '人声残留SNR最差1s窗(dB)',
            'resid_energy_share': '残差能量占比(%)',
            'residual_attribution': '残差归因',
            'final_scores': '综合得分'
        }

        # 定义指标分组（选择键名 -> 结果键名列表）
        metric_groups = {
            'dnsmos': ['OVRL', 'SIG', 'BAK', 'P808_MOS'],
            'nisqa': ['mos_pred', 'noi_pred', 'dis_pred', 'col_pred', 'loud_pred'],
            'scoreq': ['scoreq'],
            'utmos': ['utmos'],
            'sam_judge': ['judge_overall', 'judge_recall', 'judge_precision', 'judge_faithfulness'],
            'snr_metrics': ['noise_floor_snr', 'speech_ratio', 'vocals_resid_snr',
                            'vocals_resid_snr_p10', 'resid_energy_share', 'residual_attribution'],
            'pesq': ['pesq'],
            'stoi': ['STOI'],
            'sisdr': ['SISDR'],
            'wer': ['wer', 'wcorr'],
            'tcf': ['tcf'],
            'dnsmosc_nisqa': ['dnsmosc_nisqa'],
            'dnsmosc_bvcc': ['dnsmosc_bvcc'],
            'dnsmosc_tencent': ['dnsmosc_tencent'],
            'dnsmospro_nisqa': ['dnsmospro_nisqa'],
            'dnsmospro_bvcc': ['dnsmospro_bvcc'],
            'dnsmospro_vcc2018': ['dnsmospro_vcc2018'],
        }

        # 只包含用户选择的指标
        for method, scores in results.items():
            # 跳过未选择的指标（除了文件名和综合得分）
            if method != 'final_scores':
                # 检查是否在选择列表中
                is_selected = False
                if selected_metrics:
                    for selected_key in selected_metrics:
                        # 检查是否是直接匹配
                        if selected_key == method or metric_name_map.get(selected_key) == method:
                            is_selected = True
                            break
                        # 检查组内成员
                        if selected_key in metric_groups and method in metric_groups[selected_key]:
                            is_selected = True
                            break
                else:
                    # 如果没有指定选择列表，包含所有
                    is_selected = True

                if not is_selected:
                    logger.info(f"跳过未选择的指标: {method}")
                    continue

            if isinstance(scores, list):
                if len(scores) != len(file_names):
                    logger.warning(f"报告生成时长度不匹配 - {method}: 期望 {len(file_names)} 个, 实际 {len(scores)} 个")
                    # 补齐或截断（SNR 成分分析键补 None，其余补 0.0——None 哨兵口径，
                    # 0 dB 是合法实测值，不可被 0.0 填充伪装成"人声与噪声等功率"）
                    if len(scores) < len(file_names):
                        fill = None if method in _SNR_METRIC_RESULT_KEYS else 0.0
                        scores = scores + [fill] * (len(file_names) - len(scores))
                    else:
                        scores = scores[:len(file_names)]
                df_data[method] = scores
            else:
                logger.warning(f"结果项 {method} 不是列表类型: {type(scores)}")
                df_data[method] = [scores] * len(file_names)
        
        df = pd.DataFrame(df_data)
        logger.info(f"DataFrame 形状: {df.shape}, 列: {df.columns.tolist()}")
        
        result_file = Path(settings.paths.result_dir) / f"{task_id}_results.xlsx"
        df.to_excel(result_file, index=False)
        logger.info(f"报告已保存: {result_file}")
        
        # 更新任务状态为完成
        tasks[task_id]["status"] = "completed"
        tasks[task_id]["progress"] = 100
        tasks[task_id]["message"] = "处理完成"
        tasks[task_id]["result_file"] = str(result_file)
        tasks[task_id]["updated_at"] = datetime.now().isoformat()

        # 刚写完结果文件，顺手预热得分摘要缓存，列表页秒回
        _read_score_summary(tasks[task_id])

        await _persist_task(task_id)
        logger.info(f"任务完成: {task_id}")

    except Exception as e:
        error_msg = str(e)
        tasks[task_id]["status"] = "failed"
        tasks[task_id]["message"] = f"处理失败: {error_msg}"
        tasks[task_id]["updated_at"] = datetime.now().isoformat()
        await _persist_task(task_id)
        logger.error(f"任务失败 {task_id}: {e}")


# 进度步骤名称映射（与前端 state.mosStepOrder / state.mosStepNames 对应）
PROGRESS_STEPS = {
    0: 'uploading',
    10: 'matching',
    20: 'splitting',
    50: 'computing',
    90: 'generating',
    100: 'done',
}

def _get_step_name(progress: int) -> str:
    """根据进度值推断当前步骤名"""
    step = 'processing'
    for p, s in sorted(PROGRESS_STEPS.items()):
        if progress >= p:
            step = s
    return step


async def update_task_progress(task_id: str, progress: int, message: str):
    """更新任务进度（首次调用时自动将状态从 queued→processing）"""
    if task_id in tasks:
        if tasks[task_id].get("status") == "queued":
            tasks[task_id]["status"] = "processing"
        tasks[task_id]["progress"] = progress

        # 结构化消息: [步骤名]描述
        step_name = _get_step_name(progress)
        structured_msg = f"[{step_name}]{message}"
        tasks[task_id]["message"] = structured_msg

        tasks[task_id]["updated_at"] = datetime.now().isoformat()
        logger.info(f"任务进度 {task_id}: [{step_name}] {progress}% - {message}")

        # 如果有WebSocket连接，推送进度
        asyncio.ensure_future(manager.send_progress(task_id, {
            "status": tasks[task_id]["status"],
            "progress": progress,
            "message": structured_msg,
            "step": step_name
        }))

        # 持久化进度（每次进度更新都落盘，防止处理中途崩溃丢状态）
        await _persist_task(task_id)


def compute_mos_scores_sync(audio_files: List[str], ref_dir: str, has_reference: bool = True, selected_metrics: Optional[List[str]] = None, precomputed_wer: Optional[Dict[str, Tuple[float, float]]] = None) -> dict:
    """
    同步计算MOS分数（并行计算方案）

    Args:
        audio_files: 音频文件路径列表
        ref_dir: 参考音频目录
        has_reference: 是否有参考音频
        selected_metrics: 用户选择的计算项目列表
        precomputed_wer: 本任务预检测阶段产出的 WER 缓存，按任务隔离传入避免全局污染。

    Returns:
        评分结果字典
    """
    file_num = len(audio_files)
    if file_num == 0:
        logger.error("[MOS计算] ❌ 文件列表为空，无法计算")
        return {}

    logger.info("=" * 60)
    logger.info("[MOS计算] 开始计算MOS分数")
    logger.info("=" * 60)
    logger.info(f"[MOS计算] 文件数量: {file_num}")
    logger.info(f"[MOS计算] 参考音频: {'有' if has_reference else '无'}")
    logger.info(f"[MOS计算] 计算项目: {selected_metrics}")

    # 如果没有指定计算项目，使用默认全部
    # 2026-12-11 收敛：DNSMOS-C/Pro 子指标默认只勾 dnsmospro_bvcc（|r|=0.833），
    # 其余 5 个改为显式勾选，与前端 MOS_DEFAULT_METRICS 口径一致
    if selected_metrics is None:
        from calculator.mos_calculator import DNSMOSC_PRO_DEFAULT_KEYS
        selected_metrics = ['pesq', 'stoi', 'sisdr', 'wer', 'tcf', 'dnsmos', 'nisqa', 'scoreq', 'utmos',
                            *DNSMOSC_PRO_DEFAULT_KEYS]
        logger.info(f"[MOS计算] 使用默认计算项目: {selected_metrics}")

    # 并行计算（唯一计算路径）
    logger.info("[MOS计算] 使用并行计算...")
    start_time = time.time()
    try:
        result = compute_mos_scores(audio_files, ref_dir, has_reference, selected_metrics, precomputed_wer=precomputed_wer)
    except Exception as e:
        logger.error(f"[MOS计算] ❌ 计算失败: {e}")
        import traceback
        logger.error(f"错误详情: {traceback.format_exc()}")
        raise  # 2026-11-21 评审修复（P1-10）：原实现 return {}，调用方照常走到
               # completed/100%「处理完成」，用户拿到空报告还以为算完了。
               # 现在上抛，由 process_audio_task 统一置 failed。
    if not result:
        # 全空结果同样视为失败而非「音质极差」
        raise RuntimeError("MOS 计算未产出任何结果（模型可能全部加载失败或 OOM）")
    elapsed = time.time() - start_time

    # 记录性能统计
    perf_report = get_performance_report()
    logger.info("=" * 60)
    logger.info("[MOS计算] ✅ 计算完成")
    logger.info(f"[MOS计算] 计算耗时: {elapsed:.2f}s")
    logger.info(f"[MOS计算] 平均每文件: {elapsed/file_num:.2f}s")
    logger.info(f"[MOS计算] 性能报告: {perf_report}")
    logger.info("=" * 60)

    # 保存性能统计到全局
    performance_stats['last_report'] = perf_report
    performance_stats['total_time'] = elapsed

    # 调试：检查返回结果中的tcf
    if 'tcf' in result:
        logger.info(f"【调试】compute_mos_scores返回的tcf: {result['tcf']}")
    else:
        logger.info(f"【调试】compute_mos_scores返回的结果中没有tcf键")

    # 验证结果长度
    logger.info("[MOS计算] 验证结果数据...")
    for key, value in result.items():
        if isinstance(value, list) and len(value) != file_num:
            logger.warning(f"  ⚠️ 结果列表长度不匹配: {key} 期望 {file_num} 个, 实际 {len(value)} 个")
            if len(value) < file_num:
                value.extend([0.0] * (file_num - len(value)))
            else:
                value = value[:file_num]
            result[key] = value
    logger.info("  ✅ 结果数据验证完成")

    # 最终得分已在 compute_mos_scores() 内部统一计算（与 compute_final_mos_scores 公式一致），
    # 此处直接复用，避免重复计算后再覆盖。
    logger.info("[MOS计算] 取最终MOS得分...")
    logger.info(f"[MOS计算] 用户选择的指标: {selected_metrics}")

    final_scores = result.get('final_scores')
    if final_scores is None:
        # 兜底：上游未产出最终得分时回退到统一函数计算
        final_scores = compute_final_mos_scores(result, audio_files, has_reference, selected_metrics)
        result['final_scores'] = final_scores

    # 统计最终得分
    # 2026-12-11 修复：只勾选 SNR 成分分析等不参与加权的指标时，final_scores 全为 None
    # （None=加权无有效指标，勿伪装成 0 分），旧代码 np.mean([None]) 直接崩溃。
    valid_scores = [s for s in (final_scores or []) if s is not None]
    if valid_scores:
        avg_score = np.mean(valid_scores)
        min_score = np.min(valid_scores)
        max_score = np.max(valid_scores)
        logger.info(f"[MOS计算] 最终得分统计:")
        logger.info(f"  文件数量: {len(final_scores)}")
        logger.info(f"  平均分: {avg_score:.2f}")
        logger.info(f"  最低分: {min_score:.2f}")
        logger.info(f"  最高分: {max_score:.2f}")
        logger.info(f"  计算模式: {'有参考' if has_reference else '无参考'}")
        logger.info(f"  使用指标: {', '.join(selected_metrics)}")

    return result


@router.get("/tasks/{task_id}", response_model=TaskResponse)
async def get_task_status(
    task_id: str,
    current_user: Annotated[User, Depends(get_current_active_user)]
) -> TaskResponse:
    """
    获取任务状态
    
    Args:
        task_id: 任务ID
        current_user: 当前登录用户
        
    Returns:
        任务状态信息
    """
    if task_id not in tasks:
        raise HTTPException(status_code=404, detail="任务不存在")

    task = tasks[task_id]
    # 2026-11-21 评审修复（P1-9）：原实现无属主校验，任意登录用户可读他人
    # 任务完整状态（进度/失败原因/文件列表），与 download_result 口径对齐。
    if not current_user.is_admin and task.get("user") != current_user.username:
        raise HTTPException(status_code=403, detail="无权访问此任务")
    return TaskResponse(
        task_id=task["task_id"],
        status=task["status"],
        progress=task["progress"],
        message=task["message"],
        result_file=task.get("result_file"),
        created_at=task["created_at"],
        updated_at=task["updated_at"]
    )


# 指标键名 → 显示名（与报告生成 metric_name_map 一致）
_METRIC_NAME_MAP = {
    'pesq': 'PESQ', 'stoi': 'STOI', 'sisdr': 'SISDR',
    'wer': 'WER', 'tcf': '音色还原度', 'dnsmos': 'DNSMOS',
    'nisqa': 'NISQA', 'scoreq': 'Scoreq', 'utmos': 'UTMOS',
    'dnsmosc_nisqa': 'DNSMOS-C/NISQA', 'dnsmosc_bvcc': 'DNSMOS-C/BVCC',
    'dnsmosc_tencent': 'DNSMOS-C/Tencent',
    'dnsmospro_nisqa': 'DNSMOSPro/NISQA', 'dnsmospro_bvcc': 'DNSMOSPro/BVCC',
    'dnsmospro_vcc2018': 'DNSMOSPro/VCC2018',
    # SAM-Audio Judge（选择键为 sam_judge，展开为 4 个结果键）
    'sam_judge': 'SAM-Audio Judge',
    'judge_overall': 'SAM-Judge总体', 'judge_recall': 'SAM-Judge保留度',
    'judge_precision': 'SAM-Judge干净度', 'judge_faithfulness': 'SAM-Judge忠实度',
    # SNR 成分分析（选择键为 snr_metrics，展开为 6 个结果键）
    'snr_metrics': 'SNR成分分析',
    'noise_floor_snr': '噪底SNR(dB)', 'speech_ratio': '语音帧占比',
    'vocals_resid_snr': '人声残留SNR(dB)', 'vocals_resid_snr_p10': '人声残留SNR最差1s窗(dB)',
    'resid_energy_share': '残差能量占比(%)', 'residual_attribution': '残差归因',
    # 音乐质量指标
    'visqol': 'ViSQOL', 'peaq': 'PEAQb', 'mf0': '旋律F0偏差',
    'ab_pq': 'AudioBox-PQ', 'ab_cu': 'AudioBox-CU',
    'peaq_adv': 'PEAQ损伤明细', 'songeval': 'SongEval五维',
    'band': '多分频带分析', 'note': '音符级诊断',
    # 参考匹配/对齐元数据（原始键口径）
    'match_method': '匹配方式', 'match_ref': '命中参考',
    'align_offset_s': '参考内偏移(s)', 'align_quality': '对齐质量',
}

# SNR 成分分析结果键（None 哨兵口径；补齐填充用 None 不用 0.0，见 metric_name_map 注释）
_SNR_METRIC_RESULT_KEYS = ('noise_floor_snr', 'speech_ratio', 'vocals_resid_snr',
                           'vocals_resid_snr_p10', 'resid_energy_share', 'residual_attribution')


# 得分摘要缓存：task_id -> {mtime, size, summary}
# _read_score_summary 每次列表请求都要给全部完成任务算统计，而 pd.read_excel
# 是慢路径（~13ms/文件 × 全部历史任务），是 /tasks 页面加载慢的主因。
# 任务完成后结果文件不再变化，故按 (mtime, size) 缓存，文件变化自动失效。
_score_summary_cache: dict = {}


def _warm_score_summary_cache() -> None:
    """后台线程预热得分摘要缓存：启动后首个 /tasks 请求免付冷启动 ~2s。"""
    t0 = time.time()
    n = 0
    for tid, t in list(tasks.items()):
        if t.get("status") == "completed":
            _read_score_summary(t)
            n += 1
    logger.info(f"[得分摘要] 缓存预热完成：{n} 个任务，耗时 {time.time()-t0:.2f}s")


def _read_score_summary(task: dict) -> Optional[dict]:
    """
    从已完成任务的结果 Excel 读取综合得分(final_scores)统计。
    返回 {avg, min, max, count}；未完成/无文件/读取失败返回 None。
    结果按 (mtime, size) 缓存，避免每次列表请求重复读全部 Excel。
    """
    if task.get("status") != "completed":
        return None
    rf = task.get("result_file")
    if not rf or not Path(rf).exists():
        return None
    task_id = task.get("task_id")
    try:
        st = os.stat(rf)
        cache_key = (st.st_mtime, st.st_size)
        cached = _score_summary_cache.get(task_id)
        if cached and cached["key"] == cache_key:
            return cached["summary"]
    except OSError:
        return None

    try:
        df = pd.read_excel(rf)
        if "final_scores" not in df.columns:
            return None
        scores = df["final_scores"].dropna()
        if scores.empty:
            return None
        summary = {
            "avg": round(float(scores.mean()), 3),
            "min": round(float(scores.min()), 3),
            "max": round(float(scores.max()), 3),
            "count": int(len(scores)),
        }
        _score_summary_cache[task_id] = {"key": cache_key, "summary": summary}
        return summary
    except Exception as e:
        logger.debug(f"[history] 读取得分摘要失败 {task.get('task_id')}: {e}")
        return None


# 后台线程预热得分摘要缓存（不阻塞服务启动，启动后首个 /tasks 请求免付冷启动 ~2s）
executor.submit(_warm_score_summary_cache)


def _build_task_item(task: dict) -> dict:
    """
    把内存任务字典构造为前端友好的列表项（list_tasks 与 list_history 共用）。
    包含：文件信息、耗时、选用指标、综合得分摘要。
    """
    uploaded = task.get("uploaded_files", [])
    item = {
        "task_id": task.get("task_id"),
        "status": task.get("status"),
        "progress": task.get("progress", 0),
        "message": task.get("message", ""),
        "result_file": task.get("result_file"),
        "created_at": task.get("created_at"),
        "updated_at": task.get("updated_at"),
        "files": uploaded,
        "file_count": len(uploaded),
        "selected_metrics": task.get("selected_metrics"),
        "audio_type": task.get("audio_type", "voice"),
        "ref_match_summary": task.get("ref_match_summary"),
    }
    if uploaded:
        names = [os.path.splitext(f)[0] for f in uploaded[:2]]
        summary = ", ".join(names)
        if len(uploaded) > 2:
            summary += f" 等{len(uploaded)}个文件"
        item["file_summary"] = summary
    else:
        item["file_summary"] = "(无文件)"

    # 耗时（秒）
    try:
        c_at = datetime.fromisoformat(task.get("created_at", ""))
        u_at = datetime.fromisoformat(task.get("updated_at", ""))
        item["duration_seconds"] = round((u_at - c_at).total_seconds(), 1)
    except Exception:
        item["duration_seconds"] = None

    # 选用指标：计数 + 显示名
    sel = task.get("selected_metrics") or []
    item["metric_count"] = len(sel)
    item["metric_names"] = [_METRIC_NAME_MAP.get(m, m) for m in sel]

    # 综合得分统计
    item["score_summary"] = _read_score_summary(task)
    return item


@router.get("/tasks")
async def list_tasks(
    current_user: Annotated[User, Depends(get_current_active_user)]
) -> List[dict]:
    """
    获取所有任务列表

    Args:
        current_user: 当前登录用户

    Returns:
        任务列表
    """
    # 管理员可见全部任务；普通用户只看自己创建的（含历史 user=admin 的孤儿任务仅管理员可见）
    user_tasks = []
    for task in tasks.values():
        if not current_user.is_admin and task.get("user") != current_user.username:
            continue
        user_tasks.append(_build_task_item(task))
    # 按 created_at 降序（最新在前），与前端期望一致；dict 插入顺序不可靠
    user_tasks.sort(key=lambda t: t.get("created_at") or "", reverse=True)
    return user_tasks


@router.get("/history")
async def list_history(
    current_user: Annotated[User, Depends(get_current_active_user)],
    page: int = 1,
    page_size: int = 10,
    date: Optional[str] = None,
) -> dict:
    """
    分页获取历史任务，并按自然日归类统计。

    Args:
        page: 页码，从1开始
        page_size: 每页条数，默认10
        date: 可选日期筛选 'YYYY-MM-DD'，仅返回该日创建的任务；不传则返回全部

    Returns:
        {
          "items": [当前页任务摘要],
          "total": 命中总数,
          "page": 当前页,
          "page_size": 每页条数,
          "total_pages": 总页数,
          "date": 筛选日期或null,
          "categories": {"2026-08-06": 5, "2026-08-05": 3, ...}  # 按自然日归类
        }
    """
    # 1) 管理员看全部；普通用户只看自己的
    user_tasks = [t for t in tasks.values()
                  if current_user.is_admin or t.get("user") == current_user.username]

    # 2) 按自然日归类统计（始终基于该用户全部任务，不受 date 筛选影响）
    categories: dict = {}
    for t in user_tasks:
        ds = to_date_str(t.get("created_at", ""))
        if not ds:
            ds = "未知日期"
        categories[ds] = categories.get(ds, 0) + 1
    # 日期降序（未知日期排最后）
    categories = dict(
        sorted(categories.items(), key=lambda kv: (kv[0] != "未知日期", kv[0]), reverse=True)
    )

    # 3) 日期筛选
    if date:
        filtered = [
            t for t in user_tasks if to_date_str(t.get("created_at", "")) == date
        ]
    else:
        filtered = user_tasks

    # 4) 按 created_at 倒序
    filtered.sort(key=lambda t: t.get("created_at", ""), reverse=True)
    total = len(filtered)

    # 5) 分页
    page = max(1, page)
    page_size = max(1, min(page_size, 200))
    total_pages = (total + page_size - 1) // page_size if total else 0
    start = (page - 1) * page_size
    page_items = filtered[start:start + page_size]

    # 6) 构造摘要（与 list_tasks 共用 _build_task_item，字段一致）
    items = [_build_task_item(t) for t in page_items]

    return {
        "items": items,
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
        "date": date,
        "categories": categories,
    }


@router.get("/download/{task_id}")
async def download_result(
    task_id: str,
    current_user: Annotated[User, Depends(get_current_active_user)]
) -> FileResponse:
    """
    下载处理结果

    Args:
        task_id: 任务ID
        current_user: 当前登录用户

    Returns:
        Excel文件
    """
    if task_id not in tasks:
        raise HTTPException(status_code=404, detail="任务不存在")

    task = tasks[task_id]
    if not current_user.is_admin and task.get("user") != current_user.username:
        raise HTTPException(status_code=403, detail="无权访问此任务")

    if not task.get("result_file"):
        raise HTTPException(status_code=400, detail="结果文件尚未生成")

    result_file = Path(task["result_file"])
    if not result_file.exists():
        raise HTTPException(status_code=404, detail="结果文件不存在")

    return FileResponse(
        result_file,
        filename=f"MOS评分结果_{task_id[:8]}.xlsx",
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )


@router.get("/results/{task_id}/export")
async def export_results_pdf(
    task_id: str,
    current_user: Annotated[User, Depends(get_current_active_user)]
):
    """导出 MOS 任务结果为 PDF 报表。

    报表含封面/任务概览 + 综合得分统计 + 指标分布图表 + 完整明细表 + 指标说明。
    PDF 由 weasyprint 从 HTML 生成，matplotlib 渲染图表。
    """
    if task_id not in tasks:
        raise HTTPException(status_code=404, detail="任务不存在")

    task = tasks[task_id]
    if not current_user.is_admin and task.get("user") != current_user.username:
        raise HTTPException(status_code=403, detail="无权访问此任务")

    if task.get("status") != "completed":
        raise HTTPException(status_code=400, detail="任务尚未完成")
    if not task.get("result_file"):
        raise HTTPException(status_code=400, detail="结果文件尚未生成")

    result_file = Path(task["result_file"])
    if not result_file.exists():
        raise HTTPException(status_code=404, detail="结果文件不存在")

    import pandas as pd
    try:
        df = pd.read_excel(result_file)
    except Exception as e:
        logger.error(f"[export] 读取结果文件失败 {task_id}: {e}")
        raise HTTPException(status_code=500, detail=f"读取结果文件失败: {e}")

    # 组装报表元数据
    sel = task.get("selected_metrics") or []
    metrics_text = "、".join(_METRIC_NAME_MAP.get(m, m) for m in sel) if sel else "全部指标"
    report_task = {
        "task_id": task_id,
        "file_count": len(task.get("uploaded_files") or []),
        "created_at": task.get("created_at"),
        "updated_at": task.get("updated_at"),
        "user": task.get("user", ""),
        "metrics_text": metrics_text,
    }

    try:
        from app.core.mos_report import build_mos_report_pdf
        pdf_bytes = await asyncio.to_thread(build_mos_report_pdf, report_task, df)
    except Exception as e:
        logger.exception(f"[export] 生成 PDF 报表失败 {task_id}: {e}")
        raise HTTPException(status_code=500, detail=f"生成报表失败: {e}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"MOS报表_{task_id[:8]}_{stamp}.pdf"
    # 写盘留档，失败不阻断返回
    try:
        out_dir = Path(settings.paths.result_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / filename).write_bytes(pdf_bytes)
    except Exception as e:
        logger.warning(f"[export] 报表留档失败 {task_id}: {e}")

    from urllib.parse import quote
    from fastapi import Response
    ascii_name = f"mos_report_{task_id[:8]}_{stamp}.pdf"
    encoded = quote(filename)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": (
                f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{encoded}"
            )
        },
    )


@router.get("/results/{task_id}")
async def get_task_results(
    task_id: str,
    current_user: Annotated[User, Depends(get_current_active_user)]
) -> dict:
    """
    获取任务详细结果数据（用于前端展示）

    Args:
        task_id: 任务ID
        current_user: 当前登录用户

    Returns:
        详细结果数据
    """
    if task_id not in tasks:
        raise HTTPException(status_code=404, detail="任务不存在")

    task = tasks[task_id]
    if not current_user.is_admin and task.get("user") != current_user.username:
        raise HTTPException(status_code=403, detail="无权访问此任务")

    if task.get("status") != "completed":
        raise HTTPException(status_code=400, detail="任务尚未完成")

    if not task.get("result_file"):
        raise HTTPException(status_code=400, detail="结果文件尚未生成")

    result_file = Path(task["result_file"])
    if not result_file.exists():
        raise HTTPException(status_code=404, detail="结果文件不存在")

    try:
        # 读取Excel文件
        import pandas as pd
        df = pd.read_excel(result_file)

        # 转换为JSON格式（NaN/Inf 统一转 None，否则 json.dumps 报
        # "Out of range float values are not JSON compliant"）
        df = df.replace([float("inf"), float("-inf")], None)
        results = json.loads(df.to_json(orient='records', force_ascii=False))

        return {
            "task_id": task_id,
            "status": "completed",
            "results": results,
            "columns": df.columns.tolist(),
            "total_files": len(results)
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"读取结果文件失败: {e}")
        raise HTTPException(status_code=500, detail=f"读取结果文件失败: {str(e)}")


@router.get("/audio/{task_id}/{filename:path}")
async def get_source_audio(
    task_id: str,
    filename: str,
    current_user: User = Depends(require_audio_token),
):
    """
    获取上传的原始音频文件（用于结果详情页试听，支持 ?token= 查询参数）

    Args:
        task_id: 任务ID
        filename: 音频文件名
        current_user: 当前登录用户（可选，支持token参数）

    Returns:
        音频文件流
    """
    logger.info(f"[MOS试听] 获取原始音频 - task_id: {task_id}, filename: {filename}")

    if task_id not in tasks:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="任务不存在")

    # 2026-11-21 评审修复（P1-9/P1-18）：原实现用宽松鉴权且不判属主，
    # 任意登录用户可用完整登录 JWT 经 ?token= 听他人原始音频与切分段。
    # 现要求登录并校验属主（管理员放行）。
    task = tasks[task_id]
    if not current_user or (not current_user.is_admin and task.get("user") != current_user.username):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="无权访问此任务")

    # 路径安全校验：禁止包含目录分隔符或 .. 的文件名，防止路径穿越
    if '/' in filename or '\\' in filename or '..' in filename.split('/'):
        logger.warning(f"[MOS试听] 非法文件名被拒绝: {filename}")
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="非法文件名")

    # 优先查找上传目录（无参考/未对齐的文件）
    # 如果未找到，再尝试切分对齐后的临时目录（有参考且已对齐的文件）
    base_upload = (Path(settings.paths.upload_dir) / task_id).resolve()
    base_split = (Path(settings.paths.temp_dir) / f"{task_id}_split").resolve()
    upload_path = (base_upload / filename).resolve()
    split_path = (base_split / filename).resolve()

    # resolve 后必须仍位于各自基目录内，防止符号链接等绕过
    if upload_path.exists() and upload_path.is_relative_to(base_upload):
        file_path = upload_path
        logger.info(f"[MOS试听] 使用上传目录文件: {file_path}")
    elif split_path.exists() and split_path.is_relative_to(base_split):
        file_path = split_path
        logger.info(f"[MOS试听] 使用切分对齐目录文件: {file_path}")
    else:
        logger.error(f"[MOS试听] 文件不存在或越权访问 - 上传目录: {upload_path}")
        logger.error(f"[MOS试听] 文件不存在或越权访问 - 切分目录: {split_path}")
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="音频文件不存在")

    # 推断媒体类型
    ext = file_path.suffix.lower()
    media_type_map = {
        '.wav': 'audio/wav',
        '.mp3': 'audio/mpeg',
        '.flac': 'audio/flac',
        '.ogg': 'audio/ogg',
        '.m4a': 'audio/mp4',
    }
    media_type = media_type_map.get(ext, 'audio/wav')

    logger.info(f"[MOS试听] 返回音频文件: {file_path}, media_type: {media_type}")
    return FileResponse(
        file_path,
        media_type=media_type,
        filename=filename,
        headers={
            "X-Task-Id": task_id,
            "Accept-Ranges": "bytes",
        },
    )


@router.delete("/tasks/{task_id}")
async def delete_task(
    task_id: str,
    current_user: Annotated[User, Depends(get_current_active_user)]
) -> dict:
    """
    删除任务及其相关文件
    
    Args:
        task_id: 任务ID
        current_user: 当前登录用户
        
    Returns:
        删除结果
    """
    if task_id not in tasks:
        raise HTTPException(status_code=404, detail="任务不存在")
    
    task = tasks[task_id]
    if not current_user.is_admin and task.get("user") != current_user.username:
        raise HTTPException(status_code=403, detail="无权删除此任务")
    
    # 清理文件
    task_upload_dir = Path(settings.paths.upload_dir) / task_id
    if task_upload_dir.exists():
        shutil.rmtree(task_upload_dir)
    
    split_dir = Path(settings.paths.temp_dir) / f"{task_id}_split"
    if split_dir.exists():
        shutil.rmtree(split_dir)
    
    align_dir = Path(settings.paths.temp_dir) / f"{task_id}_aligned"
    if align_dir.exists():
        shutil.rmtree(align_dir)
    
    if task.get("result_file"):
        result_file = Path(task["result_file"])
        if result_file.exists():
            result_file.unlink()
    
    del tasks[task_id]
    _score_summary_cache.pop(task_id, None)

    # 同步删除持久化元数据
    store = get_task_store()
    if store is not None:
        await store.delete(task_id)

    logger.info(f"任务删除: {task_id}, 用户: {current_user.username}")

    return {"message": "任务已删除", "task_id": task_id}


# WebSocket 连接管理（使用共享模块的 ConnectionManager，import 已移至文件顶部）
manager = ConnectionManager()


@router.websocket("/ws/{task_id}")
async def websocket_endpoint(
    websocket: WebSocket,
    task_id: str
):
    """
    WebSocket实时进度推送
    
    Args:
        websocket: WebSocket连接
        task_id: 任务ID
    
    鉴权（2026-11-21 评审修复 P1-9）：浏览器 WS 不受 CORS 约束，原实现无任何
    校验，未登录者拿到 task_id 即可观测进度与失败原因原文。现要求 ?token=
    携带登录 JWT 且属主/管理员匹配，否则拒绝握手。
    """
    from app.core.security import decode_token
    token = websocket.query_params.get("token")
    payload = decode_token(token) if token else None
    if not payload:
        await websocket.close(code=4401, reason="未认证")
        return
    username = payload.get("sub")
    is_admin = bool(payload.get("is_admin"))
    task = tasks.get(task_id)
    if task is None:
        await websocket.close(code=4404, reason="任务不存在")
        return
    if not is_admin and task.get("user") != username:
        await websocket.close(code=4403, reason="无权访问此任务")
        return
    await manager.connect(websocket, task_id)
    try:
        while True:
            if task_id in tasks:
                task = tasks[task_id]
                try:
                    await websocket.send_json({
                        "status": task["status"],
                        "progress": task["progress"],
                        "message": task["message"]
                    })
                except Exception:
                    # 连接异常，退出循环
                    break
            await asyncio.sleep(1)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        manager.disconnect(task_id)


@router.get("/performance")
async def get_performance_metrics(
    current_user: Annotated[User, Depends(get_current_active_user)]
) -> dict:
    """
    获取MOS计算性能统计
    
    Args:
        current_user: 当前登录用户
        
    Returns:
        性能统计信息
    """
    # 获取性能报告
    perf_report = {}
    try:
        perf_report = get_performance_report()
    except Exception as e:
        logger.warning(f"获取性能报告失败: {e}")

    return {
        "performance_report": perf_report,
        "global_stats": performance_stats,
        "timestamp": datetime.now().isoformat()
    }


@router.post("/performance/reset")
async def reset_performance_metrics(
    current_user: Annotated[User, Depends(require_admin)]
) -> dict:
    """
    重置性能统计
    
    Args:
        current_user: 当前登录用户
        
    Returns:
        操作结果
    """
    global performance_stats
    performance_stats = {}

    try:
        reset_performance_tracking()
    except Exception as e:
        logger.warning(f"重置性能跟踪失败: {e}")
    
    return {
        "message": "性能统计已重置",
        "timestamp": datetime.now().isoformat()
    }
