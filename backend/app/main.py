"""
AudioMOS FastAPI 主应用入口
提供音频质量评估的RESTful API服务
"""
import os
import time
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from contextlib import asynccontextmanager

from app.core.config import settings
from app.core.logging_config import logger, log_request
from app.api import auth, mos, reference_audio, subjective, feedback, diagnosis


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    应用生命周期管理
    """
    start_time = time.time()
    
    # 启动时执行
    logger.info("=" * 60)
    logger.info("AudioMOS 系统启动")
    logger.info("=" * 60)
    
    # 系统信息日志
    logger.info("[系统配置]")
    logger.info(f"  服务地址: {settings.server.host}:{settings.server.port}")
    logger.info(f"  调试模式: {settings.server.debug}")
    logger.info(f"  CUDA启用: {settings.cuda.enabled}")
    if settings.cuda.enabled:
        logger.info(f"  GPU设备ID: {settings.cuda.device_id}")
    logger.info(f"  参考音频目录: {settings.paths.ref_dir}")
    logger.info(f"  上传目录: {settings.paths.upload_dir}")
    logger.info(f"  结果目录: {settings.paths.result_dir}")
    
    # 检查目录是否存在
    logger.info("[目录检查]")
    for dir_name, dir_path in [
        ("参考音频", settings.paths.ref_dir),
        ("上传文件", settings.paths.upload_dir),
        ("结果文件", settings.paths.result_dir),
    ]:
        if os.path.exists(dir_path):
            logger.info(f"  ✅ {dir_name}: {dir_path}")
        else:
            logger.warning(f"  ⚠️  {dir_name}: {dir_path} (不存在)")
    
    # 初始化MOS模型
    logger.info("[模型初始化]")
    try:
        logger.info("  正在初始化MOS模型...")
        mos.init_models()
        logger.info("  ✅ MOS模型初始化成功")
    except Exception as e:
        logger.error(f"  ❌ MOS模型初始化失败: {e}")
        import traceback
        logger.error(f"  错误详情: {traceback.format_exc()}")
    
    # 启动任务队列
    logger.info("[任务队列]")
    try:
        logger.info("  正在启动任务队列...")
        from app.core.task_queue import task_queue
        from app.api.mos import process_audio_task
        await task_queue.start(process_audio_task)
        logger.info("  ✅ 任务队列启动成功")
    except Exception as e:
        logger.error(f"  ❌ 任务队列启动失败: {e}")
        import traceback
        logger.error(f"  错误详情: {traceback.format_exc()}")

    # GPU设备初始化(多卡部署支持)
    logger.info("[GPU设备配置]")
    try:
        import torch
        
        # 从配置读取GPU ID
        gpu_id = settings.cuda.device_id
        
        # 验证CUDA可用性
        if torch.cuda.is_available():
            device_count = torch.cuda.device_count()
            
            logger.info(f"  检测到 {device_count} 张GPU")
            
            # 验证GPU ID有效性
            if gpu_id >= device_count:
                logger.warning(
                    f"  ⚠️ 配置的GPU ID({gpu_id})超出范围(0-{device_count-1}), "
                    f"自动调整为GPU 0"
                )
                gpu_id = 0
                settings.cuda.device_id = 0
            
            # 设置默认设备
            torch.cuda.set_device(gpu_id)
            
            # 获取设备信息
            device_name = torch.cuda.get_device_name(gpu_id)
            total_memory = torch.cuda.get_device_properties(gpu_id).total_memory / 1024**3
            compute_capability_major = torch.cuda.get_device_properties(gpu_id).major
            compute_capability_minor = torch.cuda.get_device_properties(gpu_id).minor
            
            logger.info(f"  ✅ GPU初始化成功:")
            logger.info(f"     配置GPU ID: {gpu_id}")
            logger.info(f"     设备名称: {device_name}")
            logger.info(f"     显存容量: {total_memory:.1f} GB")
            logger.info(f"     计算能力: {compute_capability_major}.{compute_capability_minor}")
            
            # 显存限制(可选)
            if settings.cuda.memory_fraction is not None:
                try:
                    torch.cuda.set_per_process_memory_fraction(
                        settings.cuda.memory_fraction, 
                        gpu_id
                    )
                    logger.info(
                        f"     显存限制: {settings.cuda.memory_fraction*100:.1f}% "
                        f"(约 {total_memory * settings.cuda.memory_fraction:.1f} GB)"
                    )
                except Exception as e:
                    logger.warning(f"     ⚠️ 显存限制设置失败: {e}")
            
            # 当前显存占用验证（用 mem_get_info 取真实空闲/总量，避免 memory_reserved 语义矛盾）
            try:
                _free_mem, _total_mem = torch.cuda.mem_get_info(gpu_id)
                used_memory_gb = (_total_mem - _free_mem) / 1024**3
                logger.info(f"     当前占用: {used_memory_gb:.3f} GB")
            except Exception as e:
                logger.warning(f"     显存占用查询失败: {e}")
            
        else:
            logger.warning("  ⚠️ CUDA不可用,服务将使用CPU模式运行")
            logger.warning("     性能将大幅降低,建议检查CUDA安装")
            gpu_id = -1  # CPU模式标记
            
    except Exception as e:
        logger.error(f"  ❌ GPU初始化失败: {e}")
        import traceback
        logger.error(f"  错误详情: {traceback.format_exc()}")
        logger.warning("  将尝试使用CPU模式运行")

    # 启动GPU显存监控守护线程
    logger.info("[GPU显存监控]")
    try:
        logger.info("  正在启动GPU显存监控守护线程...")
        from app.core.gpu_monitor import init_gpu_monitor
        
        # 传入GPU ID和阈值配置
        gpu_monitor = init_gpu_monitor(
            gpu_id=settings.cuda.device_id  # 使用配置的GPU ID
        )
        
        # 更新阈值配置(覆盖默认值)
        gpu_monitor.warning_threshold_mb = settings.cuda.warning_threshold_mb
        gpu_monitor.critical_threshold_mb = settings.cuda.critical_threshold_mb
        
        gpu_monitor.start()
        app.state.gpu_monitor = gpu_monitor  # 保存到app.state以便shutdown时停止
        
        logger.info(
            f"  ✅ GPU显存监控线程启动成功 "
            f"(GPU {settings.cuda.device_id}, "
            f"警告阈值={settings.cuda.warning_threshold_mb}MB, "
            f"严重阈值={settings.cuda.critical_threshold_mb}MB)"
        )
    except Exception as e:
        logger.error(f"  ❌ GPU显存监控启动失败: {e}")
        import traceback
        logger.error(f"  错误详情: {traceback.format_exc()}")

    # 多卡设备管理器（仅多卡环境启用自动选卡策略）
    logger.info("[多卡设备管理]")
    try:
        from app.core.gpu_device_manager import init_gpu_device_manager
        device_mgr = init_gpu_device_manager()
        app.state.gpu_device_manager = device_mgr
        if device_mgr.cuda_available:
            for g in device_mgr.get_all_gpu_status():
                logger.info(
                    f"  GPU{g['gpu_id']}: {g['name']} "
                    f"显存 {g.get('free_mb')}MB 可用 / {g['total_mb']}MB "
                    f"(使用率 {g.get('used_pct')}%)"
                )
            if device_mgr.multi_gpu:
                logger.info("  ✅ 多卡环境已启用自动选择最闲卡策略")
            else:
                logger.info("  ℹ️ 单卡环境，保持原有设备行为")
        else:
            logger.info("  ℹ️ CUDA不可用，跳过多卡设备管理")
    except Exception as e:
        logger.error(f"  ❌ 多卡设备管理初始化失败: {e}")
        import traceback
        logger.error(f"  错误详情: {traceback.format_exc()}")

    # 显存闲时释放守护线程
    logger.info("[显存闲时释放]")
    try:
        if settings.cuda.idle_release_enabled:
            from app.core.gpu_idle_releaser import init_gpu_idle_releaser
            from app.core.task_queue import task_queue as _tq
            from app.api import mos as _mos_api

            # 卸载回调：调用 MOSCompute 的卸载方法
            def _unload_models():
                _mos_api.mos_compute.unload_all_models()

            # 忙碌判定：任务队列有处理中的任务则视为忙碌
            def _is_busy():
                try:
                    return _tq.get_processing_count() > 0
                except Exception:
                    return False

            idle_releaser = init_gpu_idle_releaser(
                unload_callback=_unload_models,
                is_busy_callback=_is_busy,
                idle_timeout=float(settings.cuda.idle_timeout_seconds),
                check_interval=60.0,
            )
            idle_releaser.start()
            app.state.gpu_idle_releaser = idle_releaser
            logger.info(
                f"  ✅ 显存闲时释放线程启动成功 "
                f"(空闲超时={settings.cuda.idle_timeout_seconds}s)"
            )
        else:
            logger.info("  ℹ️ 显存闲时释放已禁用 (idle_release_enabled=false)")
    except Exception as e:
        logger.error(f"  ❌ 显存闲时释放启动失败: {e}")
        import traceback
        logger.error(f"  错误详情: {traceback.format_exc()}")

    # 恢复 mos_ref 特征预计算状态（重启前中断的标记为 partial，不自动抢 GPU）
    logger.info("[特征预计算恢复]")
    try:
        from app.core.compare_precompute import get_precompute_manager
        from app.api.subjective import _store_get
        await get_precompute_manager().recover(_store_get())
        logger.info("  ✅ 特征预计算状态恢复完成")
    except Exception as e:
        logger.warning(f"  ⚠️ 特征预计算恢复失败（不影响服务）: {e}")

    elapsed_time = time.time() - start_time
    logger.info("=" * 60)
    logger.info(f"系统启动完成 (耗时: {elapsed_time:.2f}s)")
    logger.info("=" * 60)
    
    yield
    
    # 关闭时执行
    logger.info("=" * 60)
    logger.info("AudioMOS 系统关闭中...")
    logger.info("=" * 60)
    
    try:
        from app.core.task_queue import task_queue
        await task_queue.stop()
        logger.info("  ✅ 任务队列已停止")
    except Exception as e:
        logger.error(f"  ❌ 任务队列停止失败: {e}")

    try:
        if hasattr(app.state, "gpu_monitor"):
            app.state.gpu_monitor.stop()
            logger.info("  ✅ GPU显存监控线程已停止")
    except Exception as e:
        logger.error(f"  ❌ GPU显存监控停止失败: {e}")

    try:
        if hasattr(app.state, "gpu_idle_releaser"):
            app.state.gpu_idle_releaser.stop()
            logger.info("  ✅ 显存闲时释放线程已停止")
    except Exception as e:
        logger.error(f"  ❌ 显存闲时释放停止失败: {e}")

    try:
        from app.core.nvml_utils import shutdown_nvml_helper
        shutdown_nvml_helper()
        logger.info("  ✅ NVML 句柄已释放")
    except Exception as e:
        logger.error(f"  ❌ NVML 释放失败: {e}")

    logger.info("=" * 60)
    logger.info("AudioMOS 系统已关闭")
    logger.info("=" * 60)


# 创建FastAPI应用
app = FastAPI(
    title="AudioMOS API",
    description="音频质量评估系统后端API",
    version="1.0.0",
    lifespan=lifespan
)

# 配置CORS — 从环境变量读取允许的来源。
# 安全约束：allow_credentials=True 时不允许通配符 "*"（否则任意站点可携带凭据跨域请求）。
# 未显式配置时，本服务前后端同源、无需跨域，默认关闭凭据并仅放行同源。
# 生产/跨域部署应设置: export AUDIOMOS_CORS_ORIGINS="https://your-domain.com"
_cors_origins_str = os.getenv("AUDIOMOS_CORS_ORIGINS", "")
_cors_origins = [o.strip() for o in _cors_origins_str.split(",") if o.strip()]
_cors_wildcard = "*" in _cors_origins or not _cors_origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins if _cors_origins and not _cors_wildcard else ["*"],
    allow_credentials=not _cors_wildcard,  # 通配符来源下禁用凭据，规避 CSRF/凭据滥用
    allow_methods=["*"],
    allow_headers=["*"],
)


# ========== 请求耗时日志中间件 ==========
@app.middleware("http")
async def log_request_duration(request: Request, call_next):
    """记录每个HTTP请求的耗时"""
    start = time.time()
    response = await call_next(request)
    duration_ms = (time.time() - start) * 1000
    # 只记录API请求，跳过静态文件
    path = request.url.path
    if path.startswith("/api/") or path.startswith("/health"):
        log_request(
            method=request.method,
            path=path,
            status_code=response.status_code,
            duration_ms=duration_ms,
        )
    return response


@app.get("/health")
async def health_check():
    """
    健康检查接口
    """
    return {
        "status": "healthy",
        "service": "audiomos-api",
        "version": "1.0.0"
    }


# 注册路由
app.include_router(auth.router, prefix="/api")
app.include_router(mos.router, prefix="/api")
app.include_router(reference_audio.router, prefix="/api")
app.include_router(subjective.router, prefix="/api")
app.include_router(feedback.router, prefix="/api")
app.include_router(diagnosis.router, prefix="/api")


# ========== 前后端一体模式：托管前端静态文件 ==========
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STATIC_DIR = os.path.join(_PROJECT_ROOT, "frontend", "static")
INDEX_HTML = os.path.join(STATIC_DIR, "index.html")

logger.info(f"静态文件目录: {STATIC_DIR}")

# 挂载静态资源
app.mount("/assets", StaticFiles(directory=os.path.join(STATIC_DIR, "assets")), name="assets")

# 根路径返回前端首页
@app.get("/")
async def serve_index():
    return FileResponse(INDEX_HTML)

# SPA 回退：非 API 路径返回前端首页
@app.get("/{full_path:path}")
async def serve_spa(full_path: str):
    if full_path.startswith("api/") or full_path.startswith("docs") or full_path.startswith("openapi.json"):
        return {"detail": "Not Found"}
    # 2026-11-21 评审修复（P0-1）：原实现 os.path.join(STATIC_DIR, path) 无解析校验，
    # %2e%2e 编码的遍历路径可直接读任意文件（实测读出 .env.secret 与 /etc/passwd）。
    # 必须 realpath 解析后再验证仍在静态目录内。
    candidate = os.path.realpath(os.path.join(STATIC_DIR, full_path))
    static_root = os.path.realpath(STATIC_DIR)
    if (candidate.startswith(static_root + os.sep)
            and os.path.isfile(candidate)):
        return FileResponse(candidate)
    return FileResponse(INDEX_HTML)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.server.host,
        port=settings.server.port,
        reload=settings.server.debug
    )
