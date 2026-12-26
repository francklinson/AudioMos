"""
主观评测 API 路由

四组端点：
1. 实验管理（需登录；属主或管理员可写）：创建/列表/详情/更新/删除/激活/关闭
2. 听音作答（需内网账号登录）：获取实验信息/开始会话/
   提交作答（单条/批量）/续答恢复/完成
3. 音频服务（需内网账号登录，JWT 经 ?token= 透传）：刺激音频流
4. 结果分析（需登录；属主或管理员）：汇总统计/明细/导出 Excel

试次模型：开始会话时服务端按实验类型+group 编排并固化 trials 序列（含随机化
与 ABX 正解），前端按 trial 逐屏推进，刷新后经 resume 恢复到断点。

听音人模型：听音人须用内网 CAS 账号登录后作答；听音人标识取登录用户名，
原始 IP 记录备查。实验自身的 access_token 不再作为听音凭证。
"""
import os
import asyncio
import secrets
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Annotated, Dict

from fastapi import (
    APIRouter, Depends, File, HTTPException, Request, UploadFile,
    status, Query,
)
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from app.api.auth import get_current_active_user, get_current_user, get_current_user_optional, ListenAuth, require_audio_token
from app.core.security import User
from app.core.config import settings
from app.core.logging_config import logger
from app.core.subjective_report import build_report_pdf
from app.core.subjective_store import (
    get_subjective_store, init_subjective_store, SubjectiveStore, build_trials,
)

router = APIRouter(prefix="/subjective", tags=["主观评测"])

# 模块加载时初始化存储（subjective_dir 已在 config.py 解析为绝对路径）
_store = init_subjective_store(settings.paths.subjective_dir)

SUPPORTED_TYPES = {"mos", "mos_ref", "mushra", "abx", "detection"}
SUPPORTED_AUDIO_EXT = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


# ── 听音鉴权说明 ───────────────────────────────────────
# 听音作答端点（/listen/*、/audio、/compare）改为强制内网账号登录：
#   - 业务端点用 ListenAuth（严格模式，无 JWT 直接 401），并为音频/特征端点
#     签发短时效 scope=audio 受限令牌（替代透传完整登录 JWT，降低 URL 泄露风险）
#   - 音频/特征端点用 require_audio_token 接受 ?token=<音频令牌>
# 实验自身的 access_token 不再作为听音凭证（保留字段，未作迁移）。
# 听音人标识由 IP 派生改为登录用户名（username），原始 IP 仍记录备查。


def _store_get() -> SubjectiveStore:
    s = get_subjective_store()
    if s is None:
        raise HTTPException(status_code=500, detail="主观评测存储未初始化")
    return s


def _check_exp_owner_or_admin(exp: Optional[dict], current_user: User) -> None:
    """属主隔离：管理员可操作任意实验；普通用户仅能操作自己创建的实验。
    实验不存在时抛 404（避免通过该接口探测实验存在性）。"""
    if not exp:
        raise HTTPException(status_code=404, detail="实验不存在")
    if current_user.is_admin:
        return
    if exp.get("created_by") != current_user.username:
        raise HTTPException(status_code=403, detail="无权操作他人创建的实验")


def _check_session_owner(session: Optional[dict], current_user: User) -> None:
    """听音会话属主校验：会话的 listener_id 必须等于当前登录用户名。
    会话不存在抛 404；归属不符抛 403（防止用他人 sessionId 越权读写作答，
    同时让前端对历史 ip: 会话/他人会话的 resume 失败后回退到新建会话）。"""
    if not session:
        raise HTTPException(status_code=404, detail="会话不存在")
    if session.get("listener_id") != current_user.username:
        raise HTTPException(status_code=403, detail="无权操作他人的听音会话")


def _client_ip(request: Request) -> Optional[str]:
    """获取听音人客户端 IP。优先取 X-Forwarded-For 首段（反向代理场景），
    否则回退到 request.client.host。"""
    xff = request.headers.get("x-forwarded-for")
    if xff:
        return xff.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return None


def _audio_url(exp_id: str, audio_name: str, token: str) -> Optional[str]:
    """拼音频流URL。token 为 ListenAuth 签发的短时效音频令牌（scope=audio），
    wavesurfer/<audio> 无法设请求头，故经 ?token= 透传，由 /audio 端点用
    require_audio_token 校验。"""
    return f"/api/subjective/audio/{exp_id}/{audio_name}?token={token}" if audio_name else None


# ════════════════════════════════════════════════════════
#  1. 实验管理（admin）
# ════════════════════════════════════════════════════════
class ExperimentCreate(BaseModel):
    name: str
    type: str
    config: dict = {}
    stimuli: List[dict] = []   # [{stimulus_id, label, role, group, audio_path(or filename)}]


@router.post("/experiments")
async def create_experiment(
    payload: ExperimentCreate,
    current_user: Annotated[User, Depends(get_current_active_user)],
) -> dict:
    """创建主观评测实验（draft 态）。普通用户也可创建。"""
    if payload.type not in SUPPORTED_TYPES:
        raise HTTPException(status_code=400, detail=f"不支持的类型: {payload.type}")
    store = _store_get()
    data = payload.model_dump()
    data["created_by"] = current_user.username
    exp = await store.create_experiment(data)
    return exp


@router.get("/experiments")
async def list_experiments(
    current_user: Annotated[User, Depends(get_current_active_user)],
) -> List[dict]:
    """列出所有实验（按创建时间倒序），附带已完成作答人数。"""
    store = _store_get()
    exps = await store.list_experiments()
    for e in exps:
        e["completed_sessions"] = await store.count_completed_sessions(e["experiment_id"])
    return exps


@router.get("/experiments/active/list")
async def list_active_experiments(
    current_user: Annotated[User, Depends(get_current_user)],
) -> List[dict]:
    """列出可参与的活跃实验（需内网账号登录）。供听音打分子视图展示实验列表，
    听音人点击即进入。音频URL改用登录JWT拼接，不再返回实验 access_token。"""
    store = _store_get()
    all_exps = await store.list_experiments()
    out = []
    for e in all_exps:
        if e.get("status") != "active":
            continue
        out.append({
            "experiment_id": e.get("experiment_id"),
            "name": e.get("name"),
            "type": e.get("type"),
            "stimuli_count": len(e.get("stimuli") or []),
            "created_at": e.get("created_at"),
        })
    return out


@router.get("/experiments/{exp_id}")
async def get_experiment(
    exp_id: str,
    current_user: Annotated[User, Depends(get_current_active_user)],
) -> dict:
    store = _store_get()
    exp = await store.get_experiment(exp_id)
    # 2026-11-21 评审修复（P1-14）：原实现漏属主校验，任意登录用户可读他人
    # 实验 meta（含 access_token/created_by/完整配置）；与同文件其余 10 处对齐。
    _check_exp_owner_or_admin(exp, current_user)
    if not exp:
        raise HTTPException(status_code=404, detail="实验不存在")
    return exp


@router.put("/experiments/{exp_id}")
async def update_experiment(
    exp_id: str,
    payload: dict,
    current_user: Annotated[User, Depends(get_current_active_user)],
) -> dict:
    """更新实验配置（仅 draft 态可改 name/config/stimuli）。
    出于安全考虑，status 与 access_token 不允许经此接口修改——只能经由
    专门的 activate/close 流程。普通用户仅可改自己创建的实验。"""
    store = _store_get()
    exp = await store.get_experiment(exp_id)
    _check_exp_owner_or_admin(exp, current_user)
    if exp.get("status") != "draft":
        raise HTTPException(status_code=400, detail="仅草稿态实验可修改")
    # 过滤掉危险字段，防止通过 PUT 绕过 activate 设置 token/状态
    safe = {k: v for k, v in payload.items() if k in ("name", "config", "stimuli")}
    updated = await store.update_experiment(exp_id, safe)
    return updated


class ExperimentRename(BaseModel):
    name: str


@router.patch("/experiments/{exp_id}/rename")
async def rename_experiment(
    exp_id: str,
    payload: ExperimentRename,
    current_user: Annotated[User, Depends(get_current_active_user)],
) -> dict:
    """重命名实验。任意状态（draft/active/closed）均可改，
    只动 name，不触碰 config/stimuli/status/access_token，故无安全风险。
    普通用户仅可改自己创建的实验。"""
    name = (payload.name or "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="实验名称不能为空")
    store = _store_get()
    exp = await store.get_experiment(exp_id)
    _check_exp_owner_or_admin(exp, current_user)
    updated = await store.update_experiment(exp_id, {"name": name})
    return updated


@router.delete("/experiments/{exp_id}")
async def delete_experiment(
    exp_id: str,
    current_user: Annotated[User, Depends(get_current_active_user)],
) -> dict:
    store = _store_get()
    exp = await store.get_experiment(exp_id)
    _check_exp_owner_or_admin(exp, current_user)
    await store.delete_experiment(exp_id)
    return {"message": "实验已删除", "experiment_id": exp_id}


@router.post("/experiments/{exp_id}/activate")
async def activate_experiment(
    exp_id: str,
    current_user: Annotated[User, Depends(get_current_active_user)],
) -> dict:
    """激活实验：draft→active，生成听音人访问 token。
    普通用户仅可激活自己创建的实验。"""
    store = _store_get()
    exp = await store.get_experiment(exp_id)
    _check_exp_owner_or_admin(exp, current_user)
    if exp.get("status") == "active":
        return exp
    if exp.get("status") == "closed":
        # 重新激活：生成新 token（旧链接失效）
        pass
    if not exp.get("stimuli"):
        raise HTTPException(status_code=400, detail="实验无刺激音频，无法激活")
    # 校验 stimuli 能否编排出至少一个试次，否则给出明确指引
    import random as _random
    probe = build_trials(exp, _random.Random("activate-probe"))
    if not probe:
        etype = exp.get("type", "mos")
        hint = {
            "mos": "MOS 类型只对「条件」角色音频逐个打分，请把被评音频的角色设为「条件」而非「参考」。",
            "mos_ref": "带参考 MOS 需要至少一个「参考」角色音频和一个「条件」角色音频（被评样本）。",
            "mushra": "MUSHRA 需要每组包含一个「参考」和至少一个「条件」（可用分组字段划分多组）。",
            "abx": "偏好比较需要至少两个「条件」音频：未指定配对的音频按配对策略两两组合（默认平衡正则，每样本比较 r 次；可选全量），「新建指定配对」逐对指定的组合直接生效（同一音频可出现在多个配对中）。",
            "detection": "异常检测对每个「条件」角色音频逐个判断有无异常（与 MOS 编排相同）。建议把 group 字段设为丢包率数值（如 0、0.5、1），并务必包含 0% 干净音频以测虚警率。",
        }.get(etype, "请检查刺激的角色与分组配置。")
        raise HTTPException(
            status_code=400,
            detail=f"当前刺激配置无法编排任何试次，无法激活。{hint}",
        )
    # 偏好比较：每个条件音频都必须能参与至少一个配对，否则会被漏掉
    # （如手动配对后未分组池只剩 1 个、或某指定配对只有 1 个成员）。
    if exp.get("type") == "abx":
        cond_ids = {s.get("stimulus_id") for s in (exp.get("stimuli") or []) if s.get("role") != "reference"}
        paired_ids = set()
        for t in probe:
            for c in t.get("conditions", []):
                paired_ids.add(c.get("stimulus_id"))
        lonely = cond_ids - paired_ids
        if lonely:
            labels = {s.get("stimulus_id"): s.get("label") or s.get("stimulus_id")
                      for s in (exp.get("stimuli") or [])}
            names = "、".join(labels.get(sid, sid) for sid in lonely)
            raise HTTPException(
                status_code=400,
                detail=f"以下音频无法配对，不会参与评测：{names}。请调整配对（解散孤立配对让其回到未分组池，或补选样本使每个配对至少 2 个）后再激活。",
            )
    # MUSHRA：按需自动加入隐藏参考（用参考音频副本，role=hidden_reference）
    # 隐藏参考与真参考同组，听音人应给它打接近满分，用于校验可靠性
    cfg = exp.get("config") or {}
    if exp.get("type") == "mushra" and cfg.get("auto_hidden_reference", True):
        stimuli = list(exp.get("stimuli") or [])
        has_hidden = any(s.get("role") == "hidden_reference" for s in stimuli)
        if not has_hidden:
            ref = next((s for s in stimuli if s.get("role") == "reference"), None)
            if ref:
                # 去重 stimulus_id
                existing_ids = {s.get("stimulus_id") for s in stimuli}
                hid_id = "hidden_ref"
                i = 1
                while hid_id in existing_ids:
                    hid_id = f"hidden_ref_{i}"; i += 1
                stimuli.append({
                    "stimulus_id": hid_id,
                    "label": ref.get("label", "参考") + "(隐藏)",
                    "role": "hidden_reference",
                    "group": ref.get("group"),
                    "audio_path": ref.get("audio_path"),
                })
                await store.update_experiment(exp_id, {"stimuli": stimuli})
                exp = await store.get_experiment(exp_id)  # 刷新
    token = secrets.token_urlsafe(16)
    updated = await store.set_access_token(exp_id, token)
    # 带参考 MOS：激活后后台预计算音频特征（不阻塞激活，进度可经 compare-status 查询）
    if exp.get("type") == "mos_ref":
        try:
            from app.core.compare_precompute import get_precompute_manager
            cs = await get_precompute_manager().kickoff(exp_id, store)
            updated = dict(updated)
            updated["compare_status"] = cs
        except Exception as e:
            # 预计算失败不影响激活；评测时降级现场算兜底
            import logging
            logging.getLogger(__name__).warning(f"激活后预计算启动失败 {exp_id}: {e}", exc_info=True)
    return updated


@router.post("/experiments/{exp_id}/close")
async def close_experiment(
    exp_id: str,
    current_user: Annotated[User, Depends(get_current_active_user)],
) -> dict:
    """关闭实验：不再接受新作答。普通用户仅可关闭自己创建的实验。"""
    store = _store_get()
    exp = await store.get_experiment(exp_id)
    _check_exp_owner_or_admin(exp, current_user)
    updated = await store.set_status(exp_id, "closed")
    return updated


@router.post("/experiments/{exp_id}/stimuli")
async def upload_stimuli(
    exp_id: str,
    current_user: Annotated[User, Depends(get_current_active_user)],
    files: List[UploadFile] = File(...),
) -> dict:
    """为实验上传刺激音频文件。普通用户仅可往自己创建的实验上传。"""
    store = _store_get()
    exp = await store.get_experiment(exp_id)
    _check_exp_owner_or_admin(exp, current_user)
    if exp.get("status") != "draft":
        raise HTTPException(status_code=400, detail="仅草稿态实验可上传刺激")
    saved = []
    for f in files:
        fname = f.filename or "audio.wav"
        ext = Path(fname).suffix.lower()
        if ext not in SUPPORTED_AUDIO_EXT:
            continue
        content = await f.read()
        path = await store.save_stimulus_file(exp_id, fname, content)
        saved.append(path.name)
        logger.info(f"[主观评测] 上传刺激 {fname} -> {path.name} (实验 {exp_id})")
    return {"saved": saved, "count": len(saved)}


# ════════════════════════════════════════════════════════
#  2. 听音作答（需内网账号登录，凭登录 JWT）
# ════════════════════════════════════════════════════════
def _attach_audio_urls(trials: List[dict], exp_id: str, token: str) -> List[dict]:
    """给 trials 内的 reference/conditions 注入 audio_url（凭 token）。"""
    out = []
    for t in trials:
        t2 = dict(t)

        def with_url(v):
            v2 = dict(v)
            v2["audio_url"] = _audio_url(exp_id, v2.get("audio_path", ""), token)
            return v2
        t2["reference"] = with_url(t["reference"]) if t.get("reference") else None
        t2["conditions"] = [with_url(c) for c in t.get("conditions", [])]
        out.append(t2)
    return out


async def _collect_compare_features(exp: dict, trials: List[dict], store) -> Dict[str, dict]:
    """mos_ref 实验专用：从 trials 收集所有被评样本的 stimulus_id，
    一次性批量读盘上预计算特征，返回 {stimulus_id: data}。
    非 mos_ref 或无预计算结果返回空 dict。前端缓存后切换样本零网络。"""
    if exp.get("type") != "mos_ref":
        return {}
    cfg = exp.get("config") or {}
    if cfg.get("show_compare") is False:
        return {}
    feature = cfg.get("compare_feature", "mfcc")
    sids = []
    for t in trials:
        for c in t.get("conditions", []) or []:
            sid = c.get("stimulus_id")
            if sid:
                sids.append(sid)
    if not sids:
        return {}
    batch = await store.get_compare_results_batch(exp.get("experiment_id", ""), sids)
    # 仅保留 feature 匹配且可用的结果，避免前端拿到过期数据
    return {
        sid: data for sid, data in batch.items()
        if data.get("feature") == feature and data.get("available")
    }


@router.get("/listen/{exp_id}")
async def get_listen_info(
    exp_id: str,
    auth: Annotated[ListenAuth, Depends(ListenAuth.dependency)],
) -> dict:
    """听音人获取实验信息：类型、配置、刺激列表（含音频URL）。
    需内网账号登录；音频URL用登录JWT拼接（供 wavesurfer 加载）。"""
    store = _store_get()
    exp = await store.get_experiment(exp_id)
    if not exp:
        raise HTTPException(status_code=404, detail="实验不存在")
    if exp.get("status") != "active":
        raise HTTPException(status_code=400, detail="实验未激活或已关闭")
    jwt = auth.token

    stimuli_view = []
    for s in exp.get("stimuli", []):
        audio_name = s.get("audio_path") or s.get("filename") or ""
        stimuli_view.append({
            "stimulus_id": s.get("stimulus_id"),
            "label": s.get("label"),
            "role": s.get("role", "condition"),
            "group": s.get("group"),
            "audio_url": _audio_url(exp_id, audio_name, jwt),
        })
    return {
        "experiment_id": exp_id,
        "name": exp.get("name"),
        "type": exp.get("type"),
        "config": exp.get("config", {}),
        "stimuli": stimuli_view,
    }


class SessionStart(BaseModel):
    listener_id: Optional[str] = None


@router.post("/listen/{exp_id}/start")
async def start_session(
    exp_id: str,
    request: Request,
    payload: SessionStart,
    auth: Annotated[ListenAuth, Depends(ListenAuth.dependency)],
) -> dict:
    """听音人开始会话：返回 session_id 与固化的 trials 序列（含音频URL）。
    需内网账号登录；听音人标识用登录用户名，原始IP记录备查。"""
    store = _store_get()
    exp = await store.get_experiment(exp_id)
    if not exp:
        raise HTTPException(status_code=404, detail="实验不存在")
    if exp.get("status") != "active":
        raise HTTPException(status_code=400, detail="实验未激活或已关闭")
    ip = _client_ip(request)
    # listener_id 强制用登录用户名（忽略前端传入），保证作答归属到真人
    session = await store.create_session(exp_id, auth.user.username, ip)
    if not session:
        raise HTTPException(status_code=400, detail="会话创建失败")
    trials = _attach_audio_urls(session.get("trials", []), exp_id, auth.token)
    return {
        "session_id": session["session_id"],
        "listener_id": session["listener_id"],
        "status": session.get("status"),
        "trials": trials,
        "current_trial": session.get("current_trial", 0),
        "answered_trial_indexes": sorted({
            a.get("trial_index") for a in session.get("answers", [])
            if a.get("trial_index") is not None
        }),
        "answers": session.get("answers", []),
        "compare_features": await _collect_compare_features(exp, trials, store),
    }


class AnswerItem(BaseModel):
    trial_index: Optional[int] = None
    stimulus_id: str
    score: Optional[float] = None
    choice: Optional[str] = None
    dimensions: Optional[dict] = None
    response_time_ms: Optional[int] = None
    comment: Optional[str] = None
    # correct_choice 已移除（2026-11-21 评审修复 P1-13）：正解属服务端
    # trial 编排数据，客户端提交的正解不可信（可刷 ABX 正确率）。


class AnswerSubmit(BaseModel):
    session_id: str
    trial_index: Optional[int] = None
    stimulus_id: str
    score: Optional[float] = None
    choice: Optional[str] = None
    dimensions: Optional[dict] = None
    response_time_ms: Optional[int] = None
    comment: Optional[str] = None
    # 2026-11-21 评审修复（P1-13）：correct_choice 曾是客户端可提交字段，
    # 听音人可自行填报正解刷 ABX 正确率。现禁止客户端提交，正解一律以
    # 服务端 trial 编排数据为准。


@router.post("/listen/{exp_id}/answer")
async def submit_answer(
    exp_id: str,
    payload: AnswerSubmit,
    auth: Annotated[ListenAuth, Depends(ListenAuth.dependency)],
) -> dict:
    """提交单条作答（幂等：同 trial+stimulus 重复提交则覆盖）。需内网账号登录。"""
    store = _store_get()
    exp = await store.get_experiment(exp_id)
    if not exp:
        raise HTTPException(status_code=404, detail="实验不存在")
    if exp.get("status") != "active":
        raise HTTPException(status_code=400, detail="实验未激活或已关闭")
    # 先校验会话归属，防止用他人 sessionId 越权写入
    _check_session_owner(await store.get_session(exp_id, payload.session_id), auth.user)
    session = await store.append_answer(exp_id, payload.session_id, payload.model_dump(exclude_none=True))
    if not session:
        raise HTTPException(status_code=404, detail="会话不存在")
    return {"message": "已记录", "answer_count": len(session.get("answers", []))}


class BatchSubmit(BaseModel):
    session_id: str
    answers: List[AnswerItem]


@router.post("/listen/{exp_id}/answer/batch")
async def submit_answers_batch(
    exp_id: str,
    payload: BatchSubmit,
    auth: Annotated[ListenAuth, Depends(ListenAuth.dependency)],
) -> dict:
    """批量提交作答（一次写入，幂等覆盖）。MUSHRA/Custom 一屏多条件时使用。需内网账号登录。"""
    store = _store_get()
    exp = await store.get_experiment(exp_id)
    if not exp:
        raise HTTPException(status_code=404, detail="实验不存在")
    if exp.get("status") != "active":
        raise HTTPException(status_code=400, detail="实验未激活或已关闭")
    items = [a.model_dump(exclude_none=True) for a in payload.answers]
    # 先校验会话归属，防止用他人 sessionId 越权批量写入
    _check_session_owner(await store.get_session(exp_id, payload.session_id), auth.user)
    session = await store.append_answers_batch(exp_id, payload.session_id, items)
    if not session:
        raise HTTPException(status_code=404, detail="会话不存在")
    return {"message": "已记录", "answer_count": len(session.get("answers", []))}


class ProgressUpdate(BaseModel):
    session_id: str
    current_trial: int


@router.post("/listen/{exp_id}/progress")
async def update_progress(
    exp_id: str,
    payload: ProgressUpdate,
    auth: Annotated[ListenAuth, Depends(ListenAuth.dependency)],
) -> dict:
    """记录当前试次位置（断点续传用）。需内网账号登录。"""
    store = _store_get()
    exp = await store.get_experiment(exp_id)
    if not exp:
        raise HTTPException(status_code=404, detail="实验不存在")
    # 先校验会话归属，防止用他人 sessionId 越权改写进度
    _check_session_owner(await store.get_session(exp_id, payload.session_id), auth.user)
    session = await store.set_current_trial(exp_id, payload.session_id, payload.current_trial)
    if not session:
        raise HTTPException(status_code=404, detail="会话不存在")
    return {"message": "已记录", "current_trial": payload.current_trial}


@router.get("/listen/{exp_id}/resume")
async def resume_session(
    exp_id: str,
    auth: Annotated[ListenAuth, Depends(ListenAuth.dependency)],
    session_id: str = Query(...),
) -> dict:
    """恢复会话：返回 trials 序列、当前试次与已答索引（刷新/续答用）。需内网账号登录。"""
    store = _store_get()
    exp = await store.get_experiment(exp_id)
    if not exp:
        raise HTTPException(status_code=404, detail="实验不存在")
    if exp.get("status") not in ("active", "closed"):
        raise HTTPException(status_code=400, detail="实验未激活或已关闭")
    session = await store.get_session(exp_id, session_id)
    # 校验会话归属：历史 ip: 会话或他人会话一律拒绝，前端 catch 后回退新建用户名会话
    _check_session_owner(session, auth.user)
    trials = _attach_audio_urls(session.get("trials", []), exp_id, auth.token)
    return {
        "session_id": session["session_id"],
        "listener_id": session["listener_id"],
        "status": session.get("status"),
        "trials": trials,
        "current_trial": session.get("current_trial", 0),
        "answered_trial_indexes": sorted({
            a.get("trial_index") for a in session.get("answers", [])
            if a.get("trial_index") is not None
        }),
        "answers": session.get("answers", []),
        "compare_features": await _collect_compare_features(exp, trials, store),
    }


class SessionFinish(BaseModel):
    session_id: str


@router.post("/listen/{exp_id}/finish")
async def finish_session(
    exp_id: str,
    payload: SessionFinish,
    auth: Annotated[ListenAuth, Depends(ListenAuth.dependency)],
) -> dict:
    """完成听音会话。需内网账号登录。"""
    store = _store_get()
    exp = await store.get_experiment(exp_id)
    if not exp:
        raise HTTPException(status_code=404, detail="实验不存在")
    # 先校验会话归属，防止用他人 sessionId 越权完成
    _check_session_owner(await store.get_session(exp_id, payload.session_id), auth.user)
    session = await store.finish_session(exp_id, payload.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="会话不存在")
    return {"message": "会话已完成", "session_id": payload.session_id}


@router.post("/listen/{exp_id}/reopen")
async def reopen_session(
    exp_id: str,
    payload: SessionFinish,
    auth: Annotated[ListenAuth, Depends(ListenAuth.dependency)],
) -> dict:
    """重新打开已完成的会话，供听音人回改打分。需内网账号登录。"""
    store = _store_get()
    exp = await store.get_experiment(exp_id)
    if not exp:
        raise HTTPException(status_code=404, detail="实验不存在")
    # 先校验会话归属，防止用他人 sessionId 越权重开
    _check_session_owner(await store.get_session(exp_id, payload.session_id), auth.user)
    session = await store.reopen_session(exp_id, payload.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="会话不存在")
    return {"message": "会话已重新打开", "session_id": payload.session_id}


# ════════════════════════════════════════════════════════
#  3. 音频服务（凭短时效音频令牌，经 ?token= 透传）
# ════════════════════════════════════════════════════════
@router.get("/audio/{exp_id}/{filename:path}")
async def get_stimulus_audio(
    exp_id: str,
    filename: str,
    current_user: Annotated[User, Depends(require_audio_token)],
):
    """获取刺激音频流。需内网账号登录——wavesurfer/<audio> 无法设请求头，
    故经 ?token=<音频令牌> 透传，由 require_audio_token 校验（短时效 scope=audio）。"""
    store = _store_get()
    exp = await store.get_experiment(exp_id)
    if not exp:
        raise HTTPException(status_code=404, detail="实验不存在")
    path = store.stimulus_path(exp_id, filename)
    if not path.exists():
        raise HTTPException(status_code=404, detail="音频文件不存在")
    ext = path.suffix.lower()
    media_map = {
        '.wav': 'audio/wav', '.mp3': 'audio/mpeg', '.flac': 'audio/flac',
        '.ogg': 'audio/ogg', '.m4a': 'audio/mp4',
    }
    return FileResponse(
        path, media_type=media_map.get(ext, 'audio/wav'),
        filename=filename,
        headers={"Accept-Ranges": "bytes"},
    )


# ════════════════════════════════════════════════════════
#  3.5 音频特征对比（凭短时效音频令牌，带参考 MOS 用）
# ════════════════════════════════════════════════════════
@router.get("/compare/{exp_id}/{stimulus_id}")
async def compare_features(
    exp_id: str,
    stimulus_id: str,
    current_user: Annotated[User, Depends(get_current_user_optional)],
) -> dict:
    """返回样本 vs 参考的音频特征对比 JSON（供 mos_ref 对比面板渲染）。
    需内网账号登录（前端经 Authorization 头携带登录 JWT，不涉及 URL 泄露）。
    特征后端由实验 config.compare_feature 决定（mfcc/ssl，默认 mfcc）。
    优先返回激活时预计算并落盘的结果（秒回）；缺失或不匹配则现场算（降级保底）。"""
    from app.core.audio_compare import (
        compute_comparison, resolve_reference, _find_stimulus_path,
    )
    store = _store_get()
    exp = await store.get_experiment(exp_id)
    if not exp:
        raise HTTPException(status_code=404, detail="实验不存在")
    if exp.get("status") != "active":
        raise HTTPException(status_code=400, detail="实验未激活或已关闭")

    cfg = exp.get("config") or {}
    feature = cfg.get("compare_feature", "mfcc")

    # 1) 优先读盘上预计算结果（feature 须匹配当前 config）
    cached = await store.get_compare_result(exp_id, stimulus_id)
    if cached and cached.get("feature") == feature and cached.get("available"):
        return cached

    # 2) 降级：现场算并回写盘（后续可复用）
    test_path = _find_stimulus_path(exp, store, exp_id, stimulus_id)
    if not test_path:
        raise HTTPException(status_code=404, detail="样本音频不存在")
    ref_path = resolve_reference(exp, store, exp_id)

    loop = asyncio.get_running_loop()
    result = await loop.run_in_executor(
        None, compute_comparison, test_path, ref_path, feature,
    )
    # 回写盘供后续复用（不阻塞返回；失败忽略）
    try:
        await store.save_compare_result(exp_id, stimulus_id, result)
    except Exception:
        pass
    return result


@router.get("/experiments/{exp_id}/compare-status")
async def compare_status(
    exp_id: str,
    current_user: Annotated[User, Depends(get_current_active_user)],
) -> dict:
    """查询 mos_ref 实验的音频特征预计算进度。
    普通用户仅可查自己创建的实验。"""
    from app.core.compare_precompute import get_precompute_manager
    store = _store_get()
    exp = await store.get_experiment(exp_id)
    _check_exp_owner_or_admin(exp, current_user)
    return get_precompute_manager().status(exp_id)


# ════════════════════════════════════════════════════════
#  4. 结果分析（admin）
# ════════════════════════════════════════════════════════
@router.get("/experiments/{exp_id}/results")
async def get_results(
    exp_id: str,
    current_user: Annotated[User, Depends(get_current_active_user)],
) -> dict:
    """获取实验汇总结果统计。普通用户仅可查自己创建的实验。"""
    store = _store_get()
    exp = await store.get_experiment(exp_id)
    _check_exp_owner_or_admin(exp, current_user)
    res = await store.compute_results(exp_id)
    if not res:
        raise HTTPException(status_code=404, detail="实验不存在")
    return res


@router.get("/experiments/{exp_id}/results/detail")
async def get_results_detail(
    exp_id: str,
    current_user: Annotated[User, Depends(get_current_active_user)],
    only_completed: bool = Query(True),
) -> dict:
    """获取逐条作答明细（默认仅已完成会话，与汇总口径一致）。
    普通用户仅可查自己创建的实验。"""
    store = _store_get()
    exp = await store.get_experiment(exp_id)
    _check_exp_owner_or_admin(exp, current_user)
    det = await store.get_detail(exp_id, only_completed=only_completed)
    if not det:
        raise HTTPException(status_code=404, detail="实验不存在")
    return det


@router.get("/experiments/{exp_id}/results/export")
async def export_results(
    exp_id: str,
    current_user: Annotated[User, Depends(get_current_active_user)],
):
    """导出完整测评报表为 PDF。普通用户仅可导出自己创建的实验。

    报表含封面概览 + 统计图表（matplotlib 渲染）+ 汇总表格 + 逐条明细，
    按实验类型自动取舍得分型/偏好型内容。PDF 由 weasyprint 从 HTML 生成。
    """
    store = _store_get()
    exp = await store.get_experiment(exp_id)
    _check_exp_owner_or_admin(exp, current_user)
    summary = await store.compute_results(exp_id)
    det = await store.get_detail(exp_id, only_completed=True)
    rows = (det or {}).get("rows", [])
    if not summary or not rows:
        raise HTTPException(status_code=400, detail="暂无作答数据可导出")

    try:
        pdf_bytes = await asyncio.to_thread(build_report_pdf, exp, summary, rows)
    except Exception as e:
        logger.exception(f"[subjective] 生成 PDF 报表失败 {exp_id}: {e}")
        raise HTTPException(status_code=500, detail=f"生成报表失败: {e}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"主观评测报表_{exp_id[:8]}_{stamp}.pdf"
    # 写盘留档（便于追溯），失败不阻断返回
    try:
        out_dir = Path(settings.paths.result_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / filename).write_bytes(pdf_bytes)
    except Exception as e:
        logger.warning(f"[subjective] 报表留档失败 {exp_id}: {e}")

    # RFC 5987：filename* 需 percent-encoding；同时给一个 ASCII fallback filename
    from urllib.parse import quote
    ascii_name = f"subjective_report_{exp_id[:8]}_{stamp}.pdf"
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
