"""
认证API路由
提供登录和Token管理接口
"""
from datetime import timedelta
from typing import Annotated, Optional

from fastapi import APIRouter, Depends, HTTPException, status, Query
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm

from app.core.security import (
    Token, authenticate_user, create_access_token,
    decode_token, get_users_db, register_cas_user,
    verify_cas_password, User,
)
from app.core.config import settings
from app.core.logging_config import logger


router = APIRouter(prefix="/auth", tags=["认证"])

# OAuth2 scheme — 严格模式用于受保护 API
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/login")
# OAuth2 scheme — 宽松模式，允许通过 ?token= 查询参数认证（用于 <audio> 标签等无法设头的场景）
oauth2_scheme_optional = OAuth2PasswordBearer(tokenUrl="/api/auth/login", auto_error=False)


def _user_from_payload(payload: dict) -> Optional[User]:
    """从 JWT payload 重建 User。
    优先取 claim（email/name/is_admin）；缺失则回退查内存用户表（兼容旧 token / 重启场景）。
    取不到用户返回 None（调用方抛 401）。"""
    username = payload.get("sub")
    if not username:
        return None
    email = payload.get("email")
    display_name = payload.get("name")
    is_admin = payload.get("is_admin")

    # claim 缺失 is_admin 时回退到内存表（旧 token 兼容）
    if is_admin is None or email is None:
        users_db = get_users_db()
        user_dict = users_db.get(username)
        if user_dict:
            if email is None:
                email = user_dict.get("email")
            if display_name is None:
                display_name = user_dict.get("display_name")
            if is_admin is None:
                is_admin = user_dict.get("is_admin", False)
        else:
            # 既无 claim 又无内存记录：用 claim 兜底（CAS 用户重启后旧 token）
            is_admin = bool(is_admin)

    return User(
        username=username,
        is_active=payload.get("is_active", True),
        email=email,
        display_name=display_name,
        is_admin=bool(is_admin),
    )


async def get_current_user(token: Annotated[str, Depends(oauth2_scheme)]) -> User:
    """
    获取当前用户
    
    Args:
        token: JWT令牌
        
    Returns:
        User对象
        
    Raises:
        HTTPException: 如果验证失败
    """
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="无法验证凭据",
        headers={"WWW-Authenticate": "Bearer"},
    )

    payload = decode_token(token)
    if payload is None:
        raise credentials_exception

    user = _user_from_payload(payload)
    if user is None:
        raise credentials_exception

    return user


async def get_current_active_user(
    current_user: Annotated[User, Depends(get_current_user)]
) -> User:
    """
    获取当前活跃用户
    
    Args:
        current_user: 当前用户
        
    Returns:
        User对象
        
    Raises:
        HTTPException: 如果用户未激活
    """
    if not current_user.is_active:
        raise HTTPException(status_code=400, detail="用户未激活")
    return current_user


async def get_current_user_optional(
    token_header: str = Depends(oauth2_scheme_optional),
    token_query: str = Query(None, alias="token"),
) -> User:
    """
    灵活获取当前用户 — 支持 Authorization Header 和 ?token= 查询参数

    HTML5 <audio> 标签无法设置请求头，通过 ?token= 传入令牌。
    """
    token = token_header or token_query
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="无法验证凭据",
            headers={"WWW-Authenticate": "Bearer"},
        )

    payload = decode_token(token)
    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="无法验证凭据",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user = _user_from_payload(payload)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="无法验证凭据",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not user.is_active:
        raise HTTPException(status_code=400, detail="用户未激活")

    return user


async def require_admin(
    current_user: Annotated[User, Depends(get_current_active_user)]
) -> User:
    """管理员权限守卫：仅 is_admin=True 的用户可访问写操作/危险操作。"""
    if not current_user.is_admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="需要管理员权限",
        )
    return current_user


class ListenAuth:
    """听音作答鉴权：强制内网账号登录，并为音频/特征端点签发短时效受限令牌。

    业务端点（/listen/* 的 start/answer/finish 等）用严格模式的 get_current_user
    保证必须登录；音频/特征端点供 wavesurfer 直接加载，无法设请求头，需把令牌作为
    ?token= 嵌入 URL。为避免长效登录 JWT 经 URL（日志/Referer/历史记录）泄露，
    这里不回传完整 JWT，而是签发一个 30 秒过期、scope=audio 的受限令牌。"""

    def __init__(self, user: User, audio_token: str):
        self.user = user
        self.token = audio_token

    @classmethod
    async def dependency(
        cls,
        token_header: str = Depends(oauth2_scheme),
    ) -> "ListenAuth":
        payload = decode_token(token_header)
        if payload is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="无法验证凭据",
                headers={"WWW-Authenticate": "Bearer"},
            )
        user = _user_from_payload(payload)
        if user is None or not user.is_active:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="无法验证凭据",
                headers={"WWW-Authenticate": "Bearer"},
            )
        # 签发短时效、受限作用域令牌（仅可用于音频/特征端点），替代透传完整 JWT
        audio_token = create_access_token(
            data={"sub": user.username, "scope": "audio"},
            expires_delta=timedelta(seconds=settings.auth.audio_token_ttl),
        )
        return cls(user=user, audio_token=audio_token)


async def require_audio_token(
    token_header: str = Depends(oauth2_scheme_optional),
    token_query: str = Query(None, alias="token"),
) -> User:
    """音频/特征端点鉴权：仅接受 scope=audio 的短时效令牌。

    wavesurfer/<audio> 无法设请求头，经 ?token= 透传；该令牌由 ListenAuth 签发，
    30 秒过期且不含管理权限 claim，泄露后重放窗口与危害面均远小于登录 JWT。"""
    token = token_header or token_query
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="无法验证凭据",
            headers={"WWW-Authenticate": "Bearer"},
        )
    payload = decode_token(token)
    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="无法验证凭据",
            headers={"WWW-Authenticate": "Bearer"},
        )
    # 必须是音频作用域令牌，拒绝普通登录 JWT 直接复用
    if payload.get("scope") != "audio":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="凭据作用域不匹配",
            headers={"WWW-Authenticate": "Bearer"},
        )
    user = _user_from_payload(payload)
    if user is None or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="无法验证凭据",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


@router.get("/config")
async def get_auth_config() -> dict:
    """返回认证配置（免认证）。前端据此决定展示 CAS 登录页还是本地登录页。"""
    return {"cas_enabled": settings.auth.cas_enabled}


@router.post("/login", response_model=Token)
async def login(
    form_data: Annotated[OAuth2PasswordRequestForm, Depends()]
) -> Token:
    """
    用户登录
    
    Args:
        form_data: 登录表单数据(username, password)
        
    Returns:
        Token对象
        
    Raises:
        HTTPException: 如果认证失败
    """
    username = form_data.username
    password = form_data.password

    # CAS 启用 → 代理验密码；否则走本地降级 admin 登录
    if settings.auth.cas_enabled:
        cas_info = verify_cas_password(username, password)
        if not cas_info:
            logger.warning(f"登录失败(CAS): {username}")
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="用户名或密码错误",
                headers={"WWW-Authenticate": "Bearer"},
            )
        user_dict = register_cas_user(
            cas_info["username"], cas_info.get("email"), cas_info.get("display_name")
        )
        sub = user_dict["username"]
        token_data = {
            "sub": sub,
            "email": user_dict.get("email"),
            "name": user_dict.get("display_name"),
            "is_admin": user_dict.get("is_admin", False),
        }
        logger.info(f"用户登录成功(CAS): {sub} admin={token_data['is_admin']}")
    else:
        user = authenticate_user(username, password)
        if not user:
            logger.warning(f"登录失败(本地): {username}")
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="用户名或密码错误",
                headers={"WWW-Authenticate": "Bearer"},
            )
        sub = user.username
        token_data = {"sub": sub}

    access_token_expires = timedelta(minutes=settings.auth.access_token_expire_minutes)
    access_token = create_access_token(
        data=token_data, expires_delta=access_token_expires
    )

    return Token(access_token=access_token)


@router.get("/me", response_model=User)
async def get_user_me(
    current_user: Annotated[User, Depends(get_current_active_user)]
) -> User:
    """
    获取当前用户信息
    
    Args:
        current_user: 当前用户
        
    Returns:
        User对象
    """
    return current_user


@router.post("/logout")
async def logout(
    current_user: Annotated[User, Depends(get_current_active_user)]
) -> dict:
    """
    用户登出
    
    Args:
        current_user: 当前用户
        
    Returns:
        登出消息
    """
    logger.info(f"用户登出: {current_user.username}")
    return {"message": "登出成功"}


@router.get("/audio-token")
async def issue_audio_token(
    current_user: Annotated[User, Depends(get_current_active_user)]
) -> dict:
    """签发短时效、受限作用域的音频令牌（scope=audio，30 秒过期）。

    MOS 结果页等无法走 ListenAuth 的场景，前端先用登录 JWT 调本接口换取音频令牌，
    再以 ?token= 嵌入音频 URL。该令牌不含管理权限 claim、有效期极短，即使经
    URL（日志/Referer/历史记录）泄露，重放窗口与危害面均远小于登录 JWT。"""
    ttl = settings.auth.audio_token_ttl
    token = create_access_token(
        data={"sub": current_user.username, "scope": "audio"},
        expires_delta=timedelta(seconds=ttl),
    )
    return {"token": token, "expires_in": ttl}
