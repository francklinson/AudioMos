"""
安全认证模块
提供JWT Token生成和验证功能
"""
from datetime import datetime, timedelta
from typing import Optional, Union
from jose import JWTError, jwt
from pydantic import BaseModel

from .config import settings
from .logging_config import logger

# 内存 CAS 用户表容量上限，防止长期运行无界增长（生产环境建议改持久化存储）
MAX_CAS_USERS = 1000


class Token(BaseModel):
    """Token模型"""
    access_token: str
    token_type: str = "bearer"


class TokenData(BaseModel):
    """Token数据模型"""
    username: Optional[str] = None


class User(BaseModel):
    """用户模型"""
    username: str
    is_active: bool = True
    email: Optional[str] = None
    display_name: Optional[str] = None
    is_admin: bool = False


class UserInDB(User):
    """数据库用户模型"""
    hashed_password: str


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """
    验证密码
    使用简单的字符串比较(生产环境应使用bcrypt)
    
    Args:
        plain_password: 明文密码
        hashed_password: 哈希密码
        
    Returns:
        是否验证通过
    """
    # 简化版本：直接比较或前缀匹配
    if hashed_password.startswith("plain:"):
        return hashed_password[6:] == plain_password
    return hashed_password == plain_password


def get_password_hash(password: str) -> str:
    """
    获取密码哈希
    简化版本：添加前缀标识
    
    Args:
        password: 明文密码
        
    Returns:
        带前缀的密码
    """
    return f"plain:{password}"


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """
    创建JWT访问令牌
    
    Args:
        data: 要编码的数据
        expires_delta: 过期时间增量
        
    Returns:
        JWT令牌字符串
    """
    to_encode = data.copy()
    
    if expires_delta:
        expire = datetime.utcnow() + expires_delta
    else:
        expire = datetime.utcnow() + timedelta(
            minutes=settings.auth.access_token_expire_minutes
        )
    
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(
        to_encode, 
        settings.auth.secret_key, 
        algorithm="HS256"
    )
    return encoded_jwt


def decode_token(token: str) -> Optional[dict]:
    """
    解码JWT令牌，返回完整 payload（含 sub/email/name/is_admin 等 claim）。

    Args:
        token: JWT令牌字符串

    Returns:
        payload dict，验证失败返回 None
    """
    try:
        return jwt.decode(
            token,
            settings.auth.secret_key,
            algorithms=["HS256"]
        )
    except JWTError:
        return None


# 简单的内存用户存储(生产环境应使用数据库)
# CAS 启用后，验证成功的用户动态写入此 dict（带 email/is_admin）；
# 降级 admin（CAS 故障时 cas_enabled=False）始终保留。
# 使用延迟加载，避免在导入时settings未加载完成
_users_db = None

def get_users_db():
    global _users_db
    if _users_db is None:
        _users_db = {
            settings.auth.admin_username: {
                "username": settings.auth.admin_username,
                "hashed_password": get_password_hash(settings.auth.admin_password),
                "is_active": True,
                "email": None,
                "display_name": settings.auth.admin_username,
                "is_admin": True,  # 降级本地 admin 恒为管理员
            }
        }
    return _users_db


def register_cas_user(username: str, email: Optional[str], display_name: Optional[str]) -> dict:
    """CAS 验证成功后把用户动态写入内存用户表（幂等）。
    is_admin 由邮箱是否在白名单内决定。返回该用户 dict。"""
    db = get_users_db()
    # 复用已注册用户，避免重复写入；设容量上限防止内存用户表无界增长
    if username in db:
        return db[username]
    if len(db) >= MAX_CAS_USERS:
        logger.warning(f"内存用户表已满（{MAX_CAS_USERS}），拒绝注册新用户 {username}")
        return {"username": username, "is_active": True, "email": email,
                "display_name": display_name or username, "is_admin": False}
    admin_set = settings.admin_email_set
    is_admin = bool(email) and email.strip().lower() in admin_set
    user_dict = {
        "username": username,
        "hashed_password": "",  # CAS 用户不走本地密码校验
        "is_active": True,
        "email": email,
        "display_name": display_name or username,
        "is_admin": is_admin,
    }
    db[username] = user_dict
    return user_dict


def get_user(username: str) -> Optional[UserInDB]:
    """
    获取用户信息
    
    Args:
        username: 用户名
        
    Returns:
        UserInDB对象,如果不存在返回None
    """
    db = get_users_db()
    if username in db:
        user_dict = db[username]
        return UserInDB(**user_dict)
    return None


def authenticate_user(username: str, password: str) -> Optional[UserInDB]:
    """
    验证用户

    Args:
        username: 用户名
        password: 密码

    Returns:
        UserInDB对象,如果验证失败返回None
    """
    user = get_user(username)
    if not user:
        return None
    if not verify_password(password, user.hashed_password):
        return None
    return user


def verify_cas_password(username: str, password: str) -> Optional[dict]:
    """
    代理验密码：拿到用户名密码后代理 POST 到正式 CAS /login。
    CAS 对错误账号返回 401，正确账号返回 200 并下发 TGC（Ticket Granting Cookie）。
    据此判定密码对错，不走 serviceValidate 验票、不做 CAS 系统注册。

    成功判据：响应含 TGC cookie（仅状态码不够——空密码也返回 200 但无 TGC）。
    成功返回 {"username", "email", "display_name"}；失败/异常返回 None。
    超时/网络异常返回 None 并记录 warning（不抛断服务，降级为登录失败）。
    """
    import re
    import httpx

    cas_url = settings.auth.cas_server_url.rstrip("/")
    timeout = httpx.Timeout(10.0, connect=8.0)
    try:
        with httpx.Client(timeout=timeout, follow_redirects=False) as client:
            # 1) GET /login 取 execution token
            resp = client.get(f"{cas_url}/login")
            if resp.status_code != 200:
                logger.warning(f"[CAS] GET /login 异常状态 {resp.status_code}")
                return None
            m = re.search(r'name="execution"\s+value="([^"]+)"', resp.text)
            if not m:
                logger.warning("[CAS] 登录页未找到 execution token")
                return None
            execution = m.group(1)

            # 2) POST /login 提交账号密码
            # CAS 要求 username 为完整邮箱（zhouchenghao@tp-link.com.cn），
            # 仅邮箱前缀会被判 401。前端输入前缀时此处自动补全域名（域名取自配置）。
            cas_user = username if "@" in username else f"{username}@{settings.auth.cas_domain}"
            resp = client.post(
                f"{cas_url}/login",
                data={
                    "username": cas_user,
                    "password": password,
                    "execution": execution,
                    "_eventId": "submit",
                },
            )
            # 成功判据：响应头 set-cookie 含 TGC（Ticket Granting Cookie）
            # 401 = 密码/账号错；200 无 TGC = 也视为失败（如空密码）
            set_cookie = resp.headers.get("set-cookie", "")
            has_tgc = "TGC=" in set_cookie
            if not has_tgc:
                logger.info(f"[CAS] 登录失败 user={cas_user} status={resp.status_code}")
                return None

            logger.info(f"[CAS] 登录成功 user={cas_user} status={resp.status_code}")

            # username 统一用邮箱前缀（去域名）作为系统内唯一标识，
            # email 用完整邮箱（管理员白名单按完整邮箱匹配）。
            uid = cas_user.split("@")[0]
            return {
                "username": uid,
                "email": cas_user,
                "display_name": uid,
            }
    except (httpx.TimeoutException, httpx.ConnectError, httpx.HTTPError) as e:
        logger.warning(f"[CAS] 验证网络异常 username={username}: {e}")
        return None
    except Exception as e:
        # 非预期错误（编程缺陷等）记录 error 并抛出，避免把真实故障伪装成『密码错误』
        logger.error(f"[CAS] 验证出现非预期错误 username={username}", exc_info=True)
        raise
