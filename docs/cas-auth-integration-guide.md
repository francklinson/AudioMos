# TP-LINK CAS 代理验密码接入指南

> 本文档基于 voice_mos 项目 2026-08-21 的实际接入经验整理，供其他需要内网账号登录的内部系统参考复用。
>
> 适用场景：服务部署在 TP-LINK 内网，需用公司 CAS 账号（`tplogin.tp-link.com.cn`）统一登录鉴权，但不具备 CAS 系统注册权限、无法走标准 serviceValidate 验票流程的项目。

---

## 1. 方案选型：为什么是「代理验密码」而非标准 CAS

标准 CAS 接入要求：在 CAS 服务端注册本系统为合法 service，登录后用 `serviceValidate` 校验 ticket。这需要 CAS 管理员配合注册，多数内部小工具拿不到这个权限。

**代理验密码**绕开了这个限制：本系统拿到用户名密码后，**自己模拟浏览器向 CAS `/login` 提交一次**，依据 CAS 的响应判定密码对错，对则签发**本系统自有的 JWT**。全程无需 CAS 注册、无需验票。

| 对比项 | 标准 CAS | 代理验密码（本方案） |
|---|---|---|
| CAS 系统注册 | 需要 | 不需要 |
| 验票流程 | serviceValidate | 无，模拟 POST /login |
| 用户密码 | 不经过业务系统 | **经过业务系统内存**（见安全注意 §7） |
| 单点登录(SSO) | 天然支持 | 不支持，每个系统各自登录 |
| 适用 | 正式大型系统 | 内部工具、无注册权限的场景 |

---

## 2. 核心机制与成功判据（关键坑）

CAS `/login` 是基于表单 + execution token 的流程，分两步：

```
1) GET  /login                → 返回登录页 HTML，内含 name="execution" value="xxx" 隐藏字段
2) POST /login                → 提交 username/password/execution/_eventId=submit
```

### ⚠️ 成功判据是 TGC cookie，不是 HTTP 状态码

这是本次接入最大的坑，**同事经验「302 = 成功」实测不符**：

| 输入 | HTTP 状态 | set-cookie | 判定 |
|---|---|---|---|
| 正确账号密码 | **200** | 含 `TGC=...` | ✅ 成功 |
| 错误密码 | 401 | 无 TGC | ❌ 失败 |
| 空密码 | **200** | **无 TGC** | ❌ 失败 |

**结论**：必须检查响应头 `set-cookie` 是否包含 `TGC=`（Ticket Granting Cookie），**不能只看状态码**——空密码也返回 200 但无 TGC，会误判为成功。

### ⚠️ username 必须是完整邮箱

CAS 仅接受完整邮箱（`zhouchenghao@tp-link.com.cn`），只传前缀（`zhouchenghao`）会被判 401。前端允许用户输入前缀，后端自动补 `@tp-link.com.cn`。

### ⚠️ 必须禁用自动重定向

`httpx` 请求时设 `follow_redirects=False`。CAS 成功登录后可能下发重定向，若自动跟随会丢失首次响应的 set-cookie，导致拿不到 TGC。

---

## 3. 技术栈与依赖

- 后端：FastAPI + httpx（`httpx>=0.28`）+ PyJWT / python-jose
- 前端：原生 JS（fetch + localStorage 存 JWT）
- 配置：YAML + 环境变量覆盖

---

## 4. 后端实现

### 4.1 配置层 `config.py`

在 `AuthConfig` 中新增 CAS 相关字段：

```python
class AuthConfig(BaseSettings):
    secret_key: str = "your-secret-key-change-this-in-production"
    access_token_expire_minutes: int = 1440  # 24小时，避免频繁重登录
    # CAS 代理登录
    cas_enabled: bool = True
    cas_server_url: str = "https://tplogin.tp-link.com.cn"
    # 管理员邮箱白名单（逗号分隔）。所有员工可登录，仅此名单内邮箱具备管理权限。
    admin_emails: str = ""
```

在 `Config` 类加一个便捷 property，把逗号字符串解析成小写集合（用于大小写不敏感匹配）：

```python
@property
def admin_email_set(self) -> set:
    """管理员邮箱白名单集合（去空白、小写）。空串返回空集合。"""
    raw = self.auth.admin_emails or ""
    return {e.strip().lower() for e in raw.split(",") if e.strip()}
```

在 `load_config()` 末尾加环境变量覆盖（部署时通过 env 配置，不污染代码仓库）：

```python
if os.getenv("AUDIOMOS_CAS_ENABLED"):
    config.auth.cas_enabled = os.getenv("AUDIOMOS_CAS_ENABLED").lower() == "true"
if os.getenv("AUDIOMOS_CAS_SERVER_URL"):
    config.auth.cas_server_url = os.getenv("AUDIOMOS_CAS_SERVER_URL")
if os.getenv("AUDIOMOS_ADMIN_EMAILS"):
    config.auth.admin_emails = os.getenv("AUDIOMOS_ADMIN_EMAILS")
```

### 4.2 安全层 `security.py`

#### 4.2.1 扩展 User 模型

```python
class User(BaseModel):
    username: str
    is_active: bool = True
    email: Optional[str] = None
    display_name: Optional[str] = None
    is_admin: bool = False
```

#### 4.2.2 CAS 密码验证函数（核心）

```python
def verify_cas_password(username: str, password: str) -> Optional[dict]:
    """
    代理验密码：模拟浏览器 POST 到 CAS /login。
    成功判据：响应含 TGC cookie（仅状态码不够——空密码也返回 200 但无 TGC）。
    成功返回 {"username", "email", "display_name"}；失败/异常返回 None。
    超时/网络异常返回 None（不抛断服务，降级为登录失败）。
    """
    import re
    import httpx
    from .logging_config import logger

    cas_url = settings.auth.cas_server_url.rstrip("/")
    timeout = httpx.Timeout(10.0, connect=8.0)
    try:
        with httpx.Client(timeout=timeout, follow_redirects=False) as client:
            # 1) GET /login 取 execution token（页面隐藏字段）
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
            #    CAS 要求 username 为完整邮箱，仅前缀会被判 401。此处自动补全域名。
            cas_user = username if "@" in username else f"{username}@tp-link.com.cn"
            resp = client.post(f"{cas_url}/login", data={
                "username": cas_user,
                "password": password,
                "execution": execution,
                "_eventId": "submit",
            })

            # 成功判据：set-cookie 含 TGC
            set_cookie = resp.headers.get("set-cookie", "")
            if "TGC=" not in set_cookie:
                logger.info(f"[CAS] 登录失败 user={cas_user} status={resp.status_code}")
                return None

            logger.info(f"[CAS] 登录成功 user={cas_user} status={resp.status_code}")
            # username 用邮箱前缀作系统内唯一标识；email 用完整邮箱供白名单匹配
            uid = cas_user.split("@")[0]
            return {"username": uid, "email": cas_user, "display_name": uid}
    except httpx.TimeoutException:
        logger.warning(f"[CAS] 验证超时 username={username}")
        return None
    except Exception as e:
        logger.warning(f"[CAS] 验证异常 username={username}: {e}")
        return None
```

#### 4.2.3 动态注册用户（内存表，幂等）

CAS 验证成功后把用户写入内存用户表，`is_admin` 按邮箱是否在白名单决定：

```python
def register_cas_user(username: str, email: Optional[str], display_name: Optional[str]) -> dict:
    """CAS 验证成功后把用户动态写入内存用户表（幂等）。
    is_admin 由邮箱是否在白名单内决定。返回该用户 dict。"""
    db = get_users_db()
    is_admin = bool(email) and email.strip().lower() in settings.admin_email_set
    db[username] = {
        "username": username,
        "hashed_password": "",   # CAS 用户不走本地密码校验
        "is_active": True,
        "email": email,
        "display_name": display_name or username,
        "is_admin": is_admin,
    }
    return db[username]
```

#### 4.2.4 token 工具

- `create_access_token(data: dict, expires_delta)` — 签 JWT，把 `sub/email/name/is_admin` 写入 claim。
- `decode_token(token: str) -> Optional[dict]` — 返回**完整 payload dict**（不是 TokenData），供下游重建 User。

### 4.3 认证路由 `auth.py`

#### 4.3.1 OAuth2 scheme（两种）

```python
from fastapi.security import OAuth2PasswordBearer
# 严格模式：受保护 API 用，仅认 Authorization 头，无 token 直接 401
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/login")
# 宽松模式：<audio>/wavesurfer 等无法设请求头的场景，配合 ?token= 查询参数
oauth2_scheme_optional = OAuth2PasswordBearer(tokenUrl="/api/auth/login", auto_error=False)
```

#### 4.3.2 从 payload 重建 User

优先取 JWT claim（`email/name/is_admin`）；claim 缺失时回退查内存用户表（兼容旧 token / 服务重启后内存表清空的场景）：

```python
def _user_from_payload(payload: dict) -> Optional[User]:
    username = payload.get("sub")
    if not username:
        return None
    email = payload.get("email")
    display_name = payload.get("name")
    is_admin = payload.get("is_admin")
    # claim 缺失时回退内存表（旧 token 兼容）
    if is_admin is None or email is None:
        user_dict = get_users_db().get(username)
        if user_dict:
            email = email or user_dict.get("email")
            display_name = display_name or user_dict.get("display_name")
            is_admin = user_dict.get("is_admin", False)
        else:
            is_admin = bool(is_admin)  # 既无 claim 又无内存记录，用 claim 兜底
    return User(username=username, is_active=payload.get("is_active", True),
                email=email, display_name=display_name, is_admin=bool(is_admin))
```

#### 4.3.3 依赖函数（按需选用）

| 依赖 | 用途 | 行为 |
|---|---|---|
| `get_current_user` | 标准受保护接口 | 严格模式，无/无效 token → 401 |
| `get_current_active_user` | 同上 + 校验 is_active | 依赖 `get_current_user` |
| `get_current_user_optional` | `<audio>`/文件下载等 | 接受 Authorization 头 **或** `?token=` 查询参数 |
| `require_admin` | 管理员专属写操作 | 依赖 `get_current_active_user`，非 admin → 403 |

```python
async def get_current_user(token: Annotated[str, Depends(oauth2_scheme)]) -> User:
    credentials_exception = HTTPException(401, "无法验证凭据",
                                          headers={"WWW-Authenticate": "Bearer"})
    payload = decode_token(token)
    if payload is None:
        raise credentials_exception
    user = _user_from_payload(payload)
    if user is None:
        raise credentials_exception
    return user

async def get_current_user_optional(
    token_header: str = Depends(oauth2_scheme_optional),
    token_query: str = Query(None, alias="token"),
) -> User:
    token = token_header or token_query   # 头优先，回退 ?token=
    if not token:
        raise HTTPException(401, "无法验证凭据", headers={"WWW-Authenticate": "Bearer"})
    payload = decode_token(token)
    if payload is None:
        raise HTTPException(401, "无法验证凭据", headers={"WWW-Authenticate": "Bearer"})
    user = _user_from_payload(payload)
    if user is None or not user.is_active:
        raise HTTPException(401, "无法验证凭据", headers={"WWW-Authenticate": "Bearer"})
    return user

async def require_admin(current_user: Annotated[User, Depends(get_current_active_user)]) -> User:
    if not current_user.is_admin:
        raise HTTPException(403, "需要管理员权限")
    return current_user
```

#### 4.3.4 登录端点（CAS / 本地分支）

```python
@router.post("/login", response_model=Token)
async def login(form_data: Annotated[OAuth2PasswordRequestForm, Depends()]) -> Token:
    username = form_data.username
    password = form_data.password

    if settings.auth.cas_enabled:
        # CAS 启用 → 代理验密码
        cas_info = verify_cas_password(username, password)
        if not cas_info:
            raise HTTPException(401, "用户名或密码错误",
                                headers={"WWW-Authenticate": "Bearer"})
        user_dict = register_cas_user(
            cas_info["username"], cas_info.get("email"), cas_info.get("display_name"))
        token_data = {
            "sub": user_dict["username"],
            "email": user_dict.get("email"),
            "name": user_dict.get("display_name"),
            "is_admin": user_dict.get("is_admin", False),
        }
    else:
        # CAS 关闭 → 本地降级 admin 登录（开发/故障兜底）
        user = authenticate_user(username, password)
        if not user:
            raise HTTPException(401, "用户名或密码错误",
                                headers={"WWW-Authenticate": "Bearer"})
        token_data = {"sub": user.username}

    access_token = create_access_token(
        data=token_data,
        expires_delta=timedelta(minutes=settings.auth.access_token_expire_minutes))
    return Token(access_token=access_token)
```

> **🚨 坑：** 在 `login` 上方插入新的 `@router.get("/config")` 等路由时，**务必保留 `@router.post("/login", response_model=Token)` 装饰器**。本次接入曾因 Edit 误删该装饰器，导致 POST /login 走不通报 405 Method Not Allowed。改 auth.py 路由后逐一核对每个端点的装饰器。

#### 4.3.5 免认证配置端点

前端据此决定显示 CAS 登录页还是本地登录页：

```python
@router.get("/config")
async def get_auth_config() -> dict:
    return {"cas_enabled": settings.auth.cas_enabled}
```

#### 4.3.6 当前用户端点

```python
@router.get("/me", response_model=User)
async def get_me(current_user: Annotated[User, Depends(get_current_active_user)]) -> User:
    return current_user   # 前端读 is_admin 控制界面
```

### 4.4 受保护端点接线

在各业务路由按权限需求注入依赖：

```python
from app.api.auth import get_current_active_user, get_current_user, get_current_user_optional, require_admin

@router.post("/upload")          # 管理员专属
async def upload(_: User = Depends(require_admin)): ...

@router.get("/list")             # 所有登录用户可读
async def list_items(_: User = Depends(get_current_active_user)): ...

@router.get("/download/{id}")    # <a>/<audio> 直接加载，用 ?token=
async def download(_: User = Depends(get_current_user_optional)): ...
```

### 4.5 属主隔离（owner-or-admin 模式）

普通用户只能操作自己创建的资源，管理员可操作任意资源。抽一个校验函数：

```python
def _check_owner_or_admin(resource: Optional[dict], current_user: User) -> None:
    if not resource:
        raise HTTPException(404, "资源不存在")          # 避免探测存在性
    if current_user.is_admin:
        return
    if resource.get("created_by") != current_user.username:
        raise HTTPException(403, "无权操作他人创建的资源")
```

列表类端点用管理员放行 + 属主过滤：

```python
# 管理员看全部，普通用户只看自己的
items = [t for t in all_items if current_user.is_admin or t.get("user") == current_user.username]
```

---

## 5. 前端实现

### 5.1 启动流程

```javascript
loadAuthConfig();   // 拉 /api/auth/config 切换登录页文案（CAS/本地）
checkAuth();        // 有 token 则验证 /me 进主页，无则显示登录页
```

### 5.2 登录页文案切换

```javascript
async function loadAuthConfig() {
  const cfg = await fetch('/api/auth/config').then(r => r.ok ? r.json() : null);
  if (cfg && cfg.cas_enabled) {
    $('login-subtitle').textContent = '请使用 TP-LINK 内网账号登录';
    $('username-input').placeholder = 'CAS 账号（邮箱前缀）';
  }
}
```

### 5.3 登录提交（OAuth2 form-data 格式）

```javascript
const params = new URLSearchParams();
params.append('username', username);   // 用户输前缀即可，后端补邮箱
params.append('password', password);
const resp = await fetch('/api/auth/login', {
  method: 'POST',
  headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
  body: params.toString(),
});
const result = await resp.json();
setToken(result.access_token);   // localStorage 存 JWT
checkAuth();
```

### 5.4 统一请求带鉴权头 + 401 处理

```javascript
function getToken() { return localStorage.getItem('token'); }
function getAuthHeaders() {
  const t = getToken();
  return t ? { 'Authorization': `Bearer ${t}` } : {};
}

async function api(path, opts = {}) {
  const headers = { ...(opts.headers || {}), ...getAuthHeaders() };
  if (opts.body && !opts.formData) headers['Content-Type'] = 'application/json';
  const resp = await fetch(path, { ...opts, headers,
    body: opts.formData ? opts.body : (opts.body ? JSON.stringify(opts.body) : undefined) });
  if (resp.status === 401) {
    clearToken();
    throw new Error('未授权');   // 由 checkAuth 踢回登录页，不在此处跳转避免轮询误退
  }
  if (!resp.ok) { /* 解析 detail 抛错 */ }
  return resp.ok ? (await resp.text()) ? JSON.parse(await resp.text()) : null : null;
}
```

### 5.5 管理员专属 UI 显隐

HTML 给管理员专属元素加 `admin-only` 类，登录后按 `is_admin` 切换：

```javascript
function applyAdminVisibility(isAdmin) {
  state.user = state.user || {};
  state.user.is_admin = isAdmin;
  document.querySelectorAll('.admin-only').forEach(el => {
    el.classList.toggle('d-none', !isAdmin);
  });
}
// checkAuth 里 /me 返回后调用
applyAdminVisibility(!!user.is_admin);
```

### 5.6 无法设请求头的资源（音频/文件下载）

`<audio>`、wavesurfer、`window.open` 无法设 Authorization 头，把 JWT 作为 `?token=` 拼进 URL，后端用 `get_current_user_optional` 接收：

```javascript
const url = `/api/xxx/download/${id}?token=${encodeURIComponent(getToken())}`;
audioEl.src = url;
```

---

## 6. 配置与部署

### 6.1 `config/config.yaml`

```yaml
auth:
  cas_enabled: true
  cas_server_url: "https://tplogin.tp-link.com.cn"
  admin_emails: "a@tp-link.com.cn,b@tp-link.com.cn"   # 逗号分隔，支持多个管理员
```

### 6.2 环境变量（部署时用，优先级高于 yaml）

| 环境变量 | 作用 | 示例 |
|---|---|---|
| `AUDIOMOS_CAS_ENABLED` | 开关 CAS（false 回退本地 admin 登录） | `true` |
| `AUDIOMOS_CAS_SERVER_URL` | CAS 地址 | `https://tplogin.tp-link.com.cn` |
| `AUDIOMOS_ADMIN_EMAILS` | 管理员邮箱白名单（逗号分隔） | `a@tp-link.com.cn,b@tp-link.com.cn` |
| `AUDIOMOS_SECRET_KEY` | JWT 签名密钥 | 随机长串 |

### 6.3 降级

CAS 故障时设 `AUDIOMOS_CAS_ENABLED=false`，回退本地 admin 登录（降级 admin 恒为管理员）。`admin_emails` 留空则无管理员。

### 6.4 重启生效

改配置或代码后**必须真正重启服务**（不是 reload），前端需强刷缓存（Ctrl+Shift+R）。

---

## 7. 安全注意事项

1. **明文密码经过业务系统内存**：这是代理验密码方案的固有代价。务必走 HTTPS、不在日志中打印密码、`verify_cas_password` 内异常只记 user 不记 password。
2. **JWT 密钥**：生产环境必须改 `secret_key`，用环境变量注入随机长串。
3. **TGC 不落库**：CAS 下发的 TGC 只用于本次判定，用完即弃，不存储、不复用。
4. **管理员白名单匹配大小写不敏感**：`admin_email_set` 统一转小写，用户输入大写邮箱也能命中。
5. **404 vs 403**：属主校验时资源不存在先抛 404，避免通过 403 探测资源存在性。

---

## 8. 踩坑清单（按出现顺序）

| # | 现象 | 根因 | 解决 |
|---|---|---|---|
| 1 | 登录页没显示「请使用内网账号登录」 | 改配置没重启 / 没强刷前端 | 重启服务 + 强刷 |
| 2 | POST /login 报 405 Method Not Allowed | 插入 /config 路由时误删了 `@router.post("/login")` 装饰器 | 恢复装饰器，改路由后逐一核对 |
| 3 | 正确密码也报错 | 成功判据用了 302，但该 CAS 成功返回 200+TGC；且 username 传了前缀被判 401 | 改判据为 `TGC=` in set-cookie；自动补全邮箱域名 |
| 4 | NameError: Optional not defined | `_user_from_payload` 用了 `Optional[User]` 但没 import | `from typing import Annotated, Optional` |
| 5 | 普通用户权限过低 | 初版把太多操作设成 admin-only | 改分级权限：owner-or-admin 写、全员读、仅危险操作 admin |
| 6 | 非管理员能编辑参考音频 | 后端有 require_admin，但前端列表对所有人渲染编辑/删除按钮 | 前端按 `is_admin` 显隐按钮，后端兜底 403 |
| 7 | resume 端点 SyntaxError | `session_id=Query(...)` 有默认值，ListenAuth 依赖（无默认）放在它后面 | Python 要求无默认参数在前，调整顺序 |

---

## 9. 迁移到新项目的步骤

1. **拷贝核心三段代码**：`verify_cas_password`、`register_cas_user`、`_user_from_payload` + 依赖函数。
2. **加配置**：`AuthConfig` 三字段 + `admin_email_set` property + env 覆盖。
3. **改登录端点**：按 `cas_enabled` 分支（CAS / 本地降级）。
4. **接线受保护端点**：按权限分级注入 `require_admin` / `get_current_active_user` / `get_current_user_optional`。
5. **前端**：`loadAuthConfig` 切文案 + `api()` 带鉴权头 + `applyAdminVisibility` 显隐 + 登录提交用 form-data。
6. **部署**：配 `AUDIOMOS_ADMIN_EMAILS` 环境变量，重启验证。
7. **验证清单**：
   - [ ] CAS 账号登录成功，`/me` 返回正确 `is_admin`
   - [ ] 错误密码报「用户名或密码错误」
   - [ ] 普通用户看不到 admin-only UI，后端 403 兜底
   - [ ] `<audio>` 等通过 `?token=` 能正常加载
   - [ ] `AUDIOMOS_CAS_ENABLED=false` 能回退本地登录

---

## 10. 文件改动清单（voice_mos 实际参考）

| 文件 | 改动 |
|---|---|
| `backend/app/core/config.py` | AuthConfig 加 `cas_enabled/cas_server_url/admin_emails`；`admin_email_set` property；env 覆盖 |
| `backend/app/core/security.py` | User 加 `email/display_name/is_admin`；`verify_cas_password`（TGC 判据）；`register_cas_user`；`decode_token` 改返回 payload dict |
| `backend/app/api/auth.py` | `_user_from_payload`；`require_admin`；`GET /config`；login 分支；保留 `/login` 装饰器 |
| `backend/app/api/subjective.py` | 听音端点改强制登录（`ListenAuth` / `get_current_user_optional`）；属主隔离 `_check_exp_owner_or_admin` |
| `backend/app/api/mos.py` | 属主隔离 + 管理员放行（5 处） |
| `backend/app/api/reference_audio.py` | 写操作 `require_admin`，读操作 `get_current_active_user` |
| `frontend/static/js/app.js` | `loadAuthConfig` / `applyAdminVisibility` / `checkAuth` / 登录提交 / `api()` 鉴权头 |
| `frontend/static/js/subjective.js` | `listenApi` 带鉴权头；移除 access_token 机制；音频 URL 用登录 JWT |
| `frontend/static/index.html` | `admin-only` 类标注；登录页文案 id |
| `config/config.yaml` | CAS 配置段 + 管理员邮箱 |
