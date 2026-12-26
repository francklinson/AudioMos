"""
配置管理模块
从YAML配置文件加载配置
"""
import os
import yaml
from pathlib import Path
from typing import List, Optional
from pydantic_settings import BaseSettings


class ServerConfig(BaseSettings):
    """服务器配置"""
    host: str = "0.0.0.0"
    port: int = 8002  # 与 config.yaml 保持一致
    debug: bool = False


class AuthConfig(BaseSettings):
    """认证配置"""
    # 优先级: 环境变量 AUDIOMOS_SECRET_KEY > config.yaml > 默认值
    # JWT 签名密钥：默认为占位符哨兵值，启动时检测到哨兵则强制要求通过
    # 环境变量 AUDIOMOS_SECRET_KEY 注入真实密钥（见 load_config 末尾校验）。
    secret_key: str = "__CHANGE_ME_IN_PRODUCTION__"
    access_token_expire_minutes: int = 1440  # 24小时，避免频繁重登录
    # 音频令牌（scope=audio）有效期（秒）。该令牌经 ?token= 嵌入 URL 供
    # wavesurfer 加载音频，会出现在访问日志/Referer 中，故保持受限且短时效；
    # 但需覆盖单屏听音停留时间，默认 1800 秒（30 分钟）。前端另带到期前刷新兜底。
    audio_token_ttl: int = 1800
    admin_username: str = "admin"
    # 降级本地管理员密码（仅在 CAS 关闭时生效）：默认置空，必须通过
    # 环境变量 AUDIOMOS_ADMIN_PASSWORD 或 config.yaml 显式配置。
    admin_password: str = ""

    # CAS 代理登录：拿到用户名密码后代理 POST 到正式 CAS /login，
    # 据 302/401 判定密码对错，成功后签发本系统自有 JWT。
    # 详见 plans/cas-auth.md
    cas_enabled: bool = True
    cas_server_url: str = "https://tplogin.tp-link.com.cn"
    # CAS 账号邮箱域名，前端输入邮箱前缀时后端据此补全为完整邮箱。
    cas_domain: str = "tp-link.com.cn"
    # 管理员邮箱白名单（逗号分隔），如 "a@tp-link.com.cn,b@tp-link.com.cn"。
    # 所有 TP-LINK 员工可登录；仅此名单内邮箱具备管理权限。
    admin_emails: str = ""


class PathsConfig(BaseSettings):
    """路径配置"""
    ref_dir: str = "./data/ref"
    upload_dir: str = "./data/uploads"
    result_dir: str = "./data/results"
    temp_dir: str = "./data/temp"
    models_dir: str = "./models"
    subjective_dir: str = "./data/subjective"
    # 留言板 / 更新日志数据目录（用户提交的改进需求留言）
    feedback_dir: str = "./data/feedback"


class CUDAConfig(BaseSettings):
    """CUDA配置"""
    enabled: bool = True
    device_id: int = 0  # GPU设备ID(多卡部署时指定)
    memory_fraction: Optional[float] = None  # GPU显存限制比例(可选,null表示不限制)
    warning_threshold_mb: int = 20000  # GPU显存警告阈值(MB)
    critical_threshold_mb: int = 23000  # GPU显存严重阈值(MB)
    # 多卡自动使用策略：启用后保留全部GPU可见，每个评分任务自动选最闲卡执行
    # 仅在检测到 device_count > 1 时自动生效；单卡环境保持原有单卡行为
    # 设为 false 可强制禁用多卡策略
    multi_gpu_enabled: bool = True
    # 显存闲时释放策略：服务空闲超过 idle_timeout_seconds 时卸载全部GPU模型权重
    idle_release_enabled: bool = True
    idle_timeout_seconds: int = 600  # 空闲超时阈值(秒)，默认10分钟


class LoggingConfig(BaseSettings):
    """日志配置"""
    level: str = "INFO"
    file: str = "./logs/backend.log"
    max_size: int = 10
    backup_count: int = 5


class AudioConfig(BaseSettings):
    """音频配置"""
    target_sample_rate: int = 16000
    supported_formats: List[str] = [".wav", ".mp3"]
    max_file_size: int = 100


class TaskQueueConfig(BaseSettings):
    """任务队列配置"""
    max_workers: int = 1  # 默认1，确保模型实例不并发争用；多GPU部署可调高


class ScoringConfig(BaseSettings):
    """MOS评分权重配置"""
    weights: dict = {}


class Config(BaseSettings):
    """全局配置"""
    server: ServerConfig = ServerConfig()
    auth: AuthConfig = AuthConfig()
    paths: PathsConfig = PathsConfig()
    cuda: CUDAConfig = CUDAConfig()
    logging: LoggingConfig = LoggingConfig()
    audio: AudioConfig = AudioConfig()
    task_queue: TaskQueueConfig = TaskQueueConfig()
    scoring: ScoringConfig = ScoringConfig()

    @property
    def admin_email_set(self) -> set:
        """管理员邮箱白名单集合（去空白、小写）。空串返回空集合。"""
        raw = self.auth.admin_emails or ""
        return {e.strip().lower() for e in raw.split(",") if e.strip()}


def load_config(config_path: str = None) -> Config:
    """
    从YAML文件加载配置
    
    Args:
        config_path: 配置文件路径,默认为项目根目录的config.yaml
        
    Returns:
        Config对象
    """
    if config_path is None:
        # 查找配置文件
        possible_paths = [
            Path(__file__).parent.parent.parent.parent / "config" / "config.yaml",
            Path(__file__).parent.parent.parent.parent / "config.yaml",
            Path.cwd() / "config" / "config.yaml",
            Path.cwd() / "config.yaml",
            Path("/app/config.yaml"),
        ]
        for path in possible_paths:
            if path.exists():
                config_path = str(path)
                break

    config = Config()

    # 确定项目根目录
    if config_path:
        config_file_path = Path(config_path)
        if config_file_path.parent.name == "config":
            project_root = config_file_path.parent.parent
        else:
            project_root = config_file_path.parent
    else:
        project_root = Path(__file__).parent.parent.parent.parent
    
    if config_path and Path(config_path).exists():
        with open(config_path, "r", encoding="utf-8") as f:
            yaml_config = yaml.safe_load(f)
        
        if yaml_config:
            # 服务器配置
            if "server" in yaml_config:
                server_data = yaml_config["server"]
                if "host" in server_data:
                    config.server.host = server_data["host"]
                if "port" in server_data:
                    config.server.port = server_data["port"]
                if "debug" in server_data:
                    config.server.debug = server_data["debug"]
            
            if "auth" in yaml_config:
                config.auth = AuthConfig(**yaml_config["auth"])
            if "paths" in yaml_config:
                config.paths = PathsConfig(**yaml_config["paths"])
            if "cuda" in yaml_config:
                config.cuda = CUDAConfig(**yaml_config["cuda"])
            if "logging" in yaml_config:
                config.logging = LoggingConfig(**yaml_config["logging"])
            if "audio" in yaml_config:
                config.audio = AudioConfig(**yaml_config["audio"])
            if "task_queue" in yaml_config:
                config.task_queue = TaskQueueConfig(**yaml_config["task_queue"])
            if "scoring" in yaml_config:
                config.scoring = ScoringConfig(**yaml_config["scoring"])
    
    # 将相对路径转换为基于项目根目录的绝对路径
    def resolve_path(path_str: str) -> str:
        """将路径解析为基于项目根目录的绝对路径"""
        if not path_str:
            return path_str
        path = Path(path_str)
        if path.is_absolute():
            return str(path)
        return str((project_root / path).resolve())
    
    # 解析所有路径配置
    config.paths.ref_dir = resolve_path(config.paths.ref_dir)
    config.paths.upload_dir = resolve_path(config.paths.upload_dir)
    config.paths.result_dir = resolve_path(config.paths.result_dir)
    config.paths.temp_dir = resolve_path(config.paths.temp_dir)
    config.paths.models_dir = resolve_path(config.paths.models_dir)
    config.paths.subjective_dir = resolve_path(config.paths.subjective_dir)
    config.paths.feedback_dir = resolve_path(config.paths.feedback_dir)
    config.logging.file = resolve_path(config.logging.file)
    
    # 从环境变量覆盖配置
    if os.getenv("AUDIOMOS_HOST"):
        config.server.host = os.getenv("AUDIOMOS_HOST")
    if os.getenv("AUDIOMOS_PORT"):
        config.server.port = int(os.getenv("AUDIOMOS_PORT"))
    
    if os.getenv("AUDIOMOS_SECRET_KEY"):
        config.auth.secret_key = os.getenv("AUDIOMOS_SECRET_KEY")
    if os.getenv("AUDIOMOS_ADMIN_PASSWORD"):
        config.auth.admin_password = os.getenv("AUDIOMOS_ADMIN_PASSWORD")
    if os.getenv("AUDIOMOS_CAS_ENABLED"):
        config.auth.cas_enabled = os.getenv("AUDIOMOS_CAS_ENABLED").lower() == "true"
    if os.getenv("AUDIOMOS_CAS_SERVER_URL"):
        config.auth.cas_server_url = os.getenv("AUDIOMOS_CAS_SERVER_URL")
    if os.getenv("AUDIOMOS_CAS_DOMAIN"):
        config.auth.cas_domain = os.getenv("AUDIOMOS_CAS_DOMAIN")
    if os.getenv("AUDIOMOS_ADMIN_EMAILS"):
        config.auth.admin_emails = os.getenv("AUDIOMOS_ADMIN_EMAILS")
    if os.getenv("AUDIOMOS_REF_DIR"):
        config.paths.ref_dir = os.getenv("AUDIOMOS_REF_DIR")
    if os.getenv("AUDIOMOS_UPLOAD_DIR"):
        config.paths.upload_dir = os.getenv("AUDIOMOS_UPLOAD_DIR")
    if os.getenv("AUDIOMOS_RESULT_DIR"):
        config.paths.result_dir = os.getenv("AUDIOMOS_RESULT_DIR")
    if os.getenv("AUDIOMOS_CUDA_ENABLED"):
        config.cuda.enabled = os.getenv("AUDIOMOS_CUDA_ENABLED").lower() == "true"
    if os.getenv("AUDIOMOS_LOG_LEVEL"):
        config.logging.level = os.getenv("AUDIOMOS_LOG_LEVEL")

    # 启动安全校验：拒绝使用占位符哨兵密钥启动（防令牌伪造）。
    # 生产环境必须通过 AUDIOMOS_SECRET_KEY 环境变量注入真实密钥。
    if not config.auth.secret_key or config.auth.secret_key.startswith("__CHANGE_ME"):
        raise RuntimeError(
            "安全启动失败：JWT 签名密钥未配置。请通过环境变量 AUDIOMOS_SECRET_KEY "
            "注入随机密钥（如 `openssl rand -hex 32`），切勿提交真实密钥到代码仓库。"
        )
    # CAS 关闭走本地降级登录时，必须有管理员密码；CAS 开启时本地密码不生效。
    if not config.auth.cas_enabled and not config.auth.admin_password:
        raise RuntimeError(
            "安全启动失败：CAS 已关闭（降级本地登录），但管理员密码为空。"
            "请通过 AUDIOMOS_ADMIN_PASSWORD 环境变量或 config.yaml 设置管理员密码。"
        )

    return config


# 全局配置实例
settings = load_config()
