"""NanoClaw 配置模块

配置里新增的几项都是「运行时约束」，不是功能开关，所以给了保守默认值：
即使 config.json 一个字不改，超时、预算、脱敏 trace、记忆确认也都生效。
"""
import json
import os
from dataclasses import dataclass, field


@dataclass
class NanoClawConfig:
    """NanoClaw 运行配置"""
    api_key: str = ""
    base_url: str = "https://api.siliconflow.cn/v1"
    model: str = "Pro/THUDM/GLM-4-32B"
    models: dict = field(default_factory=dict)  # {"main": "...", "subagent": "...", "cheap": "..."}
    workspace: str = "."
    max_iterations: int = 32
    identity_file: str = "identity.md"
    # Agent 执行引擎："native"（手写循环）或 "langgraph"
    agent_engine: str = "native"
    # LangGraph 检查点数据库（相对 workspace）
    checkpoint_db: str = "workspace/langgraph_checkpoints.sqlite"
    # 模型温度
    temperature: float = 0.7
    # 博查搜索 API Key
    bocha_api_key: str = ""
    # MCP 服务器配置
    mcp_servers: dict = field(default_factory=dict)
    # Web 配置
    web_host: str = "127.0.0.1"
    web_port: int = 8080
    # 飞书配置
    feishu_app_id: str = ""
    feishu_app_secret: str = ""

    # ── 运行时约束（P0：超时与预算） ──
    # 单次模型调用超时（秒）。SDK 默认 600 秒，在单消费者网关下会拖死全站。
    request_timeout: float = 60.0
    # SDK 层重试次数
    max_retries: int = 1
    # 单条用户消息的总超时（秒）：超时先请求优雅取消，再硬杀
    agent_task_timeout: float = 180.0
    # 单条消息的 token 预算，0 表示不限（超了优雅收尾并说明原因）
    task_token_budget: int = 0
    # 每次请求最多带多少条历史消息（0 = 不限）。带上限是为了让 prompt 不随
    # 聊天时长线性膨胀：不加窗，聊一周之后每一句都要重新读一遍全部历史，
    # 首字延迟会一路变慢，而且每次都会触发一次「生成摘要」的额外模型调用。
    history_window: int = 40

    # ── 体验 ──
    # 流式输出（native 引擎生效；LangGraph 引擎暂不支持 token 流）
    stream: bool = True
    # 是否启用 CLI 渠道（默认关：终端只留启动日志）
    enable_cli: bool = False
    # 飞书收到消息是否先回一张「正在处理」卡片（感知延迟从 N 秒变 0.2 秒）
    feishu_ack: bool = True

    # ── 安全 ──
    # 危险命令是否需要人工确认
    confirm_risky: bool = True
    # 记忆文件写入策略：confirm（需确认）| allow（直接写）| deny（禁止）
    memory_write_mode: str = "confirm"
    # 命令执行超时（秒）
    shell_timeout: float = 60.0
    # 等待人工确认的超时（秒）：超时按「拒绝」处理，不让一个 turn 永远挂着
    confirm_timeout: float = 120.0

    # ── 可观测 ──
    trace_enabled: bool = True
    trace_dir: str = "workspace/traces"


def _as_bool(value, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return default


def load_config(config_path: str = "config.json") -> NanoClawConfig:
    """
    加载配置文件

    Args:
        config_path: 配置文件路径（JSON 格式）

    Returns:
        NanoClawConfig: 配置对象
    """
    config = NanoClawConfig()

    # 读取 JSON 文件
    if os.path.isfile(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            for key in [
                "api_key", "base_url", "model", "workspace", "max_iterations",
                "identity_file", "agent_engine", "checkpoint_db", "temperature",
                "request_timeout", "max_retries", "agent_task_timeout",
                "task_token_budget", "trace_dir", "shell_timeout", "memory_write_mode",
                "confirm_timeout", "history_window",
            ]:
                if key in data:
                    setattr(config, key, data[key])

            # 引擎名只接受已知值，避免拼写错误导致静默回退到默认行为
            if config.agent_engine not in ("native", "langgraph"):
                config.agent_engine = "native"

            # 布尔项：JSON 里常被写成字符串，做一次归一
            for key in ("stream", "enable_cli", "confirm_risky", "trace_enabled", "feishu_ack"):
                if key in data:
                    setattr(config, key, _as_bool(data[key], getattr(config, key)))

            # 记忆写入策略只接受三档；写错就退回最保守的 confirm
            if config.memory_write_mode not in ("confirm", "allow", "deny"):
                config.memory_write_mode = "confirm"

            # 加载多模型配置
            if "models" in data:
                config.models = data["models"]
                # 如果没有单独的 model 字段，用 models.main
                if "model" not in data and "main" in config.models:
                    config.model = config.models["main"]

            # 加载博查搜索配置（顶层字段 + 环境变量兜底）
            if data.get("bocha_api_key"):
                config.bocha_api_key = data["bocha_api_key"]
            if env_key := os.environ.get("BOCHA_API_KEY"):
                config.bocha_api_key = env_key

            # 加载 MCP 服务器配置
            if data.get("mcp_servers"):
                config.mcp_servers = data["mcp_servers"]

            # 加载 Web 配置
            web = data.get("web", {})
            if web.get("host"):
                config.web_host = web["host"]
            if web.get("port"):
                config.web_port = web["port"]

            # 加载飞书配置
            feishu = data.get("feishu", {})
            if feishu.get("app_id"):
                config.feishu_app_id = feishu["app_id"]
            if feishu.get("app_secret"):
                config.feishu_app_secret = feishu["app_secret"]
        except Exception:
            pass

    # 环境变量优先级最高
    if env_key := os.environ.get("NANOCLAW_API_KEY"):
        config.api_key = env_key

    return config
