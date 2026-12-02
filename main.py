"""NanoClaw 入口文件

浏览器是唯一聊天入口：启动后打开终端打印的 http://host:port 即可对话。
终端仅保留极简启动日志/错误，不再承载对话与 Agent 过程信息（过程推送到网页）。
"""

import asyncio
import os
import sys

from config import load_config
from providers.openai_compat import OpenAICompatProvider
from agent.tools.registry import ToolRegistry
from agent.tools.filesystem import ReadFileTool, WriteFileTool, ListDirTool
from agent.tools.shell import ExecTool
from agent.tools.web_fetch import WebFetchTool
from agent.tools.web_search import WebSearchTool
from agent.tools.spawn import SpawnSubagentTool
from agent.context import ContextBuilder
from agent.control import ControlPlane
from agent.loop import AgentLoop
from agent.skills import SkillsLoader
from agent.memory import MemoryConsolidator
from session.manager import SessionManager
from bus import MessageBus
from channels import WebChannel
from gateway import Gateway

def _build_tools(config, extra_tools: list | None = None) -> ToolRegistry:
    """创建工具注册中心（native / langgraph 两种引擎共用）。

    Args:
        config: 配置对象
        extra_tools: 额外要注册的工具列表（如 MCP 工具），可空

    Returns:
        ToolRegistry: 已注册好内置工具与子 Agent 工具的注册表
    """
    tools = ToolRegistry()
    tools.register(ReadFileTool(config.workspace))
    # 记忆目录单独保护：写它等于「修改我以后的行为」，和高风险命令同一级别
    memory_dir = os.path.join(config.workspace, "workspace", "memory")
    tools.register(WriteFileTool(
        config.workspace,
        protected_dirs=[memory_dir],
        memory_mode=config.memory_write_mode,
    ))
    tools.register(ListDirTool(config.workspace))
    tools.register(ExecTool(config.workspace, timeout=config.shell_timeout))
    tools.register(WebSearchTool(config.bocha_api_key))
    tools.register(WebFetchTool())

    # 注册子 Agent 工具
    def create_provider(model=None):
        """Provider 工厂函数，子 Agent 用。"""
        # 子 Agent 默认用 subagent 模型（更便宜）
        if model is None and config.models:
            model = config.models.get("subagent", config.model)
        return OpenAICompatProvider(
            api_key=config.api_key,
            base_url=config.base_url,
            model=model or config.model,
            timeout=config.request_timeout,
            max_retries=config.max_retries,
        )

    tools.register(SpawnSubagentTool(
        provider_factory=create_provider,
        tools_registry=tools,
        workspace=config.workspace,
    ))

    # 注册额外工具（如 MCP 工具）
    if extra_tools:
        for tool in extra_tools:
            tools.register(tool)

    return tools


def build_agent(
    config,
    session_key: str,
    extra_tools: list | None = None,
    checkpointer=None
):
    """构建 Agent 实例

    Args:
        config: 配置对象（由 load_config() 返回）
        session_key: 会话标识，格式为 "{channel}:{sender_id}"
        extra_tools: 额外要注册的工具列表（如 MCP 工具），可空
        checkpointer: LangGraph checkpointer（仅 langgraph 引擎使用），可空

    Returns:
        AgentLoop | LangGraphAgent: 构建好的 Agent 实例（对外接口一致）
    """
    if not config.api_key:
        print("错误：未配置 API_KEY，请在 config.json 中设置或设置环境变量 NANOCLAW_API_KEY")
        sys.exit(1)

    # 创建 LLM Provider（native 循环与记忆压缩使用）
    provider = OpenAICompatProvider(
        api_key=config.api_key,
        base_url=config.base_url,
        model=config.model,
        timeout=config.request_timeout,
        max_retries=config.max_retries,
    )

    tools = _build_tools(config, extra_tools)

    # 加载技能摘要（注入 System Prompt，不打印）
    skills_loader = SkillsLoader(skills_dir=os.path.join(config.workspace, "skills"))
    skills_summary = skills_loader.build_skills_summary()

    # 创建上下文构建器
    context = ContextBuilder(
        workspace=config.workspace,
        identity_file=config.identity_file,
        skills_summary=skills_summary
    )

    # 创建 Token 压缩器
    consolidator = MemoryConsolidator(
        provider=provider,
        workspace=config.workspace,
        token_budget=6000
    )

    # LangGraph 引擎：会话历史由 checkpointer 管理，不再写 JSONL
    if config.agent_engine == "langgraph":
        try:
            from agent.graph import LangGraphAgent, build_chat_model
        except ImportError as e:
            print(f"[启动] LangGraph 不可用，回退 native 引擎: {e}")
            config.agent_engine = "native"
        else:
            return LangGraphAgent(
                model=build_chat_model(config),
                tools=tools,
                context=context,
                session_key=session_key,
                consolidator=consolidator,
                max_iterations=config.max_iterations,
                checkpointer=checkpointer,
            )

    # native 引擎
    sessions_dir = os.path.join(config.workspace, "workspace", "sessions")
    session_manager = SessionManager(sessions_dir=sessions_dir)

    agent = AgentLoop(
        provider=provider,
        tools=tools,
        context=context,
        session_manager=session_manager,
        session_key=session_key,
        model=config.model,
        max_iterations=config.max_iterations,
        confirm_enabled=config.confirm_risky,
        history_window=config.history_window,
    )
    agent.consolidator = consolidator  # 挂载压缩器

    return agent


async def _open_checkpointer(config):
    """打开 LangGraph checkpointer。

    Args:
        config: 配置对象；若 langgraph 不可用会把 agent_engine 改回 native

    Returns:
        tuple: (checkpointer, context_manager)；context_manager 用于退出时关闭连接
    """
    try:
        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
    except ImportError as e:
        print(f"[启动] LangGraph 不可用，回退 native 引擎: {e}")
        config.agent_engine = "native"
        return None, None

    db_path = os.path.join(config.workspace, config.checkpoint_db)
    db_dir = os.path.dirname(db_path)
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)

    try:
        cm = AsyncSqliteSaver.from_conn_string(db_path)
        saver = await cm.__aenter__()
        print(f"[启动] LangGraph 检查点: {db_path}")
        return saver, cm
    except Exception as e:
        print(f"[启动] 检查点初始化失败，使用内存检查点: {e}")
        return InMemorySaver(), None


async def _run(config, feishu_channel_cls: type | None = None) -> None:
    """异步主流程：连接 MCP → 组装渠道与网关 → 运行。

    Args:
        config: 配置对象
        feishu_channel_cls: 飞书渠道类；由 main() 在事件循环启动前判定并导入后传入，
            为 None 表示不启用飞书。
    """
    # 提前校验 API Key，避免在无 Key 时仍去连接 MCP/渠道
    if not config.api_key:
        print("错误：未配置 API_KEY，请在 config.json 中设置或设置环境变量 NANOCLAW_API_KEY")
        sys.exit(1)

    bus = MessageBus()

    # ---- 可选：连接 MCP 服务器并发现工具 ----
    mcp_manager = None
    mcp_tools = []
    if config.mcp_servers:
        try:
            from agent.tools.mcp import MCPClientManager
            mcp_manager = MCPClientManager(config.mcp_servers)
            await mcp_manager.connect_all()
            mcp_tools = mcp_manager.get_tools()
            if mcp_tools:
                print(f"[启动] 已加载 {len(mcp_tools)} 个 MCP 工具")
        except ImportError:
            print("[启动] 未安装 mcp 包，跳过 MCP 工具注册")
            mcp_manager = None

    # ---- 可选：打开 LangGraph 检查点（langgraph 引擎） ----
    checkpointer, checkpointer_cm = None, None
    if config.agent_engine == "langgraph":
        checkpointer, checkpointer_cm = await _open_checkpointer(config)

    # 定义 Agent 工厂函数（每个会话共享同一批 MCP 工具实例与同一个检查点）
    def create_agent(session_key: str):
        return build_agent(
            config,
            session_key,
            extra_tools=mcp_tools,
            checkpointer=checkpointer,
        )

    # ---- 注册渠道 ----
    channels = []
    control = ControlPlane()   # 取消/确认走旁路，不排队等单消费者循环

    # Web 渠道（唯一聊天入口，始终启用）
    web_channel = WebChannel(bus, host=config.web_host, port=config.web_port, control=control)
    channels.append(web_channel)

    # CLI 渠道（可选）：默认关闭，因为终端只留启动日志；
    # 打开后可与 Web 同时使用，两者共用同一个 Agent 循环。
    if config.enable_cli:
        from channels.cli import CLIChannel
        cli_channel = CLIChannel(bus, control=control)
        cli_channel.tool_names = list(_build_tools(config).list_tools())
        channels.append(cli_channel)

    # 飞书渠道：是否启用/能否导入已由 main() 判定（并在事件循环启动前完成导入），
    # 这里只负责实例化；lark_oapi 的 WS 客户端必须在无运行中循环时导入才能绑定专属事件循环。
    if feishu_channel_cls is not None:
        feishu_channel = feishu_channel_cls(
            bus, config.feishu_app_id, config.feishu_app_secret,
            control=control,
            stream=config.stream,
            ack=config.feishu_ack,
        )
        channels.append(feishu_channel)

    # ---- 启动网关 ----
    trace_dir = config.trace_dir if config.trace_enabled else None
    gateway = Gateway(
        bus, channels, create_agent,
        control=control,
        task_timeout=config.agent_task_timeout,
        token_budget=config.task_token_budget,
        stream=config.stream,
        trace_dir=trace_dir,
        trace_enabled=config.trace_enabled,
        confirm_timeout=config.confirm_timeout,
    )
    if trace_dir:
        print(f"[启动] trace 目录: {trace_dir}（python -m agent.trace --list 查看）")

    try:
        await gateway.run()
    finally:
        # 关闭 MCP 连接
        if mcp_manager is not None:
            try:
                await mcp_manager.shutdown()
            except Exception as e:
                print(f"[启动] MCP 关闭异常: {e}")
        # 关闭 LangGraph 检查点连接
        if checkpointer_cm is not None:
            try:
                await checkpointer_cm.__aexit__(None, None, None)
            except Exception as e:
                print(f"[启动] 检查点关闭异常: {e}")

def main() -> None:
    """主入口"""
    print("=" * 50)
    print("  NanoClaw - 智能编程助手")
    print("=" * 50)

    config = load_config()

    # ---- 飞书渠道：必须在事件循环启动之前 import ----
    # lark_oapi 的 WS 客户端（lark_oapi.ws.client）在 import 时就会把模块级全局事件循环
    # 绑定到"当前事件循环"上，随后 start() 用 run_until_complete 跑它。若等到 _run()
    # （主事件循环已运行）里才导入，全局循环会绑到正在运行的主循环，启动即报
    # "This event loop is already running"。所以这里在 asyncio.run 之前完成导入判定。
    feishu_channel_cls = None
    if config.feishu_app_id and config.feishu_app_secret:
        try:
            from channels.feishu import FeishuChannel
        except ImportError:
            print("[启动] 未安装 lark_oapi，跳过飞书渠道")
        else:
            feishu_channel_cls = FeishuChannel
            print("[启动] 已启用飞书渠道")
    else:
        print("[启动] 未配置飞书，跳过飞书渠道")

    try:
        asyncio.run(_run(config, feishu_channel_cls=feishu_channel_cls))
    except KeyboardInterrupt:
        print("\n[NanoClaw] 正在退出...")
        os._exit(0)  # 强制退出，杀掉残留的 WebSocket 子线程

if __name__ == "__main__":
    main()
