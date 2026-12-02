"""LangGraph 版 Agent 执行循环模块。

用 LangGraph 的 StateGraph 替代手写的 AgentLoop：

    START → model ─┬─(有 tool_calls)→ tools → model
                   └─(无 tool_calls)→ END
                   └─(达到最大迭代)→ limit → END

对外保持与 AgentLoop 相同的鸭子类型接口：``run()`` 与 ``event_handler``，
因此 Gateway / 各渠道无需任何改动。

与 native 循环的对应关系：
    - 会话历史      → Checkpointer（thread_id = session_key）
    - 防爆检测      → tools 节点内的 tool_history 滑窗
    - 记忆压缩      → model 节点调用前复用 MemoryConsolidator
    - 过程事件      → model / tools 节点内直接推送 thinking / tool / tool_result
"""

from __future__ import annotations

import json
from typing import Annotated, Any, TypedDict

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_deepseek import ChatDeepSeek
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from agent.context import ContextBuilder
from agent.memory import MemoryConsolidator
from agent.tools.registry import ToolRegistry


class AgentState(TypedDict, total=False):
    """LangGraph 状态。

    messages 通过 add_messages 追加；tool_history 为无 reducer 的普通字段，
    每轮 run() 时由输入重置为 []。iterations 同理，用于每轮重置迭代计数。
    """

    messages: Annotated[list[AnyMessage], add_messages]
    tool_history: list[str]
    iterations: int
    fused: bool


def build_chat_model(config) -> ChatDeepSeek:
    """根据配置构建 LangChain 聊天模型。

    使用 ChatDeepSeek 而非 ChatOpenAI：SiliconFlow/DeepSeek 返回的
    ``reasoning_content`` 只有前者会保留到 ``additional_kwargs``，
    同时它仍然是标准 OpenAI 兼容客户端，可直接指向任意 base_url。

    Args:
        config: NanoClawConfig 实例

    Returns:
        ChatDeepSeek: 已配置好的模型实例
    """
    return ChatDeepSeek(
        model=config.model,
        api_key=config.api_key,
        api_base=config.base_url,
        temperature=getattr(config, "temperature", 0.7),
        max_retries=0,
    )


def _message_text(message: AnyMessage) -> str:
    """提取消息的纯文本内容（兼容 content 为字符串或 content blocks）。"""
    text = getattr(message, "text", None)
    if text:
        return text
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                parts.append(block.get("text", ""))
            else:
                parts.append(str(block))
        return "".join(parts)
    return str(content or "")


def _lc_to_dict(message: AnyMessage) -> dict:
    """把 LangChain 消息转成 OpenAI 风格的 dict（供 MemoryConsolidator 使用）。"""
    role_map = {"human": "user", "ai": "assistant", "system": "system", "tool": "tool"}
    role = role_map.get(message.type, message.type)
    data: dict = {"role": role, "content": _message_text(message)}

    if role == "assistant" and getattr(message, "tool_calls", None):
        data["tool_calls"] = [
            {
                "id": tc["id"],
                "type": "function",
                "function": {
                    "name": tc["name"],
                    "arguments": json.dumps(tc.get("args") or {}, ensure_ascii=False),
                },
            }
            for tc in message.tool_calls
        ]
        reasoning = (message.additional_kwargs or {}).get("reasoning_content")
        if reasoning:
            data["reasoning_content"] = reasoning

    if role == "tool":
        data["tool_call_id"] = getattr(message, "tool_call_id", "")

    return data


def _dict_to_lc(data: dict) -> AnyMessage:
    """把 OpenAI 风格 dict 转回 LangChain 消息（consolidator 的输出）。"""
    role = data.get("role", "user")
    content = data.get("content") or ""

    if role == "system":
        return SystemMessage(content=content)
    if role == "user":
        return HumanMessage(content=content)
    if role == "tool":
        return ToolMessage(content=content, tool_call_id=data.get("tool_call_id", ""))

    tool_calls = []
    for tc in data.get("tool_calls", []) or []:
        function = tc.get("function", {})
        try:
            args = json.loads(function.get("arguments") or "{}")
        except json.JSONDecodeError:
            args = {}
        tool_calls.append(
            {"id": tc.get("id"), "name": function.get("name"), "args": args}
        )

    kwargs: dict = {}
    if data.get("reasoning_content"):
        kwargs["additional_kwargs"] = {"reasoning_content": data["reasoning_content"]}
    return AIMessage(content=content, tool_calls=tool_calls, **kwargs)


class LangGraphAgent:
    """基于 LangGraph StateGraph 的 Agent 执行循环。

    与 AgentLoop 保持相同的外部接口：
        - ``await agent.run(user_message)``
        - ``agent.event_handler = async (kind, data) -> None``
        - ``agent.consolidator``（可选）
    """

    # 防爆阈值（与 AgentLoop 保持一致）
    FUSE_THRESHOLD = 20
    WARNING_THRESHOLD = 10
    WINDOW_SIZE = 30

    def __init__(
        self,
        model: ChatDeepSeek,
        tools: ToolRegistry,
        context: ContextBuilder,
        session_key: str = "cli:direct",
        consolidator: MemoryConsolidator | None = None,
        max_iterations: int = 32,
        checkpointer: Any = None,
    ):
        """初始化 LangGraphAgent。

        Args:
            model: LangChain 聊天模型（ChatDeepSeek）
            tools: 工具注册表
            context: 上下文构建器
            session_key: 会话标识，同时作为 LangGraph 的 thread_id
            consolidator: Token 压缩器（可选）
            max_iterations: 单轮最大 LLM 调用次数
            checkpointer: LangGraph checkpointer；为空时使用进程内 InMemorySaver
        """
        self.tools = tools
        self.context = context
        self.session_key = session_key
        self.consolidator = consolidator
        self.max_iterations = max_iterations

        # 过程事件回调（如 Web 前端），async (kind, data) -> None
        self.event_handler = None
        self._turn = None            # 本轮上下文（预算/取消/确认），由 run() 注入

        if checkpointer is None:
            from langgraph.checkpoint.memory import InMemorySaver

            checkpointer = InMemorySaver()
        self._checkpointer = checkpointer

        definitions = self.tools.get_definitions()
        self._model = model.bind_tools(definitions) if definitions else model
        self._graph = self._build_graph()

    # ────────────────────── 对外入口 ──────────────────────
    async def run(self, user_message: str, turn=None) -> str:
        """执行一轮 Agent 对话。

        Args:
            user_message: 用户输入消息
            turn: 本轮上下文（预算/取消/确认）；不传则自建一个。

        Returns:
            str: Agent 的最终响应

        与 native 循环的差别：这里不落 JSONL（历史由 checkpointer 管），
        也不做 token 级流式（LangChain 的 astream 需要另做一层增量映射，
        暂未接）。预算、取消、确认三件事都通过 turn 实现，两个引擎行为一致。
        """
        from agent.turn import Turn, TurnCancelled, TurnExceeded

        turn = turn or Turn(self.session_key)
        self._turn = turn
        config = {
            "configurable": {"thread_id": self.session_key},
            # 每个 model→tools 循环占 2 个 superstep，留 5 步余量
            "recursion_limit": self.max_iterations * 2 + 5,
        }

        try:
            result = await self._graph.ainvoke(
                {
                    "messages": [HumanMessage(content=user_message)],
                    # 每轮重置本轮计数与防爆滑窗（无 reducer 字段会被输入覆盖）
                    "iterations": 0,
                    "tool_history": [],
                    "fused": False,
                },
                config=config,
            )
        except TurnCancelled as exc:
            turn.outcome = "cancelled"
            await self._emit("cancelled", {"reason": exc.reason})
            return f"已停止：{exc.reason}"
        except TurnExceeded as exc:
            turn.outcome = "budget"
            await self._emit("budget_exceeded", {"reason": exc.reason})
            return f"已停止：{exc.reason}。可以让我接着做，或者换个说法缩小范围。"
        except Exception as e:  # noqa: BLE001
            turn.outcome = "error"
            await self._emit("error", {"message": str(e)})
            return f"API 调用错误: {str(e)}"
        finally:
            if turn.outcome == "running":
                turn.outcome = "ok"
            await self._emit("turn_end", {
                "turn_id": turn.turn_id,
                "outcome": turn.outcome,
                "tokens": turn.budget.tokens_used,
                "elapsed": round(turn.budget.elapsed, 2),
            })

        messages = result.get("messages") or []
        if not messages:
            return ""
        return _message_text(messages[-1])

    @property
    def graph(self):
        """编译后的 StateGraph（便于调试与扩展）。"""
        return self._graph

    # ────────────────────── 图构建 ──────────────────────
    def _build_graph(self):
        """构建并编译 StateGraph。"""
        builder = StateGraph(AgentState)
        builder.add_node("model", self._call_model)
        builder.add_node("tools", self._call_tools)
        builder.add_node("limit", self._limit_reached)

        builder.add_edge(START, "model")
        builder.add_conditional_edges(
            "model",
            self._route_after_model,
            {"tools": "tools", "limit": "limit", END: END},
        )
        builder.add_conditional_edges(
            "tools",
            self._route_after_tools,
            {"model": "model", END: END},
        )
        builder.add_edge("limit", END)
        return builder.compile(checkpointer=self._checkpointer)

    # ────────────────────── 节点 ──────────────────────
    async def _call_model(self, state: AgentState) -> dict:
        """调用 LLM，并推送本轮思考过程。"""
        messages: list[AnyMessage] = [
            SystemMessage(content=self.context.build_system_prompt())
        ]
        messages.extend(state.get("messages", []))

        if self.consolidator is not None:
            messages = await self._apply_consolidation(messages)

        # 预算/取消的检查点：放在调模型之前，避免"已经超预算还在继续花"
        if self._turn is not None:
            self._turn.check()

        response = await self._model.ainvoke(messages)

        # 把用量记进本轮预算（LangChain 放在 usage_metadata 里）
        if self._turn is not None:
            usage = getattr(response, "usage_metadata", None) or {}
            self._turn.budget.add_usage({
                "prompt_tokens": usage.get("input_tokens", 0),
                "completion_tokens": usage.get("output_tokens", 0),
                "total_tokens": usage.get("total_tokens", 0),
            })

        # 与 AgentLoop 一致：只在模型准备调用工具时推送思考过程
        reasoning = (response.additional_kwargs or {}).get("reasoning_content")
        if reasoning and getattr(response, "tool_calls", None):
            preview = reasoning[:300] + "..." if len(reasoning) > 300 else reasoning
            await self._emit("thinking", {"content": preview})

        return {
            "messages": [response],
            "iterations": state.get("iterations", 0) + 1,
        }

    async def _call_tools(self, state: AgentState) -> dict:
        """执行上一条 AIMessage 中的全部工具调用。

        包含与 AgentLoop 相同的防爆检测：警告跳过执行，熔断直接结束本轮。
        """
        last = state["messages"][-1]
        tool_calls = list(getattr(last, "tool_calls", None) or [])
        history = list(state.get("tool_history", []))
        outputs: list[AnyMessage] = []

        for index, tc in enumerate(tool_calls):
            name = tc["name"]
            args = tc.get("args") or {}
            args_json = json.dumps(args, ensure_ascii=False)
            signature = f"{name}:{args_json}"
            count = history.count(signature)
            # 每次都记录签名：若警告后不再计数，count 会永远停在警告阈值，
            # 熔断阈值就永远不可达（v1 的 AgentLoop 就是这个 bug）
            history.append(signature)

            # 取消/预算检查点：半批工具调用之间也要能停下来
            if self._turn is not None:
                self._turn.check()

            await self._emit("tool", {"name": name, "arguments": args_json})

            if count >= self.FUSE_THRESHOLD:
                message = (
                    f"检测到工具 '{name}' 重复调用已达熔断阈值"
                    f"（{self.FUSE_THRESHOLD}次），已自动终止执行。请尝试其他方案。"
                )
                outputs.append(ToolMessage(content=message, tool_call_id=tc["id"]))
                # 为剩余的 tool_call 补齐结果，避免留下悬空的 tool_calls
                for rest in tool_calls[index + 1:]:
                    outputs.append(
                        ToolMessage(
                            content="未执行：触发熔断",
                            tool_call_id=rest["id"],
                        )
                    )
                outputs.append(AIMessage(content=message))
                return {
                    "messages": outputs,
                    "tool_history": history,
                    "fused": True,
                }

            if count >= self.WARNING_THRESHOLD:
                outputs.append(
                    ToolMessage(
                        content=(
                            f"系统警告：工具 '{name}' 重复调用已达 "
                            f"{self.WARNING_THRESHOLD} 次，请检查是否有循环调用问题。"
                        ),
                        tool_call_id=tc["id"],
                    )
                )
                continue

            # 放行：需要人工确认的先问（策略与 native 循环完全一致——问工具自己）
            if not await self._confirm_if_needed(name, args):
                outputs.append(ToolMessage(
                    content="用户拒绝执行该操作（未执行）",
                    tool_call_id=tc["id"],
                ))
                continue

            result = await self.tools.execute(name, args)
            preview = result[:200] + "..." if len(result) > 200 else result
            await self._emit("tool_result", {"content": preview})
            outputs.append(ToolMessage(content=result, tool_call_id=tc["id"]))

        if len(history) > self.WINDOW_SIZE:
            history = history[-self.WINDOW_SIZE:]

        return {"messages": outputs, "tool_history": history}

    async def _confirm_if_needed(self, name: str, args: dict) -> bool:
        """需要确认的工具：推事件、挂起等用户点头；返回是否执行。"""
        from agent.turn import PendingConfirm

        turn = getattr(self, "_turn", None)
        if turn is None:
            return True
        tool = self.tools.get(name)
        if tool is None:
            return True
        try:
            reason = tool.requires_confirmation(**args)
        except TypeError:
            reason = None
        except Exception:
            reason = None
        if not reason:
            return True

        await self._emit("confirm_required", {
            "tool": name,
            "arguments": json.dumps(args, ensure_ascii=False),
            "reason": reason,
        })
        return await turn.ask_confirm(PendingConfirm(name, args, reason))

    async def _limit_reached(self, state: AgentState) -> dict:
        """达到最大迭代次数时的收尾节点。

        为未执行的 tool_calls 补齐 ToolMessage，保证历史仍然合法。
        """
        last = state["messages"][-1]
        outputs: list[AnyMessage] = [
            ToolMessage(
                content="未执行：已达到最大迭代次数",
                tool_call_id=tc["id"],
            )
            for tc in (getattr(last, "tool_calls", None) or [])
        ]
        outputs.append(AIMessage(content="已达到最大迭代次数，任务未完成。"))
        return {"messages": outputs}

    def _route_after_model(self, state: AgentState) -> str:
        """模型节点之后的条件路由。"""
        last = state["messages"][-1]
        if not getattr(last, "tool_calls", None):
            return END
        if state.get("iterations", 0) >= self.max_iterations:
            return "limit"
        return "tools"

    def _route_after_tools(self, state: AgentState) -> str:
        """工具节点之后的条件路由：熔断则结束，否则回到模型。"""
        return END if state.get("fused") else "model"

    # ────────────────────── 辅助 ──────────────────────
    async def _apply_consolidation(
        self, messages: list[AnyMessage]
    ) -> list[AnyMessage]:
        """复用 MemoryConsolidator 做 Token 压缩（它接收 OpenAI 风格 dict）。"""
        as_dicts = [_lc_to_dict(message) for message in messages]
        consolidated = await self.consolidator.maybe_consolidate(as_dicts)
        return [_dict_to_lc(message) for message in consolidated]

    async def _emit(self, kind: str, data: dict) -> None:
        """推送过程事件；没有挂载回调时静默忽略。"""
        handler = getattr(self, "event_handler", None)
        if handler is None:
            return
        try:
            await handler(kind, data)
        except Exception:
            pass
