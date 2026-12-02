"""评测支撑：一个不联网的脚本化 Provider + 若干断言工具。

为什么要脚本化模型：这 15 条用例测的不是「模型聪不聪明」，而是**循环本身**
——熔断会不会补齐回执、取消会不会留下半截历史、预算会不会真的停、确认会不会
卡死。这些行为必须能被确定性复现，否则每次跑出来都不一样，就没法当回归用。

这也是把 RAG 项目里「评测套件」的做法搬过来：不测玄学，只测口径。
"""
from __future__ import annotations

import asyncio
import itertools
import json
import os
from pathlib import Path

from agent.context import ContextBuilder
from agent.loop import AgentLoop
from agent.tools.base import Tool
from agent.tools.registry import ToolRegistry
from agent.turn import Turn, TurnBudget
from providers.base import LLMProvider, LLMResponse, ToolCallRequest
from session.manager import SessionManager


class ScriptedProvider(LLMProvider):
    """按脚本依次返回响应的 Provider。

    - `messages_seen` 保留每次调用看到的 messages，用来断言「喂给模型的历史合法」
    - 传 on_delta 时按 8 字符切块回调，模拟流式
    """

    def __init__(self, script: list[LLMResponse], chunk: int = 8) -> None:
        self.script = list(script)
        self.chunk = chunk
        self.messages_seen: list[list[dict]] = []
        self.calls = 0

    async def chat(self, messages, tools=None, model=None, on_delta=None):
        self.calls += 1
        self.messages_seen.append([dict(m) for m in messages])
        if not self.script:
            return LLMResponse(content="（脚本已用尽）", tool_calls=[], finish_reason="stop")
        response = self.script.pop(0)
        if on_delta is not None and response.content:
            for i in range(0, len(response.content), self.chunk):
                await on_delta(response.content[i:i + self.chunk])
                await asyncio.sleep(0)
        return response


_SEQ = itertools.count()


def tool_call(name: str, args: dict, call_id: str | None = None) -> LLMResponse:
    """一条「我要调工具」的模型响应。

    id 一律唯一：真实模型每次调用都会给新 id，用同一个 id 复现反而测不出
    「回执配对」这件事（集合语义会把重复 id 吞掉）。
    """
    return LLMResponse(
        content=None,
        tool_calls=[ToolCallRequest(id=call_id or f"call_{name}_{next(_SEQ)}",
                                   name=name, arguments=args)],
        finish_reason="tool_calls",
        usage={"total_tokens": 100},
    )


def answer(text: str, tokens: int = 50) -> LLMResponse:
    """一条「我答完了」的模型响应。"""
    return LLMResponse(content=text, tool_calls=[], finish_reason="stop",
                       usage={"total_tokens": tokens})


class NoopTool(Tool):
    """什么都不做，只回一个固定串——用于测循环，不测业务。"""

    def __init__(self, name: str = "noop", result: str = "ok") -> None:
        self._name = name
        self._result = result

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return "测试用工具"

    @property
    def parameters(self) -> dict:
        return {"type": "object", "properties": {"x": {"type": "string"}}, "required": []}

    async def execute(self, **kwargs) -> str:
        return self._result


class CancellingTool(Tool):
    """执行时取消当前 turn，用来验证「取消后历史是否合法」。"""

    def __init__(self) -> None:
        self.turn: Turn | None = None

    @property
    def name(self) -> str:
        return "cancel_now"

    @property
    def description(self) -> str:
        return "测试用：执行即取消"

    @property
    def parameters(self) -> dict:
        return {"type": "object", "properties": {}}

    async def execute(self, **kwargs) -> str:
        if self.turn is not None:
            self.turn.cancel("测试取消")
        return "已取消"


def make_loop(tmp: Path, script: list[LLMResponse], tools: list[Tool] | None = None,
              session_key: str = "test:1", max_iterations: int = 8,
              token_budget: int = 0, consolidator=None) -> tuple[AgentLoop, ScriptedProvider]:
    """在临时目录里装配一个 AgentLoop（不联网、不读真实 key）。"""
    workspace = tmp
    (workspace / "workspace" / "sessions").mkdir(parents=True, exist_ok=True)
    (workspace / "identity.md").write_text("你是测试助手。", encoding="utf-8")

    provider = ScriptedProvider(script)
    registry = ToolRegistry()
    for tool in (tools or [NoopTool()]):
        registry.register(tool)

    context = ContextBuilder(workspace=str(workspace), identity_file="identity.md")
    sessions = SessionManager(sessions_dir=str(workspace / "workspace" / "sessions"))
    loop = AgentLoop(
        provider=provider,
        tools=registry,
        context=context,
        session_manager=sessions,
        session_key=session_key,
        max_iterations=max_iterations,
    )
    loop.consolidator = consolidator
    return loop, provider


def make_turn(loop: AgentLoop, max_tokens: int = 0, max_seconds: float = 0.0,
              stream: bool = False, confirm_timeout: float = 2.0) -> Turn:
    turn = Turn(loop.session_key, stream=stream, confirm_timeout=confirm_timeout)
    turn.budget = TurnBudget(max_tokens=max_tokens, max_seconds=max_seconds)
    return turn


def read_session(loop: AgentLoop) -> list[dict]:
    """读回落盘的历史（这才是「下一次加载会看到什么」的真相）。"""
    path = Path(loop.session_manager.sessions_dir) / f"{loop.session_key.replace(':', '_')}.jsonl"
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        msg.pop("timestamp", None)
        out.append(msg)
    return out


def assert_history_legal(messages: list[dict], where: str = "") -> None:
    """每条 tool_calls 都必须有对应的 tool 回执，且数量一致。

    这是 P0 的判据：悬空调用会让下一次请求直接 400，而且重启也不会自愈。
    """
    pending: set[str] = set()
    for msg in messages:
        role = msg.get("role")
        if role == "assistant":
            for tc in msg.get("tool_calls") or []:
                pending.add(tc["id"])
        elif role == "tool":
            tool_call_id = msg.get("tool_call_id")
            assert tool_call_id in pending, f"{where}: 出现了没有对应 tool_calls 的 tool 消息 {tool_call_id}"
            pending.discard(tool_call_id)
    assert not pending, f"{where}: 存在悬空 tool_calls（缺回执）：{pending}"


def collect(loop: AgentLoop) -> list[tuple[str, dict]]:
    """挂一个事件收集器，返回 (kind, data) 列表（同步追加，不阻塞）。"""
    events: list[tuple[str, dict]] = []

    async def handler(kind: str, data: dict) -> None:
        events.append((kind, data))

    loop.event_handler = handler
    return events


def tmp_workspace(base: Path, name: str) -> Path:
    path = base / name
    os.makedirs(path, exist_ok=True)
    return path
