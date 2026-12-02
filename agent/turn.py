"""Turn 模块：一条用户消息的「执行上下文」。

一个 Turn 承载四件与「这一次请求」绑定的事，它们都属于生命周期管理，
不该散落在循环里各自维护：

    budget   —— 这次请求能花多少 token / 多少秒（超了就优雅收尾，不是硬杀）
    cancel   —— 用户按了停止；循环在检查点抛出 TurnCancelled
    confirm  —— 危险动作等待人工确认（确认/拒绝在同一个 Turn 内解决，
                所以永远不会出现「assistant 带 tool_calls、却缺 tool 消息」的
                半截历史——那是上一版最伤的 bug）
    trace    —— 这次请求的事件记录器（可回放）

为什么要单独一层：AgentLoop 和 LangGraphAgent 是两个引擎，但「这次请求
能不能继续跑」是引擎无关的。把判断放在 Turn 上，两个引擎都只调
`turn.check()`，不用各写一份。
"""
from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field


class TurnCancelled(Exception):
    """用户主动取消（或系统超时后请求优雅退出）。"""

    def __init__(self, reason: str = "用户取消") -> None:
        super().__init__(reason)
        self.reason = reason


class TurnExceeded(Exception):
    """预算耗尽（token 或时长）。"""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


# 确认 / 拒绝的词表。只认短句，避免把「确认一下这个药的禁忌」这种正常提问
# 当成对上一个操作的确认。
CONFIRM_WORDS = {
    "确认", "确认执行", "执行", "可以", "好", "好的", "行", "继续",
    "y", "yes", "ok", "okay", "confirm",
}
DENY_WORDS = {
    "取消", "不", "不要", "不用", "停止", "算了", "别",
    "n", "no", "stop", "cancel",
}
STOP_WORDS = {"/stop", "停止", "中断", "取消任务"}


def is_confirm(text: str) -> bool:
    """这句话是不是对「待确认操作」的同意。"""
    return (text or "").strip().lower() in CONFIRM_WORDS


def is_deny(text: str) -> bool:
    """这句话是不是对「待确认操作」的拒绝。"""
    return (text or "").strip().lower() in DENY_WORDS


def is_stop(text: str) -> bool:
    """这句话是不是「停掉当前任务」。"""
    return (text or "").strip().lower() in STOP_WORDS


@dataclass
class PendingConfirm:
    """一个等待人工确认的工具调用。"""

    tool: str
    arguments: dict
    reason: str

    def preview(self, limit: int = 200) -> str:
        """给用户看的一行摘要。"""
        args = ", ".join(f"{k}={v!r}" for k, v in self.arguments.items())
        text = f"{self.tool}({args})"
        return text if len(text) <= limit else text[:limit] + "..."


@dataclass
class TurnBudget:
    """一次请求的预算。0 表示不限。"""

    max_tokens: int = 0
    max_seconds: float = 0.0
    tokens_used: int = 0
    started: float = field(default_factory=time.monotonic)

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self.started

    def add_usage(self, usage: dict | None) -> None:
        """把一次模型调用的用量记进来（provider 返回的 usage 直接透传）。"""
        if not usage:
            return
        total = usage.get("total_tokens")
        if total is None:
            total = (usage.get("prompt_tokens") or 0) + (usage.get("completion_tokens") or 0)
        try:
            self.tokens_used += int(total or 0)
        except (TypeError, ValueError):
            pass

    def exceeded(self) -> str | None:
        """超预算的原因；没超返回 None。"""
        if self.max_tokens and self.tokens_used >= self.max_tokens:
            return f"token 预算已用尽（{self.tokens_used}/{self.max_tokens}）"
        if self.max_seconds and self.elapsed >= self.max_seconds:
            return f"耗时超过预算（{self.elapsed:.0f}s/{self.max_seconds:.0f}s）"
        return None


class Turn:
    """一条用户消息的执行上下文。"""

    def __init__(
        self,
        session_key: str,
        budget: TurnBudget | None = None,
        trace=None,
        stream: bool = False,
        confirm_timeout: float = 300.0,
    ) -> None:
        self.turn_id = uuid.uuid4().hex[:12]
        self.session_key = session_key
        self.budget = budget or TurnBudget()
        self.trace = trace          # TraceRecorder | None
        self.stream = stream
        self.confirm_timeout = confirm_timeout
        self.pending: PendingConfirm | None = None
        self.outcome = "running"    # running | ok | cancelled | budget | fused | limit | error
        self._cancel_event: asyncio.Event | None = None
        self._confirm_future: asyncio.Future | None = None

    # ────────────────── 取消 ──────────────────
    @property
    def cancelled(self) -> bool:
        return self._cancel_event is not None and self._cancel_event.is_set()

    def cancel(self, reason: str = "用户取消") -> None:
        """请求取消。事件对象惰性创建（必须在事件循环里才安全）。"""
        if self._cancel_event is None:
            self._cancel_event = asyncio.Event()
        self._cancel_event.set()
        self.cancel_reason = reason

    def check(self) -> None:
        """检查点：取消优先于预算，抛出对应异常由 run() 统一收口。"""
        if self.cancelled:
            raise TurnCancelled(getattr(self, "cancel_reason", "用户取消"))
        reason = self.budget.exceeded()
        if reason:
            raise TurnExceeded(reason)

    # ────────────────── 确认 ──────────────────
    async def ask_confirm(self, pending: PendingConfirm) -> bool:
        """挂起等待人工确认；返回 True 表示同意执行。

        超时按「拒绝」处理——宁可少做一个动作，也不能让一个 turn 永远挂着。
        """
        self.pending = pending
        loop = asyncio.get_running_loop()
        self._confirm_future = loop.create_future()
        try:
            return bool(await asyncio.wait_for(self._confirm_future, timeout=self.confirm_timeout))
        except asyncio.TimeoutError:
            return False
        finally:
            self.pending = None
            self._confirm_future = None

    def resolve_confirm(self, ok: bool) -> bool:
        """从渠道侧回填确认结果；没有待确认项时返回 False。"""
        if self.pending is None or self._confirm_future is None or self._confirm_future.done():
            return False
        self._confirm_future.set_result(ok)
        return True

    @property
    def awaiting_confirm(self) -> bool:
        return self.pending is not None

    def snapshot(self) -> dict:
        """给前端/CLI 看的状态摘要。"""
        return {
            "turn_id": self.turn_id,
            "state": "awaiting_confirm" if self.awaiting_confirm else (
                "cancelled" if self.cancelled else self.outcome
            ),
            "tokens": self.budget.tokens_used,
            "elapsed": round(self.budget.elapsed, 1),
            "pending": None if self.pending is None else {
                "tool": self.pending.tool,
                "reason": self.pending.reason,
                "preview": self.pending.preview(),
            },
        }
