"""ControlPlane —— 会话级控制面（取消 / 确认 / 状态查询）。

为什么需要它：网关的入站循环是**单消费者**的，它在 `await agent.run()`
期间收不到新消息。可「停止」和「确认」恰恰只在 run 期间才有意义——
如果它们也走总线，就会排在队列里等这一次跑完，等于永远不生效。

所以控制指令走一条旁路：渠道在把消息投进总线**之前**先问一句
`control.try_handle(session_key, text)`，命中就地处理并直接回一条出站消息。
总线那条路只负责「正常对话」，两者互不阻塞。

这不是把架构搞复杂，而是承认一件事：**在一个长任务里，"打断"和"对话"
是两种不同优先级的东西**，它们不该共用同一条队列。
"""
from __future__ import annotations

from agent.turn import Turn, is_confirm, is_deny, is_stop


class ControlPlane:
    """按 session_key 管理正在运行的 Turn。"""

    def __init__(self) -> None:
        self._turns: dict[str, Turn] = {}

    # ────────────────── 生命周期 ──────────────────
    def attach(self, turn: Turn) -> None:
        """一个 turn 开始跑时登记。同会话有旧 turn 就直接覆盖（新消息视为新任务）。"""
        self._turns[turn.session_key] = turn

    def detach(self, turn: Turn) -> None:
        """只摘自己，避免把同会话后来的 turn 摘掉。"""
        if self._turns.get(turn.session_key) is turn:
            self._turns.pop(turn.session_key, None)

    def get(self, session_key: str) -> Turn | None:
        return self._turns.get(session_key)

    def snapshot(self, session_key: str) -> dict | None:
        turn = self._turns.get(session_key)
        return None if turn is None else turn.snapshot()

    # ────────────────── 拦截 ──────────────────
    def try_handle(self, session_key: str, text: str) -> tuple[bool, str | None]:
        """尝试把一条用户输入当成控制指令处理。

        Returns:
            (是否已处理, 要回给用户的话)。已处理时调用方不要再投总线。
        """
        turn = self._turns.get(session_key)
        if turn is None:
            return False, None

        # 1. 有待确认动作时，只认「确认 / 取消」。别的输入不拦截，
        #    它会走正常对话——但循环那边会发现 pending 未决，提示用户先处理。
        if turn.awaiting_confirm:
            if is_confirm(text):
                turn.resolve_confirm(True)
                return True, "✅ 已确认，继续执行。"
            if is_deny(text):
                turn.resolve_confirm(False)
                return True, "🚫 已拒绝该操作。"
            return False, None

        # 2. 停止
        if is_stop(text):
            turn.cancel("用户请求停止")
            return True, "⏹ 已请求停止，正在收尾…"

        return False, None

    def cancel(self, session_key: str, reason: str = "用户请求停止") -> bool:
        """给不经过文本的调用方（如 HTTP 接口、测试）用。"""
        turn = self._turns.get(session_key)
        if turn is None:
            return False
        turn.cancel(reason)
        return True
