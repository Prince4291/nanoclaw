"""Agent 主循环模块。

一次 `run()` 的生命周期里只有四件事，其余都是它们的组合：

    1. 调模型（可流式）
    2. 执行工具（可能要先确认）
    3. 把结果回灌
    4. **无论从哪条路退出，历史都必须是合法的**

第 4 条是这一版重写的核心。上一版有三处会在退出时留下「assistant 带 tool_calls、
却没有对应 tool 消息」的半截历史——熔断、超轮次、异常。这种历史一旦落盘，下一次
加载就会被接口直接判 400，而且重启也好不了，只能删会话文件。所以这一版把
「补齐未执行的调用」收成一个 `_settle()`，所有退出路径（正常、熔断、取消、
预算耗尽、异常）都必须先过它。

顺带修掉的第二个问题：会话历史原来有两条写路径（`save_message` 写文件、
`_save_to_history` 写内存镜像），而镜像靠一次切片推断新增消息——压缩一旦发生，
切片就失效，内存从此不再增长，表现是「聊久了它突然忘事，重启又好了」。
现在只有一条写路径：`_persist()` 同时写文件和内存。
"""
from __future__ import annotations

import json
import time

from agent.turn import (
    PendingConfirm,
    Turn,
    TurnCancelled,
    TurnExceeded,
    is_confirm,
    is_deny,
)
from agent.tools.registry import ToolRegistry
from agent.context import ContextBuilder
from session.manager import SessionManager


class _PendingAction:
    """已经摆给用户、等确认的一次工具调用。

    比 PendingConfirm 多带一个 tool_call_id：确认结果是作为那条 tool_calls 的
    **结果**回填的，不是当新消息发出去。这样历史才闭合。
    """

    __slots__ = ("tool", "arguments", "reason", "tool_call_id")

    def __init__(self, tool: str, arguments: dict, reason: str, tool_call_id: str) -> None:
        self.tool = tool
        self.arguments = arguments
        self.reason = reason
        self.tool_call_id = tool_call_id


class _ToolCall:
    """把一条已收集的调用重新包成 tc 的形状，供确认后重放。"""

    __slots__ = ("id", "name", "arguments")

    def __init__(self, tool_call_id: str, name: str, arguments: dict) -> None:
        self.id = tool_call_id
        self.name = name
        self.arguments = arguments


class AgentLoop:
    """Agent 执行循环

    管理 LLM 与工具之间的交互循环，包含防爆检测、预算、取消与确认。
    """

    # 防爆阈值常量
    FUSE_THRESHOLD = 20      # 熔断阈值
    WARNING_THRESHOLD = 10   # 警告阈值
    WINDOW_SIZE = 30         # 滑动窗口大小

    def __init__(
        self,
        provider,
        tools: ToolRegistry,
        context: ContextBuilder,
        session_manager: SessionManager,
        session_key: str = "cli:direct",
        model: str | None = None,
        max_iterations: int = 32,
        confirm_enabled: bool = True,
        history_window: int = 0,
    ):
        self.provider = provider
        self.tools = tools
        self.context = context
        self.session_manager = session_manager
        self.session_key = session_key
        self.model = model
        self.max_iterations = max_iterations
        self.confirm_enabled = confirm_enabled
        self.history_window = history_window

        # 内部状态
        self._tool_call_history: list[str] = []   # 滑动窗口
        self._session_history: list[dict] = []    # 对话历史（与磁盘一致）
        self.consolidator = None                  # 上下文压缩器
        self.event_handler = None                 # 过程事件回调
        self._turn: Turn | None = None            # 当前 turn（供外部查询状态）
        self._pending: _PendingAction | None = None

        # 从持久化恢复历史
        self._session_history = self.session_manager.get_history(self.session_key)

    # ────────────────────────── 对外接口 ──────────────────────────
    @property
    def pending_confirm(self) -> dict | None:
        """给渠道/前端看：现在是不是有一个动作在等我点头。"""
        if self._pending is None:
            return None
        return {
            "tool": self._pending.tool,
            "arguments": json.dumps(self._pending.arguments, ensure_ascii=False),
            "reason": self._pending.reason,
        }

    async def run(self, user_message: str, turn: Turn | None = None) -> str:
        """执行一轮对话。

        Args:
            user_message: 用户输入
            turn: 本轮的执行上下文（预算/取消/确认/trace）。不传则自建一个
                无预算的，方便单测和 CLI 复用。
        """
        turn = turn or Turn(self.session_key)
        self._turn = turn
        try:
            return await self._run(user_message, turn)
        except TurnCancelled as exc:
            turn.outcome = "cancelled"
            await self._emit("cancelled", {"reason": exc.reason})
            return f"已停止：{exc.reason}"
        except TurnExceeded as exc:
            turn.outcome = "budget"
            await self._emit("budget_exceeded", {"reason": exc.reason})
            return f"已停止：{exc.reason}。可以让我接着做，或者换个说法缩小范围。"
        except Exception as exc:  # noqa: BLE001 —— 兜底：任何异常都要落成一句人话
            turn.outcome = "error"
            await self._emit("error", {"message": str(exc)})
            return f"抱歉，处理消息时发生错误：{exc}"
        finally:
            if turn.outcome == "running":
                turn.outcome = "ok"
            await self._emit("turn_end", {
                "turn_id": turn.turn_id,
                "outcome": turn.outcome,
                "tokens": turn.budget.tokens_used,
                "elapsed": round(turn.budget.elapsed, 2),
            })

    def clear_history(self) -> None:
        """清空对话历史、工具调用历史和待确认动作。"""
        self._tool_call_history.clear()
        self._session_history.clear()
        self._pending = None
        self.session_manager.clear(self.session_key)

    # ────────────────────────── 主流程 ──────────────────────────
    async def _run(self, user_message: str, turn: Turn) -> str:
        # 只带最近 N 条历史：不加窗的话，聊得越久 prompt 越长、首字越慢，
        # 而且每次都会多触发一次「生成摘要」的模型调用。
        messages = self.context.build_messages(
            history=self._session_history,
            max_messages=self.history_window,
        )

        resumed = await self._resume_pending(user_message, messages, turn)
        if resumed is None:
            # 有待确认动作但用户没说确认/取消：不往下跑，先问清楚
            return "还有一个操作在等你确认（回复「确认」或「取消」）。"
        if not resumed:
            self._persist({"role": "user", "content": user_message})
            messages.append({"role": "user", "content": user_message})

        for _ in range(self.max_iterations):
            turn.check()

            if self.consolidator is not None:
                messages = await self.consolidator.maybe_consolidate(messages)

            on_delta = self._delta_emitter() if turn.stream else None
            started = time.monotonic()
            first_token_at: list[float] = []

            async def timed_delta(text: str) -> None:
                # 记下「首字延迟」：它和「总耗时」是两件不同的体验问题
                if not first_token_at:
                    first_token_at.append(time.monotonic())
                if on_delta is not None:
                    await on_delta(text)

            response = await self.provider.chat(
                messages=messages,
                tools=self.tools.get_definitions(),
                model=self.model,
                on_delta=timed_delta if on_delta is not None else None,
            )
            elapsed_ms = int((time.monotonic() - started) * 1000)
            turn.budget.add_usage(response.usage)
            await self._emit("llm_call", {
                "ms": elapsed_ms,
                "ttft_ms": int((first_token_at[0] - started) * 1000) if first_token_at else None,
                "tokens": response.usage.get("total_tokens") if response.usage else None,
                "tool_calls": len(response.tool_calls),
                "messages": len(messages),
            })

            if response.finish_reason == "error":
                turn.outcome = "error"
                await self._emit("error", {"message": response.content or ""})
                return response.content or "抱歉，模型调用失败，请稍后重试。"

            if not response.has_tool_calls:
                content = response.content or ""
                self._persist({"role": "assistant", "content": content})
                return content

            # 有工具调用：先落 assistant（含 tool_calls），再逐个执行
            assistant_msg = self._build_assistant_message(response)
            self._persist(assistant_msg)
            messages.append(assistant_msg)
            await self._emit_thinking(response)

            done_ids: set[str] = set()
            try:
                for tc in response.tool_calls:
                    turn.check()
                    args_json = json.dumps(tc.arguments, ensure_ascii=False)
                    await self._emit("tool", {"name": tc.name, "arguments": args_json})

                    verdict = self._check_tool_loop(tc.name, args_json)
                    if verdict and verdict[0] == "fuse":
                        self._settle(messages, response.tool_calls, done_ids,
                                     "未执行：触发熔断")
                        turn.outcome = "fused"
                        return verdict[1]
                    if verdict and verdict[0] == "warn":
                        self._append_tool(messages, tc.id, f"系统警告：{verdict[1]}")
                        done_ids.add(tc.id)
                        continue

                    result = await self._execute_with_confirm(tc, turn)
                    self._append_tool(messages, tc.id, result)
                    done_ids.add(tc.id)
                    preview = result[:200] + "..." if len(result) > 200 else result
                    await self._emit("tool_result", {"content": preview})
            except (TurnCancelled, TurnExceeded):
                # 取消/超预算发生在半批工具调用之间时，同样要补齐，
                # 否则这一轮就以「悬空 tool_calls」收场。
                self._settle(messages, response.tool_calls, done_ids,
                             "未执行：任务已终止")
                raise

        turn.outcome = "limit"
        return "已达到最大迭代次数，任务未完成。"

    # ────────────────────────── 确认 ──────────────────────────
    async def _resume_pending(self, user_message: str, messages: list[dict], turn: Turn):
        """处理上一次留下的待确认动作。

        Returns:
            None  —— 有待确认但这句话既不是确认也不是取消（调用方去提示用户）
            True  —— 已按这句话处理完待确认动作（继续往下跑）
            False —— 本来就没有待确认动作（正常新消息）
        """
        if self._pending is None:
            return False

        action, self._pending = self._pending, None
        if is_confirm(user_message):
            result = await self._execute_with_confirm(
                _ToolCall(action.tool_call_id, action.tool, action.arguments),
                turn, skip_confirm=True,
            )
            self._append_tool(messages, action.tool_call_id, result)
            return True
        if is_deny(user_message):
            self._append_tool(messages, action.tool_call_id, "用户已拒绝执行该操作")
            return True

        self._pending = action
        return None

    async def _execute_with_confirm(self, tc, turn: Turn, skip_confirm: bool = False) -> str:
        """执行工具；需要确认的会挂起等待用户点头。

        确认在**同一个 turn 内**完成（await 一个 future），所以永远不会出现
        「assistant 落了盘、tool 结果还没来」这种中间态。
        """
        if not skip_confirm and self.confirm_enabled:
            reason = self._confirm_reason(tc)
            if reason:
                # 记下来：如果用户下一句不是确认/取消，这一轮就此打住，
                # 等他明确表态（_pending 在下次 run 开头被 _resume_pending 捡起）。
                self._pending = _PendingAction(tc.name, tc.arguments, reason, tc.id)
                await self._emit("confirm_required", {
                    "tool": tc.name,
                    "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                    "reason": reason,
                })
                ok = await turn.ask_confirm(PendingConfirm(tc.name, tc.arguments, reason))
                if not ok:
                    self._pending = None
                    return "用户拒绝执行该操作（未执行）"
                self._pending = None
        return await self.tools.execute(tc.name, tc.arguments)

    def _confirm_reason(self, tc) -> str | None:
        """问工具要不要确认。工具自己最清楚，循环只负责问。"""
        tool = self.tools.get(tc.name)
        if tool is None:
            return None
        try:
            return tool.requires_confirmation(**tc.arguments)
        except TypeError:
            # 工具实现了 requires_confirmation 但参数名对不上：宁可不确认，
            # 也不要把「参数不匹配」变成「每次执行都卡住」。
            return None
        except Exception:
            return None

    # ────────────────────────── 历史 ──────────────────────────
    def _persist(self, message: dict) -> None:
        """唯一的写路径：磁盘与内存镜像一起写。

        两条写路径是上一版的病根——镜像靠切片推断新增，压缩后切片失效，
        内存从此与磁盘分叉，表现是「聊久了突然忘事」。
        """
        self.session_manager.save_message(self.session_key, message)
        self._session_history.append(message)

    def _append_tool(self, messages: list[dict], tool_call_id: str, content: str) -> None:
        """追加一条 tool 结果（同时落盘），保证 tool_calls 有对应回执。"""
        msg = {"role": "tool", "tool_call_id": tool_call_id, "content": content}
        self._persist(msg)
        messages.append(msg)

    def _settle(self, messages: list[dict], tool_calls, done_ids: set[str], reason: str) -> None:
        """给所有还没回执的 tool_call 补一条「未执行」。

        这是 P0：不补，历史就不合法，下一次加载直接 400，且重启也无法自愈。
        所有退出路径都要过这里。
        """
        for tc in tool_calls:
            if tc.id in done_ids:
                continue
            self._append_tool(messages, tc.id, reason)
            done_ids.add(tc.id)

    # ────────────────────────── 防爆 ──────────────────────────
    def _check_tool_loop(self, tool_name: str, tool_args_json: str) -> tuple[str, str] | None:
        """防爆检测。

        Returns:
            ("fuse" | "warn", 说明) 或 None（放行）。

        注意：**计数先加、再做判断**。上一版只在放行时才记录签名，警告分支直接
        返回，于是 count 永远停在警告阈值，熔断阈值（20）永远达不到——安全网
        看着在，其实没接上。
        """
        signature = f"{tool_name}:{tool_args_json}"
        count = self._tool_call_history.count(signature)

        self._tool_call_history.append(signature)
        if len(self._tool_call_history) > self.WINDOW_SIZE:
            self._tool_call_history.pop(0)

        if count >= self.FUSE_THRESHOLD:
            return ("fuse", f"检测到工具 '{tool_name}' 重复调用已达熔断阈值"
                            f"（{self.FUSE_THRESHOLD}次），已自动终止执行。请尝试其他方案。")
        if count >= self.WARNING_THRESHOLD:
            return ("warn", f"工具 '{tool_name}' 重复调用已达 {self.WARNING_THRESHOLD} 次，"
                            f"请检查是否有循环调用问题。")
        return None

    # ────────────────────────── 模型消息组装 ──────────────────────────
    def _build_assistant_message(self, response) -> dict:
        """构建 assistant 消息（含 tool_calls）。

        严格按 OpenAI 格式：`tool_calls` 在顶层、`arguments` 是字符串、
        `reasoning_content` 也在顶层（不能塞进 tool_calls 里）。
        """
        assistant_msg: dict = {
            "role": "assistant",
            "content": response.content,
        }
        tool_calls = []
        for tc in response.tool_calls:
            tool_calls.append({
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                },
            })
        if tool_calls:
            assistant_msg["tool_calls"] = tool_calls

        reasoning = next((tc.reasoning_content for tc in response.tool_calls
                          if tc.reasoning_content), None)
        if reasoning:
            assistant_msg["reasoning_content"] = reasoning
        return assistant_msg

    async def _emit_thinking(self, response) -> None:
        """把模型这一轮的思考推给前端（有工具调用时才推，避免刷屏）。"""
        reasoning = next((tc.reasoning_content for tc in response.tool_calls
                          if tc.reasoning_content), None)
        if not reasoning:
            return
        preview = reasoning[:300] + "..." if len(reasoning) > 300 else reasoning
        await self._emit("thinking", {"content": preview})

    # ────────────────────────── 事件 ──────────────────────────
    def _delta_emitter(self):
        """流式正文增量 → 前端事件。"""
        async def emit(text: str) -> None:
            await self._emit("assistant_delta", {"content": text})
        return emit

    async def _emit(self, kind: str, data: dict) -> None:
        """推送过程事件（没有挂回调时静默忽略）。"""
        handler = getattr(self, "event_handler", None)
        if handler is None:
            return
        try:
            await handler(kind, data)
        except Exception:
            # 前端断开不该打断 Agent 执行
            pass
