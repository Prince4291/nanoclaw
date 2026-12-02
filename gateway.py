"""Gateway 模块，负责协调消息总线、渠道和 Agent 实例。

网关是「一条消息的生命周期」的负责人，所以四件事都在这里收口：

    超时   —— 单条消息的总时长上限。超了先请求优雅取消（Turn.cancel），
              再给 5 秒收尾；还不停才硬杀 task。
    取消   —— 真正的「停止」按钮走 ControlPlane 旁路，直接给当前 Turn 发信号。
    追踪   —— 每个 turn 一个 TraceRecorder，事件既推前端也落盘。
    预算   —— TurnBudget 的 token 上限；用量由 provider 回传，逐次累加。

超时这块特别说明一下：上一版没有任务级超时，而模型调用也没有超时，
配合单消费者循环，一次挂住就是全站静默卡死。现在两道都有——单次调用 60s
（provider 层）、单条消息 180s（这里）。
"""
from __future__ import annotations

import asyncio
import time
from contextlib import suppress
from typing import Callable

from agent.control import ControlPlane
from agent.trace import TraceRecorder
from agent.turn import Turn, TurnBudget
from bus import InboundMessage, MessageBus, OutboundMessage
from channels import Channel


class Gateway:
    """网关类，协调消息路由和 Agent 生命周期。"""

    def __init__(
        self,
        bus: MessageBus,
        channels: list[Channel],
        agent_factory: Callable[[str], object],
        control: ControlPlane | None = None,
        task_timeout: float = 180.0,
        token_budget: int = 0,
        stream: bool = True,
        trace_dir: str | None = None,
        trace_enabled: bool = True,
        confirm_timeout: float = 120.0,
    ):
        self.bus = bus
        self.channels = channels
        self.agent_factory = agent_factory
        self.control = control or ControlPlane()
        self.task_timeout = task_timeout
        self.token_budget = token_budget
        self.stream = stream
        self.trace_dir = trace_dir
        self.trace_enabled = trace_enabled and bool(trace_dir)
        self.confirm_timeout = confirm_timeout
        # 超时后的「温柔收尾」窗口：先让 turn 自己停，停了这么久还不停才硬杀
        self.grace_seconds = 5.0

        # 内部状态
        self._agents: dict[str, object] = {}          # 按 session_key 缓存 Agent
        self._tasks: dict[str, asyncio.Task] = {}     # 正在跑的任务，供硬杀
        self._channel_map: dict[str, Channel] = {ch.name: ch for ch in channels}

    # ────────────────────────── 生命周期 ──────────────────────────
    async def run(self) -> None:
        """启动网关，并发运行所有渠道和消息处理循环。"""
        tasks = [asyncio.create_task(channel.start()) for channel in self.channels]
        tasks.append(asyncio.create_task(self._process_inbound()))
        tasks.append(asyncio.create_task(self._dispatch_outbound()))

        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                if not task.cancelled():
                    exc = task.exception()
                    if exc is not None:
                        print(f"[Gateway] 渠道任务异常结束: {exc}")
        except asyncio.CancelledError:
            pass
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self.shutdown()

    # ────────────────────────── 入站 ──────────────────────────
    async def _process_inbound(self) -> None:
        while True:
            try:
                msg = await self.bus.consume_inbound()
                await self._handle_message(msg)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 —— 单条消息出错不能拖垮循环
                print(f"[Gateway] 入站处理异常: {e}")

    async def _handle_message(self, msg: InboundMessage) -> None:
        """处理一条入站消息：建 Turn → 挂事件链 → 跑（带超时）→ 回写。"""
        session_key = f"{msg.channel}:{msg.sender_id}"
        agent = self._agents.get(session_key)
        if agent is None:
            agent = self.agent_factory(session_key)
            self._agents[session_key] = agent

        turn = self._make_turn(session_key)
        recorder = turn.trace
        # 排队时长：从入队到真正开始跑。这个数大的时候，慢的是队列不是模型。
        queue_ms = int((time.monotonic() - (msg.created_at or time.monotonic())) * 1000)
        self.control.attach(turn)

        channel = self._channel_map.get(msg.channel)
        sink = None
        make_sink = getattr(channel, "make_event_sink", None)
        if make_sink is not None:
            sink = make_sink(msg.chat_id)
        agent.event_handler = self._event_chain(sink, recorder)
        if recorder is not None:
            recorder.event("queue", {"ms": queue_ms, "channel": msg.channel})

        task = asyncio.create_task(agent.run(msg.content, turn=turn))
        self._tasks[session_key] = task
        try:
            response = await self._await_with_timeout(task, turn)
        except asyncio.CancelledError:
            # 只有网关自己被取消（关服务）才走这里
            turn.cancel("服务正在关闭")
            with suppress(Exception):
                await asyncio.wait_for(task, timeout=3)
            raise
        finally:
            self._tasks.pop(session_key, None)
            agent.event_handler = None
            self.control.detach(turn)
            if recorder is not None:
                recorder.finish(turn.outcome, {
                    "tokens": turn.budget.tokens_used,
                    "elapsed": round(turn.budget.elapsed, 2),
                })

        await self.bus.publish_outbound(OutboundMessage(
            channel=msg.channel,
            chat_id=msg.chat_id,
            content=response,
        ))

    async def _await_with_timeout(self, task: asyncio.Task, turn: Turn) -> str:
        """等任务完成；超时先温柔劝退，再硬杀。

        这里用 `asyncio.wait` 而不是 `wait_for`：`wait_for` 超时会**直接取消**
        被等待的任务，而我们需要先让 turn 自己看到取消信号、把历史收干净
        （补 tool 回执），再决定要不要硬杀。用 wait 才能把「劝退」和「杀」
        分成两步。
        """
        done, _ = await asyncio.wait({task}, timeout=self.task_timeout)
        if done:
            return self._task_result(task)

        turn.cancel(f"超过 {self.task_timeout:.0f} 秒未完成")
        done, _ = await asyncio.wait({task}, timeout=self.grace_seconds)
        if done:
            return self._task_result(task)

        task.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await asyncio.wait({task}, timeout=2)
        return f"任务超时（{self.task_timeout:.0f}s），已终止。"

    def _task_result(self, task: asyncio.Task) -> str:
        """取任务结果；任务本身被取消/抛错都翻译成人话。"""
        if task.cancelled():
            return "已停止。"
        try:
            return task.result()
        except asyncio.CancelledError:
            return "已停止。"
        except Exception as e:  # noqa: BLE001
            return f"抱歉，处理消息时发生错误：{e}"

    def _make_turn(self, session_key: str) -> Turn:
        recorder = None
        turn = Turn(
            session_key=session_key,
            stream=self.stream,
            confirm_timeout=self.confirm_timeout,
        )
        if self.trace_enabled and self.trace_dir:
            recorder = TraceRecorder(self.trace_dir, session_key, turn.turn_id)
        turn.budget = TurnBudget(max_tokens=self.token_budget,
                                 max_seconds=self.task_timeout)
        turn.trace = recorder
        return turn

    def _event_chain(self, sink, recorder):
        """一个事件同时喂给 trace 和渠道。

        turn_end 不重复记：它由 recorder.finish() 统一写，避免同一个结束点两份记录。
        """
        async def handler(kind: str, data: dict) -> None:
            if recorder is not None and kind != "turn_end":
                recorder.event(kind, data)
            if sink is not None:
                await sink(kind, data)
        return handler

    # ────────────────────────── 出站 ──────────────────────────
    async def _dispatch_outbound(self) -> None:
        while True:
            try:
                msg = await self.bus.consume_outbound()
                channel = self._channel_map.get(msg.channel)
                if channel is None:
                    print(f"[Gateway] 未找到渠道: {msg.channel}")
                    continue
                await channel.send(msg)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                print(f"[Gateway] 出站分发异常: {e}")

    # ────────────────────────── 状态 / 关闭 ──────────────────────────
    def status(self, session_key: str) -> dict | None:
        """当前会话的运行状态（前端/CLI 用来显示「正在跑 / 等待确认」）。"""
        return self.control.snapshot(session_key)

    async def shutdown(self) -> None:
        """关闭网关：停渠道、杀任务、清缓存。"""
        for session_key, task in list(self._tasks.items()):
            turn = self.control.get(session_key)
            if turn is not None:
                turn.cancel("服务关闭")
            task.cancel()

        for channel in self.channels:
            try:
                await channel.stop()
            except Exception as e:  # noqa: BLE001
                print(f"[Gateway] 停止渠道 {channel.name} 时出错: {e}")

        self._agents.clear()
        self._tasks.clear()
