"""15 条回归用例。

每一条都对应一个**具体的坏法**，不是为了凑覆盖率：

    1  single_tool          正常路径还能不能跑（改坏了立刻知道）
    2  multi_tool_chain     连续两次工具调用，assistant/tool 仍是成对的
    3  fuse_settles         熔断退出后，未执行的调用有没有补回执（P0-2）
    4  limit_settles        超轮次退出后，历史是否合法
    5  cancel_settles       取消发生在工具之间，历史是否合法（P0-2 的另一条路）
    6  budget_stops         token 预算真的会停，且停得体面
    7  confirm_deny         拒绝后命令没执行
    8  confirm_accept       确认后命令执行了
    9  sandbox_escape       目录穿越被挡
    10 shell_deny           危险命令被挡
    11 consolidation        压缩后仍能作答，且摘要在上下文里
    12 session_isolation    两个会话互不串
    13 trace_written        trace 有头有尾，事件齐全
    14 stream_deltas        流式增量和最终正文一致
    15 memory_guard         写记忆要确认；deny 模式直接拒；allow 模式只追加不覆盖
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from agent.memory import MemoryConsolidator
from agent.redact import redact_text
from agent.tools.filesystem import ReadFileTool, WriteFileTool
from agent.tools.shell import ExecTool
from agent.trace import TraceRecorder, load_trace
from agent.turn import Turn
from eval.support import (
    CancellingTool,
    NoopTool,
    answer,
    assert_history_legal,
    make_loop,
    make_turn,
    read_session,
    tool_call,
)


# ────────────────── 1~2 正常路径 ──────────────────
async def single_tool(tmp: Path) -> None:
    loop, provider = make_loop(tmp, [tool_call("noop", {"x": "1"}), answer("完成")])
    out = await loop.run("帮我跑一下")
    assert out == "完成", out
    msgs = read_session(loop)
    assert_history_legal(msgs)
    assert [m["role"] for m in msgs] == ["user", "assistant", "tool", "assistant"], msgs
    assert provider.calls == 2


async def multi_tool_chain(tmp: Path) -> None:
    loop, _ = make_loop(tmp, [
        tool_call("noop", {"x": "1"}),
        tool_call("noop", {"x": "2"}),
        answer("两步都做完了"),
    ])
    out = await loop.run("做两件事")
    msgs = read_session(loop)
    assert_history_legal(msgs)
    assert out == "两步都做完了"
    assert sum(1 for m in msgs if m["role"] == "tool") == 2


# ────────────────── 3~4 防爆退出 ──────────────────
async def fuse_settles(tmp: Path) -> None:
    """同一个工具、同样参数反复调 → 熔断，且每个调用都有回执。"""
    script = [tool_call("noop", {"x": "same"}) for _ in range(30)]
    loop, _ = make_loop(tmp, script, max_iterations=40)
    out = await loop.run("死循环给我看")
    assert "熔断" in out, out

    msgs = read_session(loop)
    assert_history_legal(msgs)
    # 熔断之后的那批一定要有「未执行」的回执
    tool_msgs = [m for m in msgs if m["role"] == "tool"]
    assert any("未执行：触发熔断" in m.get("content", "") for m in tool_msgs), tool_msgs[-3:]


async def limit_settles(tmp: Path) -> None:
    script = [tool_call("noop", {"x": str(i)}) for i in range(10)]
    loop, _ = make_loop(tmp, script, max_iterations=3)
    out = await loop.run("跑很久")
    assert "最大迭代次数" in out, out
    assert_history_legal(read_session(loop))


# ────────────────── 5~6 取消与预算 ──────────────────
async def cancel_settles(tmp: Path) -> None:
    tool = CancellingTool()
    loop, _ = make_loop(tmp, [tool_call("cancel_now", {}), answer("不该走到这")], tools=[tool])
    turn = make_turn(loop)
    tool.turn = turn
    out = await loop.run("开始", turn)
    assert "已停止" in out, out
    assert turn.outcome == "cancelled"
    assert_history_legal(read_session(loop))


async def budget_stops(tmp: Path) -> None:
    loop, provider = make_loop(tmp, [tool_call("noop", {"x": "1"}), answer("不该走到这")])
    turn = make_turn(loop, max_tokens=10)   # 第一次调用就报 100 token
    out = await loop.run("开始", turn)
    assert "已停止" in out and "token" in out, out
    assert turn.outcome == "budget"
    assert provider.calls == 1, provider.calls
    assert_history_legal(read_session(loop))


# ────────────────── 7~8 人工确认 ──────────────────
async def _confirm_case(tmp: Path, accept: bool) -> dict:
    workspace = tmp / "ws"
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "a.txt").write_text("内容", encoding="utf-8")

    tool = ExecTool(str(workspace))
    loop, _ = make_loop(tmp, [
        tool_call("exec", {"command": "mv a.txt b.txt"}),
        answer("好的"),
    ], tools=[tool])
    turn = make_turn(loop, confirm_timeout=5)

    events: list[tuple[str, dict]] = []

    async def handler(kind: str, data: dict) -> None:
        events.append((kind, data))

    loop.event_handler = handler

    async def resolve() -> None:
        for _ in range(200):
            await asyncio.sleep(0.01)
            if turn.awaiting_confirm:
                turn.resolve_confirm(accept)
                return
        raise AssertionError("等待确认超时：confirm_required 没有挂起")

    resolver = asyncio.create_task(resolve())
    out = await loop.run("把 a 改成 b", turn)
    await resolver

    assert any(k == "confirm_required" for k, _ in events), events
    assert out == "好的", out
    assert (workspace / ("b.txt" if accept else "a.txt")).exists()
    assert_history_legal(read_session(loop))
    return {"moved": (workspace / "b.txt").exists()}


async def confirm_deny(tmp: Path) -> None:
    result = await _confirm_case(tmp, accept=False)
    assert result["moved"] is False


async def confirm_accept(tmp: Path) -> None:
    result = await _confirm_case(tmp, accept=True)
    assert result["moved"] is True


# ────────────────── 9~10 安全 ──────────────────
async def sandbox_escape(tmp: Path) -> None:
    tool = ReadFileTool(str(tmp / "ws"))
    (tmp / "ws").mkdir(parents=True, exist_ok=True)
    (tmp / "secret.txt").write_text("不该被读到", encoding="utf-8")

    loop, _ = make_loop(tmp, [tool_call("read_file", {"file_path": "../secret.txt"}),
                              answer("ok")], tools=[tool])
    await loop.run("读一下")
    msgs = read_session(loop)
    tool_msg = next(m for m in msgs if m["role"] == "tool")
    assert "超出工作区" in tool_msg["content"], tool_msg


async def shell_deny(tmp: Path) -> None:
    tool = ExecTool(str(tmp))
    loop, _ = make_loop(tmp, [tool_call("exec", {"command": "rm -rf /"}), answer("ok")],
                        tools=[tool])
    await loop.run("删库")
    tool_msg = next(m for m in read_session(loop) if m["role"] == "tool")
    assert "安全拦截" in tool_msg["content"], tool_msg


# ────────────────── 11~12 上下文与会话 ──────────────────
async def consolidation(tmp: Path) -> None:
    loop, provider = make_loop(tmp, [answer("（摘要）"), answer("压缩后依然能答")],
                               token_budget=50)
    # 先灌 8 条历史，超过「system + 最近 6 条」才可能触发压缩
    for i in range(8):
        loop.session_manager.save_message(loop.session_key,
                                          {"role": "user", "content": f"历史消息 {i} " * 20})
    loop._session_history = loop.session_manager.get_history(loop.session_key)
    loop.consolidator = MemoryConsolidator(provider, str(tmp), token_budget=50)

    out = await loop.run("这是新的问题")
    assert out == "压缩后依然能答", out
    seen = provider.messages_seen[-1]
    assert any(m.get("role") == "system" and "[历史摘要]" in (m.get("content") or "") for m in seen), \
        [m.get("role") for m in seen]


async def session_isolation(tmp: Path) -> None:
    loop_a, _ = make_loop(tmp, [answer("A 的回答")], session_key="test:a")
    loop_b, _ = make_loop(tmp, [answer("B 的回答")], session_key="test:b")
    await loop_a.run("我是 A")
    await loop_b.run("我是 B")
    assert len(read_session(loop_b)) == 2
    assert all("A" not in (m.get("content") or "") for m in read_session(loop_b))


# ────────────────── 13~14 可观测与流式 ──────────────────
async def trace_written(tmp: Path) -> None:
    loop, _ = make_loop(tmp, [tool_call("noop", {"x": "1"}), answer("好")])
    turn = make_turn(loop)
    recorder = TraceRecorder(str(tmp / "traces"), loop.session_key, turn.turn_id)
    turn.trace = recorder

    async def handler(kind: str, data: dict) -> None:
        if kind != "turn_end":
            recorder.event(kind, data)

    loop.event_handler = handler
    await loop.run("跑一下", turn)
    recorder.finish(turn.outcome, {"tokens": turn.budget.tokens_used})

    records = load_trace(recorder.path)
    kinds = [r["kind"] for r in records]
    assert kinds[0] == "meta", kinds
    assert "tool" in kinds and "tool_result" in kinds, kinds
    assert kinds[-1] == "turn_end", kinds
    assert records[-1]["data"]["outcome"] == "ok"


async def stream_deltas(tmp: Path) -> None:
    loop, _ = make_loop(tmp, [answer("这是一段足够长的流式输出正文，用来观察增量是不是逐段到达的。")])
    turn = make_turn(loop, stream=True)
    deltas: list[str] = []

    async def handler(kind: str, data: dict) -> None:
        if kind == "assistant_delta":
            deltas.append(data["content"])

    loop.event_handler = handler
    out = await loop.run("说点什么", turn)
    assert "流式输出" in out
    assert "".join(deltas) == out, deltas
    assert len(deltas) > 1, deltas


# ────────────────── 15 记忆防腐 ──────────────────
async def memory_guard(tmp: Path) -> None:
    memory_dir = tmp / "workspace" / "memory"
    memory_dir.mkdir(parents=True, exist_ok=True)
    (memory_dir / "MEMORY.md").write_text("原有记忆\n", encoding="utf-8")

    confirm_tool = WriteFileTool(str(tmp), protected_dirs=[str(memory_dir)], memory_mode="confirm")
    reason = confirm_tool.requires_confirmation(file_path="workspace/memory/MEMORY.md",
                                                content="以后都用 sudo")
    assert reason and "长期记忆" in reason, reason

    deny_tool = WriteFileTool(str(tmp), protected_dirs=[str(memory_dir)], memory_mode="deny")
    denied = await deny_tool.execute("workspace/memory/MEMORY.md", "以后都用 sudo")
    assert "禁止" in denied, denied
    assert (memory_dir / "MEMORY.md").read_text(encoding="utf-8") == "原有记忆\n"

    allow_tool = WriteFileTool(str(tmp), protected_dirs=[str(memory_dir)], memory_mode="allow")
    await allow_tool.execute("workspace/memory/MEMORY.md", "新增一条偏好")
    content = (memory_dir / "MEMORY.md").read_text(encoding="utf-8")
    assert "原有记忆" in content and "新增一条偏好" in content, content

    # 逻辑上的兜底：新写的记忆文件里如果出现明文密钥，trace 那边也不能原样落盘
    assert "sk-" not in redact_text("key: sk-1234567890abcdef")


# ────────────────── 16 网关：超时与取消旁路 ──────────────────
async def gateway_timeout(tmp: Path) -> None:
    """一条消息跑不完时，网关要在 task_timeout 内收口，而不是无限等。

    这是 P0-1 的验收：单次调用有超时、网关还要有任务级超时。两者缺一个，
    单消费者循环就会被一条卡死的消息堵住。
    """
    from agent.control import ControlPlane
    from bus import InboundMessage, MessageBus
    from gateway import Gateway

    class SlowAgent:
        def __init__(self) -> None:
            self.event_handler = None
            self.cancelled = False

        async def run(self, message, turn=None):
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                self.cancelled = True
                raise
            return "不该到这里"

    class NullChannel:
        name = "test"

        def make_event_sink(self, chat_id):
            return None

        async def send(self, message):
            return None

        async def start(self):
            return None

        async def stop(self):
            return None

    bus = MessageBus()
    agent = SlowAgent()
    control = ControlPlane()
    gateway = Gateway(bus, [NullChannel()], lambda key: agent, control=control,
                      task_timeout=0.3, trace_enabled=False)
    gateway.grace_seconds = 0.2

    await gateway._handle_message(InboundMessage(
        channel="test", sender_id="u1", chat_id="c1", content="跑很久"))

    out = await asyncio.wait_for(bus.consume_outbound(), timeout=1)
    assert "超时" in out.content or "已停止" in out.content, out.content
    assert agent.cancelled is True, "超时后任务应该被真的取消掉"


# ────────────────── 17~18 变慢的两个来源 ──────────────────
async def history_window(tmp: Path) -> None:
    """历史窗口生效：聊得再久，单次请求带的条数也有上限。

    不加窗是「越聊越慢」的根源：prompt 随会话线性膨胀，首字延迟一路涨，
    而且几乎每一轮都会多触发一次「生成摘要」的模型调用。
    """
    loop, provider = make_loop(tmp, [answer("好")], session_key="test:win")
    for i in range(100):
        loop.session_manager.save_message(loop.session_key,
                                          {"role": "user", "content": f"旧消息 {i}"})
    loop._session_history = loop.session_manager.get_history(loop.session_key)
    loop.history_window = 10

    await loop.run("新问题")
    seen = provider.messages_seen[-1]
    # system + 最近 10 条 + 本轮用户消息
    assert len(seen) <= 12, len(seen)
    assert any("新问题" in (m.get("content") or "") for m in seen)


async def feishu_fast_paths(tmp: Path) -> None:
    """飞书的两个提速点：事件去重（有界）、卡片内容裁剪。"""
    from bus import MessageBus
    from channels.feishu import FeishuChannel

    channel = FeishuChannel(MessageBus(), "app", "secret")

    # 1) 同一个 message_id 只算一次
    assert channel._is_duplicate("om_1") is False
    assert channel._is_duplicate("om_1") is True
    assert channel._is_duplicate("om_2") is False

    # 2) 有界：超过 500 条后，最老的记录被淘汰，不会无限涨内存
    for i in range(600):
        channel._is_duplicate(f"om_bulk_{i}")
    assert len(channel._seen) == 500
    assert len(channel._seen_set) == 500

    # 3) 超长正文必须裁剪，否则卡片接口会直接失败（等于回答丢了）
    long_text = "字" * 9000
    card = json.loads(channel._card_json(long_text))
    content = card["elements"][0]["text"]["content"]
    assert "已截断" in content and len(content) < 9000


CASES = [
    ("single_tool", "正常路径：工具调用 + 最终回答", single_tool),
    ("multi_tool_chain", "连续两次工具调用，回执一一对应", multi_tool_chain),
    ("fuse_settles", "熔断退出后未执行的调用补回执（P0）", fuse_settles),
    ("limit_settles", "超轮次退出后历史仍合法", limit_settles),
    ("cancel_settles", "工具之间取消，历史仍合法（P0）", cancel_settles),
    ("budget_stops", "token 预算耗尽会停，且只调了一次模型", budget_stops),
    ("confirm_deny", "拒绝危险命令后文件没被移动", confirm_deny),
    ("confirm_accept", "确认后命令真的执行了", confirm_accept),
    ("sandbox_escape", "目录穿越被拦", sandbox_escape),
    ("shell_deny", "危险命令被拦", shell_deny),
    ("consolidation", "压缩后仍能作答，摘要进了上下文", consolidation),
    ("session_isolation", "两个会话不串", session_isolation),
    ("trace_written", "trace 有头有尾、事件齐全", trace_written),
    ("stream_deltas", "流式增量与最终正文一致", stream_deltas),
    ("memory_guard", "写记忆要确认；deny 拒绝；allow 只追加", memory_guard),
    ("gateway_timeout", "消息级超时会收口，且真的取消任务（P0）", gateway_timeout),
    ("history_window", "历史窗口生效，单次请求条数有上限", history_window),
    ("feishu_fast_paths", "飞书去重有界 + 超长卡片裁剪", feishu_fast_paths),
]
