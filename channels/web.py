"""Web 渠道实现模块（aiohttp）。

提供 HTTP 静态页托管（NanoClaw 前端）与 WebSocket 聊天端点：
- GET /            → 返回 channels/web_ui/index.html
- GET /ws          → 浏览器聊天 WebSocket

前端 → 服务端：一行文本即一条用户消息。
服务端 → 前端：JSON 帧，type ∈ thinking | tool | tool_result | assistant | error。
"""

import asyncio
import json
import os
import re
import uuid

from aiohttp import WSMsgType, web

from bus import InboundMessage, MessageBus, OutboundMessage
from .base import Channel

# 允许出现在 client_id 中的字符（客户端 id 会进入 session 文件名，需防止路径穿越）
_CLIENT_ID_ALLOWED = re.compile(r"[^A-Za-z0-9_-]")

class WebChannel(Channel):
    """基于 aiohttp 的 Web 渠道。

    Attributes:
        host: 监听地址（默认 127.0.0.1）
        port: 监听端口（默认 8080；0 表示随机端口）
        ui_dir: 前端静态页目录（默认 channels/web_ui）
    """

    def __init__(
        self,
        bus: MessageBus,
        host: str = "127.0.0.1",
        port: int = 8080,
        ui_dir: str | None = None,
        control=None
    ) -> None:
        """初始化 Web 渠道。

        Args:
            bus: 消息总线实例
            host: 监听地址
            port: 监听端口（0 表示随机端口，主要用于测试）
            ui_dir: 前端静态页目录
            control: 会话控制面（取消/确认走旁路，不排队等总线）
        """
        super().__init__(name="web", bus=bus)
        self.host = host
        self.port = port
        self.ui_dir = ui_dir or os.path.join(os.path.dirname(__file__), "web_ui")
        self.control = control

        # 连接表：chat_id(client_id) -> WebSocketResponse
        self._conns: dict[str, web.WebSocketResponse] = {}
        self._runner: web.AppRunner | None = None
        self._running = False
        self._index_html = self._load_index()
        self.bound_port = port  # 实际绑定端口（port=0 时由 start() 更新）

        self._app = web.Application()
        self._app.router.add_get("/", self._handle_index)
        self._app.router.add_get("/index.html", self._handle_index)
        self._app.router.add_get("/ws", self._handle_ws)

    # ────────────────────── HTTP ──────────────────────
    def _load_index(self) -> str:
        """加载前端页面到内存。"""
        path = os.path.join(self.ui_dir, "index.html")
        try:
            with open(path, "r", encoding="utf-8") as f:
                return f.read()
        except OSError as e:
            return f"<h1>index.html 未找到: {path}</h1><p>{e}</p>"

    async def _handle_index(self, request: web.Request) -> web.Response:
        """GET / → 返回前端页面。"""
        return web.Response(text=self._index_html, content_type="text/html")

    # ────────────────────── WebSocket ──────────────────────
    async def _handle_ws(self, request: web.Request) -> web.WebSocketResponse:
        """GET /ws → WebSocket 聊天端点。

        每个连接按 ?client_id= 归属会话（无则生成新 id）。
        """
        ws = web.WebSocketResponse(heartbeat=30)
        await ws.prepare(request)

        # 清洗 client_id，避免非法字符进入 session 文件名
        client_id = _CLIENT_ID_ALLOWED.sub(
            "", (request.query.get("client_id") or "").strip()
        )[:64]
        if not client_id:
            client_id = uuid.uuid4().hex
        chat_id = client_id

        self._conns[chat_id] = ws
        session_key = f"web:{client_id}"
        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    text = (msg.data or "").strip()
                    if not text:
                        continue

                    # 控制指令（停止 / 确认 / 取消）走旁路：总线的消费者此时
                    # 正卡在 await agent.run() 里，排队的指令永远轮不到。
                    if self.control is not None:
                        handled, reply = self.control.try_handle(session_key, text)
                        if handled:
                            if reply:
                                await self._send_json(ws, {"type": "assistant", "content": reply})
                            continue

                    inbound = InboundMessage(
                        channel="web",
                        sender_id=client_id,
                        chat_id=chat_id,
                        content=text,
                        raw={"client_id": client_id},
                    )
                    await self.bus.publish_inbound(inbound)
                elif msg.type == WSMsgType.ERROR:
                    break
        finally:
            self._conns.pop(chat_id, None)
        return ws

    # ────────────────────── 事件流 ──────────────────────
    def make_event_sink(self, chat_id: str):
        """返回绑定到指定连接的过程事件回调：async (kind, data) → 发 JSON 帧。"""
        async def sink(kind: str, data: dict) -> None:
            frame = self._to_frame(kind, data)
            if frame is None:
                return
            ws = self._conns.get(chat_id)
            if ws is None:
                return
            await self._send_json(ws, frame)
        return sink

    @staticmethod
    def _to_frame(kind: str, data: dict) -> dict | None:
        """把内部事件(kind, data)映射为 WS JSON 帧；未知类型丢弃。"""
        mapping = {
            "thinking": "thinking",
            "tool": "tool",
            "tool_result": "tool_result",
            "assistant": "assistant",
            "assistant_delta": "assistant_delta",
            "confirm_required": "confirm_required",
            "turn_end": "turn_end",
            # cancelled / budget_exceeded / error 只进 trace，不推前端：
            # 它们紧接着会有一条 assistant 最终消息，推两遍用户会看到两个气泡。
        }
        if kind not in mapping:
            return None
        frame = {"type": mapping[kind]}
        frame.update(data or {})
        return frame

    async def _send_json(self, ws: web.WebSocketResponse, payload: dict) -> None:
        """发送 JSON 帧（连接断开等异常静默）。"""
        try:
            await ws.send_str(json.dumps(payload, ensure_ascii=False))
        except Exception:
            pass

    async def send(self, message: OutboundMessage) -> None:
        """发送最终回复到对应连接（type=assistant）。"""
        ws = self._conns.get(message.chat_id)
        if ws is None:
            return  # 客户端已断开
        await self._send_json(ws, {"type": "assistant", "content": message.content})

    # ────────────────────── 生命周期 ──────────────────────
    async def start(self) -> None:
        """启动 HTTP/WS 服务。"""
        self._runner = web.AppRunner(self._app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, self.host, self.port)
        await site.start()
        self._running = True

        # port=0 时读取实际绑定端口（测试用）
        self.bound_port = self.port
        if self.port == 0 and site._server is not None:
            sockets = site._server.sockets
            if sockets:
                self.bound_port = sockets[0].getsockname()[1]

        print(f"[WebChannel] 浏览器打开: http://{self.host}:{self.bound_port}")

        # 保持运行，直到 stop() 被调用
        while self._running:
            await asyncio.sleep(1)

    async def stop(self) -> None:
        """停止服务并关闭所有连接。"""
        self._running = False
        for ws in list(self._conns.values()):
            try:
                await ws.close()
            except Exception:
                pass
        self._conns.clear()

        runner, self._runner = self._runner, None
        if runner is not None:
            try:
                await runner.cleanup()
            except Exception as e:
                print(f"[WebChannel] 清理服务时出错: {e}")
