"""飞书渠道实现模块。

「回复特别慢」在飞书这条链路上有四类原因，这里分别处理：

    1. 感知延迟 —— 一轮回答要等 N 次模型调用 + 工具调用，期间屏幕上什么都没有。
       做法：**收到消息先回一张卡片**（0.2 秒内），后续把这张卡片一直 patch 下去。
       用户看到的是「立刻有反应 + 字在往外冒」，而不是一段长时间的沉默。
    2. 重复投递 —— 飞书的事件在超时/重连后会重投。不去重的话同一条消息会被跑
       两遍，第二遍的回复会晚很久才到，看起来就像「慢」。
       做法：按 message_id 去重（有界，500 条）。
    3. 内容形态 —— text 消息不渲染 Markdown，模型给的 `**加粗**` 会原样露出来。
       做法：用 interactive 卡片 + lark_md。
    4. 控制指令排队 —— 「停止」是排在总线里的，而总线的消费者正卡在 agent.run()，
       永远轮不到。做法：接 ControlPlane，控制指令走旁路（和 Web 一致）。

注意：卡片 patch 有频率限制，所以增量按 patch_interval 节流；最终答案一定再 patch
一次——「最后一段没更新」是最容易犯的低级错误。
"""

import asyncio
import json
import re
import time
from collections import deque
from typing import Any

import lark_oapi as lark
import lark_oapi.api.im.v1 as im_v1

from bus import InboundMessage, MessageBus, OutboundMessage
from .base import Channel

# 卡片正文上限（飞书卡片整体有大小限制，正文留足余量）
_MAX_CARD_CHARS = 8000


class FeishuChannel(Channel):
    """飞书渠道，通过 WebSocket 接收消息并通过卡片回复。"""

    def __init__(
        self,
        bus: MessageBus,
        app_id: str,
        app_secret: str,
        control=None,
        stream: bool = True,
        ack: bool = True,
        patch_interval: float = 1.2,
    ):
        """初始化飞书渠道。

        Args:
            bus: 消息总线实例
            app_id: 飞书 App ID
            app_secret: 飞书 App Secret
            control: 会话控制面（停止/确认走旁路）
            stream: 是否把增量 patch 到卡片上
            ack: 是否收到消息就先回一张「正在处理」
            patch_interval: 卡片更新最小间隔（秒），避免撞飞书频率限制
        """
        super().__init__(name="feishu", bus=bus)
        self.app_id = app_id
        self.app_secret = app_secret
        self.control = control
        self.stream = stream
        self.ack = ack
        self.patch_interval = patch_interval

        self._client: Any = None
        self._lark_api_client: Any = None  # 用于发送消息的 API 客户端
        self._running = False
        self._loop: asyncio.AbstractEventLoop | None = None

        # 去重（有界）：飞书的事件会重投，重复跑一遍等于回复晚到一倍
        self._seen: deque[str] = deque(maxlen=500)
        self._seen_set: set[str] = set()

        # 每个会话当前那张「活卡片」：chat_id -> {id, text, status, last_patch}
        self._live: dict[str, dict] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    # ────────────────────── 启动 ──────────────────────
    async def start(self) -> None:
        """启动飞书 WebSocket 客户端，监听消息事件。"""
        # ★ 保存当前事件循环的引用，供 WebSocket 子线程回调使用
        self._loop = asyncio.get_running_loop()

        # 创建用于发送消息的 API 客户端
        self._lark_api_client = lark.Client.builder() \
            .app_id(self.app_id) \
            .app_secret(self.app_secret) \
            .log_level(lark.LogLevel.INFO) \
            .build()

        # 创建事件处理器（使用 P2 版本协议）
        event_handler = lark.EventDispatcherHandler.builder("", "") \
            .register_p2_im_message_receive_v1(self._on_message) \
            .build()

        # 创建 WebSocket 客户端
        self._client = lark.ws.Client(
            self.app_id,
            self.app_secret,
            event_handler=event_handler,
            log_level=lark.LogLevel.INFO,
        )

        self._running = True
        print("[FeishuChannel] 正在连接飞书 WebSocket...")

        # 启动 WebSocket 连接。SDK 的 start() 是同步阻塞式（在 import 时绑定好的
        # 专属事件循环上 run_until_complete + 无限重连），放入后台线程跑，避免卡住主循环。
        try:
            await asyncio.to_thread(self._client.start)
        except Exception as e:
            print(f"[FeishuChannel] 飞书连接失败: {e}；飞书渠道停用，其余渠道不受影响")
            while self._running:
                await asyncio.sleep(1)

    # ────────────────────── 接收 ──────────────────────
    def _is_duplicate(self, key: str) -> bool:
        """同一个 message_id 只处理一次。

        有界：只记最近 500 条，够覆盖飞书的重投窗口，又不会把内存吃满。
        """
        if not key:
            return False
        if key in self._seen_set:
            return True
        if len(self._seen) == self._seen.maxlen:
            self._seen_set.discard(self._seen[0])
        self._seen.append(key)
        self._seen_set.add(key)
        return False

    def _on_message(self, data: Any) -> None:
        """处理飞书消息接收事件（P2 协议）。

        注意：此方法在飞书 SDK 的 WebSocket 子线程中被调用，
        不能直接 await，需要通过 run_coroutine_threadsafe 投递到主事件循环。
        """
        try:
            event = data.event
            sender_id = event.sender.sender_id.open_id
            chat_id = event.message.chat_id
            message_type = event.message.message_type
            sender_type = event.sender.sender_type
            message_id = getattr(event.message, "message_id", "") or ""

            # 过滤：忽略 Bot 自己发送的消息
            if sender_type == "app":
                return

            # 去重：飞书会重投同一事件
            if self._is_duplicate(message_id):
                print(f"[FeishuChannel] 重复事件已忽略 message_id={message_id}")
                return

            # 过滤：只处理文本消息
            if message_type != "text":
                return

            content = json.loads(event.message.content)
            text = content.get("text", "")
            text = re.sub(r'@_all|@\S+', "", text).strip()
            if not text:
                return

            loop = self._loop
            if loop is None or not loop.is_running():
                print("[FeishuChannel] 警告: 主事件循环不可用，消息丢弃")
                return

            # 控制指令（停止/确认/取消）走旁路：总线的消费者这时正卡在 agent.run()
            session_key = f"feishu:{sender_id}"
            if self.control is not None:
                handled, reply = self.control.try_handle(session_key, text)
                if handled:
                    if reply:
                        asyncio.run_coroutine_threadsafe(
                            self._send_text(chat_id, reply), loop)
                    return

            # 先回执再进队列：队列可能正被上一个任务占着，用户不该干等
            if self.ack:
                asyncio.run_coroutine_threadsafe(self._open_live_card(chat_id), loop)

            inbound = InboundMessage(
                channel="feishu",
                sender_id=sender_id,
                chat_id=chat_id,
                content=text,
                raw={"sender_id": sender_id, "chat_id": chat_id,
                     "message_type": message_type, "message_id": message_id},
            )
            asyncio.run_coroutine_threadsafe(self.bus.publish_inbound(inbound), loop)

        except Exception as e:
            import traceback
            print(f"[FeishuChannel] 消息处理异常: {e}")
            traceback.print_exc()

    # ────────────────────── 过程事件 ──────────────────────
    def make_event_sink(self, chat_id: str):
        """把 Agent 的过程事件变成卡片上的进度。

        只挑三样显示：正文增量、正在调用的工具、需要确认。
        思考内容（thinking）不推——飞书是聊天界面，刷屏比「看到它在想」更烦。
        """
        async def sink(kind: str, data: dict) -> None:
            try:
                if kind == "assistant_delta" and self.stream:
                    await self._append_text(chat_id, data.get("content") or "")
                elif kind == "tool":
                    await self._set_status(chat_id, f"🔧 正在调用 {data.get('name', '工具')}…")
                elif kind == "confirm_required":
                    await self._set_status(
                        chat_id, f"⏸ 需要你确认：{data.get('reason', '')}\n回复「确认」或「取消」")
            except Exception:
                # 卡片更新失败不该影响回答本身
                pass
        return sink

    # ────────────────────── 卡片 ──────────────────────
    def _lock(self, chat_id: str) -> asyncio.Lock:
        return self._locks.setdefault(chat_id, asyncio.Lock())

    @staticmethod
    def _card_json(text: str) -> str:
        """把文本包成一张卡片（lark_md 支持常用 Markdown）。"""
        body = (text or "").strip() or "🤔 收到，正在处理…"
        if len(body) > _MAX_CARD_CHARS:
            body = body[:_MAX_CARD_CHARS] + "\n\n…（内容过长，已截断）"
        return json.dumps({
            "config": {"wide_screen_mode": True},
            "elements": [{"tag": "div", "text": {"tag": "lark_md", "content": body}}],
        }, ensure_ascii=False)

    async def _open_live_card(self, chat_id: str) -> None:
        """收到消息立刻建一张卡片，后面所有更新都 patch 这一张。"""
        async with self._lock(chat_id):
            if chat_id in self._live:
                return
            self._live[chat_id] = {"id": None, "text": "", "status": "🤔 收到，正在处理…",
                                   "last_patch": 0.0}
            mid = await self._create_card(chat_id, self._live[chat_id]["status"])
            if mid:
                self._live[chat_id]["id"] = mid
            else:
                # 建卡失败就退化：不留活卡片，最终走普通文本发送
                self._live.pop(chat_id, None)

    async def _append_text(self, chat_id: str, delta: str) -> None:
        """累积增量，按 patch_interval 节流刷新。"""
        live = self._live.get(chat_id)
        if live is None:
            return
        live["text"] += delta
        if time.monotonic() - live["last_patch"] < self.patch_interval:
            return
        await self._flush(chat_id)

    async def _set_status(self, chat_id: str, status: str) -> None:
        live = self._live.get(chat_id)
        if live is None:
            return
        live["status"] = status
        await self._flush(chat_id)

    async def _flush(self, chat_id: str) -> None:
        """把当前累积的正文 + 状态刷到卡片上。"""
        live = self._live.get(chat_id)
        if live is None or not live.get("id"):
            return
        async with self._lock(chat_id):
            body = live["text"]
            text = f"{body}\n\n> {live['status']}" if live["status"] else body
            ok = await self._patch_card(live["id"], text or "🤔 正在处理…")
            if ok:
                live["last_patch"] = time.monotonic()

    # ────────────────────── 发送 ──────────────────────
    async def send(self, message: OutboundMessage) -> None:
        """发送最终答案：优先复用那张活卡片（patch），否则新发一条。"""
        chat_id = message.chat_id
        text = message.content or ""
        live = self._live.get(chat_id)

        if live and live.get("id"):
            # 最终答案必须再刷一次：节流会让最后一段停在半路
            async with self._lock(chat_id):
                ok = await self._patch_card(live["id"], text)
            self._live.pop(chat_id, None)
            if ok:
                return
            # patch 失败（卡片被撤回/过期）就退回发新消息
        else:
            self._live.pop(chat_id, None)

        await self._send_text(chat_id, text)

    async def _create_card(self, chat_id: str, text: str) -> str | None:
        """新建一张卡片，返回 message_id。"""
        if self._lark_api_client is None:
            return None
        try:
            request = im_v1.CreateMessageRequest.builder() \
                .receive_id_type("chat_id") \
                .request_body(
                    im_v1.CreateMessageRequestBody.builder()
                    .receive_id(chat_id)
                    .msg_type("interactive")
                    .content(self._card_json(text))
                    .build()
                ) \
                .build()
            response = await asyncio.to_thread(
                self._lark_api_client.im.v1.message.create, request)
            if not response.success():
                print(f"[FeishuChannel] 建卡失败: code={response.code} msg={response.msg}")
                return None
            data = response.data
            if isinstance(data, dict):
                return data.get("message_id")
            return getattr(data, "message_id", None)
        except Exception as e:
            print(f"[FeishuChannel] 建卡异常: {e}")
            return None

    async def _patch_card(self, message_id: str, text: str) -> bool:
        """更新卡片内容。失败返回 False，由调用方决定退化方案。"""
        if self._lark_api_client is None or not message_id:
            return False
        try:
            request = im_v1.PatchMessageRequest.builder() \
                .message_id(message_id) \
                .request_body(
                    im_v1.PatchMessageRequestBody.builder()
                    .content(self._card_json(text))
                    .build()
                ) \
                .build()
            response = await asyncio.to_thread(
                self._lark_api_client.im.v1.message.patch, request)
            if not response.success():
                print(f"[FeishuChannel] 更新卡片失败: code={response.code} msg={response.msg}")
                return False
            return True
        except Exception as e:
            print(f"[FeishuChannel] 更新卡片异常: {e}")
            return False

    async def _send_text(self, chat_id: str, text: str) -> None:
        """兜底：发一条纯文本（卡片不可用、或控制指令的回执）。"""
        if self._lark_api_client is None:
            print("[FeishuChannel] API 客户端未初始化，无法发送消息")
            return
        try:
            request = im_v1.CreateMessageRequest.builder() \
                .receive_id_type("chat_id") \
                .request_body(
                    im_v1.CreateMessageRequestBody.builder()
                    .receive_id(chat_id)
                    .msg_type("text")
                    .content(json.dumps({"text": text}, ensure_ascii=False))
                    .build()
                ) \
                .build()
            response = await asyncio.to_thread(
                self._lark_api_client.im.v1.message.create, request)
            if not response.success():
                print(f"[FeishuChannel] 发送失败: code={response.code} msg={response.msg}")
        except Exception as e:
            import traceback
            print(f"[FeishuChannel] 发送消息异常: {e}")
            traceback.print_exc()

    async def stop(self) -> None:
        """停止飞书客户端连接。"""
        self._running = False
        self._loop = None
        self._live.clear()
        if self._client is not None:
            try:
                stop = getattr(self._client, "stop", None)
                if callable(stop):
                    stop()
            except Exception as e:
                print(f"[FeishuChannel] 停止客户端时出错: {e}")
            self._client = None
