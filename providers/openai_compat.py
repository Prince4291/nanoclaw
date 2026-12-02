"""OpenAI 兼容 Provider 模块。

适配 OpenAI API 格式的 LLM 提供方（如硅基流动、DeepSeek 等）。

三件事在这里兜住，因为它们都属于「一次模型调用」的边界：

1. **超时**。openai SDK 默认 600 秒——一个请求挂住就是白等十分钟。在本项目里
   后果被放大：网关是单消费者，一条卡住的消息会把所有人的对话一起堵死。
   所以默认 60 秒 + 1 次重试，且都可在 config 里覆盖。
2. **usage 透出**。Token 用量必须回流到 Turn 预算，否则「这次请求花了多少」
   永远只有账单知道。
3. **流式**。传入 on_delta 时走 stream=True，边收边把增量交给上层；
   同时把 tool_calls 的分片增量按 index 拼回完整调用——这是流式最容易写错的地方
   （name 只在第一片出现，arguments 是逐字符拼的）。
"""
from __future__ import annotations

import json
from typing import Any, Awaitable, Callable

from openai import AsyncOpenAI

from providers.base import LLMProvider, LLMResponse, ToolCallRequest

DeltaHandler = Callable[[str], Awaitable[None]]


class OpenAICompatProvider(LLMProvider):
    """OpenAI 兼容的 LLM 提供方。"""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        timeout: float = 60.0,
        max_retries: int = 1,
    ) -> None:
        """初始化。

        Args:
            api_key: 密钥
            base_url: OpenAI 兼容的服务地址
            model: 默认模型名
            timeout: 单次请求超时（秒）。默认 60，不是 SDK 的 600。
            max_retries: SDK 层重试次数。默认 1：再多会把延迟放大。
        """
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.timeout = timeout
        # 能力缓存：有些兼容服务不认 stream_options。第一次失败后记住，
        # 别每次都先发一个注定 400 的请求再重试——那等于每次调用多一个往返。
        self._stream_options_ok = True
        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=max_retries,
        )

    # ────────────────── 公共入口 ──────────────────
    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict] | None = None,
        model: str | None = None,
        on_delta: DeltaHandler | None = None,
    ) -> LLMResponse:
        """发送聊天请求。

        Args:
            messages: OpenAI 格式消息列表
            tools: Function Calling 工具定义
            model: 覆盖默认模型
            on_delta: 传入则走流式，每收到一段正文调用一次

        Returns:
            LLMResponse。任何异常都不向外抛，而是变成 finish_reason="error"，
            由循环层决定怎么呈现——「调用失败」是正常路径之一，不是崩溃。
        """
        use_model = model or self.model
        if on_delta is not None:
            try:
                return await self._chat_stream(messages, tools, use_model, on_delta)
            except Exception:
                # 流式在部分兼容服务上不稳定：退回一次性调用，
                # 至少让用户拿到答案，而不是一句「不支持流式」。
                pass
        return await self._chat_once(messages, tools, use_model)

    # ────────────────── 内部实现 ──────────────────
    def _params(self, messages, tools, use_model) -> dict[str, Any]:
        params: dict[str, Any] = {"model": use_model, "messages": messages}
        if tools:
            params["tools"] = tools
            params["tool_choice"] = "auto"
        return params

    @staticmethod
    def _usage(response) -> dict:
        u = getattr(response, "usage", None)
        if not u:
            return {}
        return {
            "prompt_tokens": getattr(u, "prompt_tokens", 0),
            "completion_tokens": getattr(u, "completion_tokens", 0),
            "total_tokens": getattr(u, "total_tokens", 0),
        }

    @staticmethod
    def _parse_tool_calls(message) -> list[ToolCallRequest]:
        """把 message.tool_calls 转成内部结构，并兜住 reasoning_content 的两种位置。"""
        out: list[ToolCallRequest] = []
        message_reasoning = getattr(message, "reasoning_content", None)
        for tc in (getattr(message, "tool_calls", None) or []):
            try:
                arguments = json.loads(tc.function.arguments)
            except (json.JSONDecodeError, TypeError):
                arguments = {}
            reasoning = getattr(tc, "reasoning_content", None)
            if reasoning is None and message_reasoning:
                reasoning = message_reasoning
            out.append(ToolCallRequest(
                id=tc.id,
                name=tc.function.name,
                arguments=arguments,
                reasoning_content=reasoning,
            ))
        return out

    async def _chat_once(self, messages, tools, use_model) -> LLMResponse:
        try:
            response = await self.client.chat.completions.create(
                **self._params(messages, tools, use_model)
            )
            choice = response.choices[0]
            message = choice.message
            return LLMResponse(
                content=message.content,
                tool_calls=self._parse_tool_calls(message),
                finish_reason=choice.finish_reason or "stop",
                usage=self._usage(response),
            )
        except Exception as e:  # noqa: BLE001 —— 失败要变成可见的错误响应
            return LLMResponse(
                content=f"API 调用错误: {e}",
                tool_calls=[],
                finish_reason="error",
                usage={},
            )

    async def _chat_stream(
        self,
        messages,
        tools,
        use_model,
        on_delta: DeltaHandler,
    ) -> LLMResponse:
        params = self._params(messages, tools, use_model)
        params["stream"] = True
        if self._stream_options_ok:
            params["stream_options"] = {"include_usage": True}
        try:
            stream = await self.client.chat.completions.create(**params)
        except Exception:
            if not self._stream_options_ok:
                raise
            # 部分兼容服务不认 stream_options：记住这个结论，下次不再试
            self._stream_options_ok = False
            params.pop("stream_options", None)
            stream = await self.client.chat.completions.create(**params)

        content_parts: list[str] = []
        tool_buf: dict[int, dict[str, str]] = {}
        reasoning_parts: list[str] = []
        finish_reason: str | None = None
        usage: dict = {}

        async for chunk in stream:
            if getattr(chunk, "usage", None):
                usage = self._usage(chunk)
            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue
            choice = choices[0]
            if getattr(choice, "finish_reason", None):
                finish_reason = choice.finish_reason

            delta = getattr(choice, "delta", None)
            if delta is None:
                continue

            text = getattr(delta, "content", None)
            if text:
                content_parts.append(text)
                try:
                    await on_delta(text)
                except Exception:
                    # 前端断了不该打断生成
                    pass

            reasoning = getattr(delta, "reasoning_content", None)
            if reasoning:
                reasoning_parts.append(reasoning)

            for tc in (getattr(delta, "tool_calls", None) or []):
                index = getattr(tc, "index", 0) or 0
                slot = tool_buf.setdefault(index, {"id": "", "name": "", "arguments": ""})
                if getattr(tc, "id", None):
                    slot["id"] = tc.id
                fn = getattr(tc, "function", None)
                if fn is not None:
                    if getattr(fn, "name", None):
                        slot["name"] += fn.name
                    if getattr(fn, "arguments", None):
                        slot["arguments"] += fn.arguments

        tool_calls: list[ToolCallRequest] = []
        reasoning_text = "".join(reasoning_parts) or None
        for index in sorted(tool_buf):
            slot = tool_buf[index]
            if not slot["name"]:
                continue
            try:
                arguments = json.loads(slot["arguments"] or "{}")
            except json.JSONDecodeError:
                arguments = {}
            tool_calls.append(ToolCallRequest(
                id=slot["id"] or f"call_{index}",
                name=slot["name"],
                arguments=arguments,
                reasoning_content=reasoning_text,
            ))

        return LLMResponse(
            content="".join(content_parts) or None,
            tool_calls=tool_calls,
            finish_reason=finish_reason or ("tool_calls" if tool_calls else "stop"),
            usage=usage,
        )
