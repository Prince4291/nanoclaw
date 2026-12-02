"""
互联网搜索工具模块

使用博查搜索（Bocha）Web Search API 执行互联网搜索。
"""

from typing import Any

import httpx

from agent.tools.base import Tool

class WebSearchTool(Tool):
    """
    互联网搜索工具。

    调用博查搜索 Web Search API 查询互联网信息，返回格式化的搜索结果。
    """

    MAX_OUTPUT_LENGTH = 8000
    API_URL = "https://api.bochaai.com/v1/web-search"
    TIMEOUT = 15

    def __init__(self, api_key: str) -> None:
        """初始化搜索工具。

        Args:
            api_key: 博查搜索 API Key（可在 https://open.bochaai.com 获取）。
        """
        self.api_key = api_key

    @property
    def name(self) -> str:
        """工具名称"""
        return "web_search"

    @property
    def description(self) -> str:
        """工具功能描述"""
        return "搜索互联网获取最新信息。当你需要查询实时信息、最新新闻或不确定的知识时使用。"

    @property
    def parameters(self) -> dict:
        """工具参数定义（JSON Schema 格式）"""
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "搜索关键词"
                },
                "max_results": {
                    "type": "integer",
                    "description": "最多返回几条结果（1-10）",
                    "default": 5
                }
            },
            "required": ["query"]
        }

    async def execute(self, **kwargs: Any) -> str:
        """
        执行互联网搜索。

        Args:
            query: 搜索关键词
            max_results: 最多返回几条结果，默认为 5

        Returns:
            格式化的搜索结果字符串
        """
        query = kwargs.get("query")
        try:
            max_results = int(kwargs.get("max_results", 5))
        except (TypeError, ValueError):
            max_results = 5

        if not query or not isinstance(query, str):
            return "搜索失败：query 参数不能为空"

        if not self.api_key:
            return "搜索失败：未配置博查搜索 API Key（config.json 的 bocha_api_key 或环境变量 BOCHA_API_KEY）"

        # 博查 count 取值范围 1-10
        max_results = max(1, min(max_results, 10))

        try:
            async with httpx.AsyncClient(timeout=self.TIMEOUT) as client:
                response = await client.post(
                    self.API_URL,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "query": query,
                        "summary": False,
                        "count": max_results,
                    },
                )
        except httpx.TimeoutException:
            return "搜索出错：请求超时"
        except httpx.HTTPError as e:
            return f"搜索出错：网络错误 - {e}"

        if response.status_code != 200:
            # 尝试读取错误响应体中的提示信息（如余额不足、鉴权失败等）
            try:
                err = response.json()
                msg = err.get("message") or err.get("msg") or f"HTTP {response.status_code}"
            except ValueError:
                msg = f"HTTP {response.status_code}"
            return f"搜索出错：{msg}"

        try:
            data = response.json()
        except ValueError:
            return "搜索出错：响应格式解析失败"

        if data.get("code") != 200:
            return f"搜索出错：{data.get('msg', '未知错误')}"

        web_pages = data.get("data", {}).get("webPages", {}).get("webPages", [])
        if not web_pages:
            return "未找到相关结果"

        # 格式化输出
        output_parts = []
        for index, page in enumerate(web_pages, 1):
            title = page.get("name", "无标题")
            href = page.get("url", "无链接")
            body = page.get("snippet", "无描述")

            formatted_result = f"### {index}. {title}\n链接: {href}\n{body}\n"
            output_parts.append(formatted_result)

        output = "".join(output_parts)

        # 截断超长输出
        if len(output) > self.MAX_OUTPUT_LENGTH:
            output = output[:self.MAX_OUTPUT_LENGTH]

        return output
