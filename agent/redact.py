"""脱敏工具：trace 会被打开、被贴进 issue、被提交到仓库，里面不该有密钥。

只做两件事：给明显的密钥形状打码、给「key=值」这类键值对打码。
不是安全边界（真正的边界是别把密钥写进日志），只是一道兜底。
"""
from __future__ import annotations

import re

_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._\-]{8,}"),
    re.compile(r"(?i)((?:api[_-]?key|secret|token|password)\s*[\"']?\s*[:=]\s*[\"']?)([^\s\"',}]+)"),
)

MASK = "***"


def redact_text(text: str) -> str:
    """给一段文本打码。"""
    if not isinstance(text, str):
        return text
    out = _PATTERNS[0].sub(MASK, text)
    out = _PATTERNS[1].sub(lambda m: f"{m.group(1)} {MASK}", out)
    out = _PATTERNS[2].sub(lambda m: f"{m.group(1)}{MASK}", out)
    return out


def redact(value):
    """递归打码 dict / list / str。其它类型原样返回。"""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return {k: redact(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(v) for v in value]
    return value
