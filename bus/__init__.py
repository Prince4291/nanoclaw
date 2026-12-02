"""消息总线包，导出消息数据类与总线实现。"""

from .queue import InboundMessage, MessageBus, OutboundMessage

__all__ = ["InboundMessage", "OutboundMessage", "MessageBus"]
