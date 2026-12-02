"""渠道包。

导出无需外部 SDK 的渠道（Channel / CLIChannel / WebChannel）。
依赖外部 SDK 的渠道（如飞书 lark_oapi）由 main 按需懒加载，
避免在未安装对应 SDK 时阻塞整个程序的导入。
"""

from .base import Channel
from .cli import CLIChannel
from .web import WebChannel

__all__ = ["Channel", "CLIChannel", "WebChannel"]
