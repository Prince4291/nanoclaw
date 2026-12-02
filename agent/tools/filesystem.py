"""
文件系统工具模块

提供安全的文件读写和目录浏览功能。
所有工具都包含路径安全检查，防止目录穿越攻击。
"""

import os
from .base import Tool


def _safe_join(workspace: str, user_path: str) -> str | None:
    """将用户路径与工作区拼接，并验证是否位于工作区内。

    先用 realpath 规范化路径（解析符号链接、去除 ".." 和末尾 "/"），
    再检查结果是否严格等于工作区或位于其子目录内，
    防止目录穿越与前缀攻击（如 workspace 的兄弟目录）。

    Args:
        workspace: 工作区根目录的绝对路径。
        user_path: 用户提供的路径，None 视为非法，空串表示工作区根目录。

    Returns:
        验证通过的绝对路径，或 None（路径非法）。
    """
    if user_path is None:
        return None

    workspace_real = os.path.realpath(workspace)
    try:
        absolute_path = os.path.realpath(os.path.join(workspace, user_path))
    except (TypeError, ValueError):
        return None

    if absolute_path == workspace_real or absolute_path.startswith(workspace_real + os.sep):
        return absolute_path
    return None

class ReadFileTool(Tool):
    """
    读取本地文件内容的工具。

    支持读取文本文件，自动进行路径安全检查防止目录穿越。
    输出内容超过 16000 字符时会自动截断。

    Attributes:
        workspace: 工作区根目录的绝对路径，所有文件操作限制在此目录内。
    """

    def __init__(self, workspace: str):
        """
        初始化 ReadFileTool。

        Args:
            workspace: 工作区根目录路径，将被转换为绝对路径。
        """
        self.workspace = os.path.abspath(workspace)

    @property
    def name(self) -> str:
        return "read_file"

    @property
    def description(self) -> str:
        return "读取指定路径的文本文件内容。路径必须在 workspace 目录内。"

    @property
    def parameters(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "相对于 workspace 的文件路径"
                }
            },
            "required": ["file_path"]
        }

    def _check_path(self, user_path: str) -> str | None:
        """
        检查并解析用户提供的相对路径。

        将用户路径与 workspace 拼接后解析为绝对路径，
        并验证最终路径是否在 workspace 目录内，防止目录穿越攻击。

        Args:
            user_path: 用户提供的相对路径。

        Returns:
            验证通过的绝对路径，或 None（路径非法）。
        """
        return _safe_join(self.workspace, user_path)

    async def execute(self, file_path: str) -> str:
        """
        读取文件内容。

        Args:
            file_path: 相对于 workspace 的文件路径。

        Returns:
            文件内容字符串，超过 16000 字符会被截断。
            路径非法时返回错误信息，文件不存在时返回错误信息。
        """
        absolute_path = self._check_path(file_path)
        if absolute_path is None:
            return f"错误：路径 '{file_path}' 超出工作区范围，访问被拒绝"

        if not os.path.exists(absolute_path):
            return f"错误：文件 '{file_path}' 不存在"

        if not os.path.isfile(absolute_path):
            return f"错误：'{file_path}' 不是文件"

        try:
            with open(absolute_path, "r", encoding="utf-8") as f:
                content = f.read()
            if len(content) > 16000:
                content = content[:16000] + "\n... [内容已截断]"
            return content
        except Exception as e:
            return f"错误：读取文件失败 - {str(e)}"

class WriteFileTool(Tool):
    """
    写入文件内容的工具。

    支持创建新文件或覆盖现有文件，自动创建不存在的父目录。
    包含路径安全检查防止目录穿越。

    Attributes:
        workspace: 工作区根目录的绝对路径，所有文件操作限制在此目录内。
    """

    def __init__(
        self,
        workspace: str,
        protected_dirs: list[str] | tuple[str, ...] | None = None,
        memory_mode: str = "confirm",
    ):
        """
        初始化 WriteFileTool。

        Args:
            workspace: 工作区根目录路径，将被转换为绝对路径。
            protected_dirs: 受保护目录（如长期记忆目录）。写这些目录要走确认，
                因为「自我修改」是唯一一种影响会跨会话持续下去的操作。
            memory_mode: 受保护目录的写入策略 confirm | allow | deny。
        """
        self.workspace = os.path.abspath(workspace)
        self.protected_dirs = [os.path.realpath(d) for d in (protected_dirs or [])]
        self.memory_mode = memory_mode

    def _protected(self, absolute_path: str) -> str | None:
        """这个路径是不是落在受保护目录里（用 realpath 比，防软链绕过）。"""
        real = os.path.realpath(absolute_path)
        for d in self.protected_dirs:
            if real == d or real.startswith(d + os.sep):
                return d
        return None

    def requires_confirmation(self, file_path: str = "", content: str = "", **kwargs) -> str | None:
        """写长期记忆要人工确认：一次注入，永久生效，这和普通写文件不是一个量级。"""
        if self.memory_mode != "confirm":
            return None
        absolute_path = self._check_path(file_path)
        if absolute_path is None:
            return None
        if self._protected(absolute_path) is None:
            return None
        preview = (content or "").strip().replace("\n", " ")[:120]
        return f"要写入长期记忆文件 '{file_path}'（会影响我以后每次对话）：{preview}..."

    @property
    def name(self) -> str:
        return "write_file"

    @property
    def description(self) -> str:
        return "将内容写入指定路径的文件。路径必须在 workspace 目录内，自动创建父目录。"

    @property
    def parameters(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "相对于 workspace 的文件路径"
                },
                "content": {
                    "type": "string",
                    "description": "要写入文件的内容"
                }
            },
            "required": ["file_path", "content"]
        }

    def _check_path(self, user_path: str) -> str | None:
        """
        检查并解析用户提供的相对路径。

        将用户路径与 workspace 拼接后解析为绝对路径，
        并验证最终路径是否在 workspace 目录内，防止目录穿越攻击。

        Args:
            user_path: 用户提供的相对路径。

        Returns:
            验证通过的绝对路径，或 None（路径非法）。
        """
        return _safe_join(self.workspace, user_path)

    async def execute(self, file_path: str, content: str, **kwargs) -> str:
        """
        写入文件内容。

        Args:
            file_path: 相对于 workspace 的文件路径。
            content: 要写入的内容。

        Returns:
            成功信息或错误信息。
        """
        absolute_path = self._check_path(file_path)
        if absolute_path is None:
            return f"错误：路径 '{file_path}' 超出工作区范围，访问被拒绝"

        in_protected = self._protected(absolute_path) is not None
        if in_protected and self.memory_mode == "deny":
            return f"错误：当前策略禁止写入长期记忆（{file_path}）"

        try:
            parent_dir = os.path.dirname(absolute_path)
            os.makedirs(parent_dir, exist_ok=True)

            if in_protected:
                # 记忆文件只追加、不覆盖：模型「整理一下记忆」时最容易把整篇重写
                # 成它当下记得的内容，那是静默丢信息最隐蔽的方式。
                existed = os.path.exists(absolute_path)
                with open(absolute_path, "a", encoding="utf-8") as f:
                    if existed:
                        f.write("\n")
                    f.write(content)
                return f"成功：内容已追加到长期记忆 '{file_path}'（不覆盖原有条目）"

            with open(absolute_path, "w", encoding="utf-8") as f:
                f.write(content)

            return f"成功：文件 '{file_path}' 已写入"
        except Exception as e:
            return f"错误：写入文件失败 - {str(e)}"

class ListDirTool(Tool):
    """
    列出目录内容的工具。

    显示目录下的所有文件和子目录，文件显示大小，目录显示 "/" 后缀。
    包含路径安全检查防止目录穿越，结果按名称排序。

    Attributes:
        workspace: 工作区根目录的绝对路径，所有文件操作限制在此目录内。
    """

    def __init__(self, workspace: str):
        """
        初始化 ListDirTool。

        Args:
            workspace: 工作区根目录路径，将被转换为绝对路径。
        """
        self.workspace = os.path.abspath(workspace)

    @property
    def name(self) -> str:
        return "list_dir"

    @property
    def description(self) -> str:
        return "列出指定目录的内容。显示文件大小或目录标记，结果按名称排序。"

    @property
    def parameters(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "dir_path": {
                    "type": "string",
                    "description": "相对于 workspace 的目录路径，默认为空（列出根目录）"
                }
            },
            "required": []
        }

    def _check_path(self, user_path: str) -> str | None:
        """
        检查并解析用户提供的相对路径。

        将用户路径与 workspace 拼接后解析为绝对路径，
        并验证最终路径是否在 workspace 目录内，防止目录穿越攻击。

        Args:
            user_path: 用户提供的相对路径。

        Returns:
            验证通过的绝对路径，或 None（路径非法）。
        """
        return _safe_join(self.workspace, user_path)

    async def execute(self, dir_path: str = "") -> str:
        """
        列出目录内容。

        Args:
            dir_path: 相对于 workspace 的目录路径，默认为空（根目录）。

        Returns:
            格式化的目录列表字符串，或错误信息。
        """
        absolute_path = self._check_path(dir_path)
        if absolute_path is None:
            return f"错误：路径 '{dir_path}' 超出工作区范围，访问被拒绝"

        if not os.path.exists(absolute_path):
            return f"错误：目录 '{dir_path}' 不存在"

        if not os.path.isdir(absolute_path):
            return f"错误：'{dir_path}' 不是目录"

        try:
            entries = os.listdir(absolute_path)
            entries.sort()

            if not entries:
                return "（空目录）"

            lines = []
            for entry in entries:
                entry_path = os.path.join(absolute_path, entry)
                if os.path.isdir(entry_path):
                    lines.append(f"{entry}/")
                else:
                    size = os.path.getsize(entry_path)
                    lines.append(f"{entry} ({self._format_size(size)})")

            return "\n".join(lines)
        except Exception as e:
            return f"错误：列出目录失败 - {str(e)}"

    def _format_size(self, size: int) -> str:
        """
        将字节大小格式化为人类可读的字符串。

        Args:
            size: 文件大小（字节）。

        Returns:
            格式化后的字符串，如 "1.5 KB"。
        """
        for unit in ["B", "KB", "MB", "GB"]:
            if size < 1024:
                return f"{size:.1f} {unit}" if unit != "B" else f"{size} {unit}"
            size /= 1024
        return f"{size:.1f} TB"
