"""上下文构建模块

负责把「人设、当前时间、工作区、长期记忆、记忆指引、技能摘要」等
组装成完整的 System Prompt，并构建发给 LLM 的 messages 列表。
"""

import os
from datetime import datetime

class ContextBuilder:
    """上下文构建器。

    根据工作区、人设文件与长期记忆，构建 Agent 每次对话的
    System Prompt 和初始 messages。

    Attributes:
        workspace: 工作区根目录（人设、记忆等文件的相对基准）。
        identity_file: 人设文件路径（相对 workspace，通常是 identity.md）。
        skills_summary: 技能摘要文本（由 SkillsLoader 生成，可空）。
    """

    # 长期记忆文件名（固定放在 workspace/workspace/memory/ 下）
    MEMORY_DIR = os.path.join("workspace", "memory")
    MEMORY_FILE = "MEMORY.md"

    def __init__(
        self,
        workspace: str = ".",
        identity_file: str = "identity.md",
        skills_summary: str = ""
    ) -> None:
        """初始化上下文构建器。

        Args:
            workspace: 工作区根目录路径，默认为当前目录。
            identity_file: 人设文件名（相对 workspace）。
            skills_summary: 技能摘要文本（可为空字符串）。
        """
        self.workspace = workspace
        self.identity_file = identity_file
        self.skills_summary = skills_summary

    def _load_identity(self) -> str:
        """加载人设文件内容。

        Returns:
            人设文本；文件不存在或读取失败时返回空字符串。
        """
        identity_path = os.path.join(self.workspace, self.identity_file)
        if os.path.isfile(identity_path):
            try:
                with open(identity_path, "r", encoding="utf-8") as f:
                    return f.read().strip()
            except Exception:
                pass
        return ""

    def _load_memory(self) -> str:
        """加载长期记忆（MEMORY.md）。

        记忆统一存放在 workspace/workspace/memory/MEMORY.md，
        与 MemoryConsolidator 的落盘位置保持一致。

        Returns:
            长期记忆文本；文件不存在或读取失败时返回空字符串。
        """
        memory_path = os.path.join(self.workspace, self.MEMORY_DIR, self.MEMORY_FILE)
        if os.path.isfile(memory_path):
            try:
                with open(memory_path, "r", encoding="utf-8") as f:
                    return f.read().strip()
            except Exception:
                pass
        return ""

    def _memory_path(self) -> str:
        """长期记忆文件的绝对/相对展示路径。"""
        return os.path.join(self.workspace, self.MEMORY_DIR, self.MEMORY_FILE)

    def _memory_instructions(self) -> str:
        """生成记忆维护指引文本。

        告诉模型：MEMORY.md 会自动作为长期记忆加载进 System Prompt，
        应该在合适的时机用它保存需要长期记住的信息。

        Returns:
            记忆指引文本。
        """
        return (
            f"\n\n## 长期记忆维护\n"
            f"以上「长期记忆」来自 {self._memory_path()}，会在每次对话开始时自动加载。\n"
            f"如果用户透露了需要长期记住的事实（偏好、常用环境、约定、重要项目背景等），"
            f"请主动用 write_file 工具把它们整理进 {self._memory_path()}（Markdown 格式）。\n"
            f"注意：不要记录一次性对话细节；只记录对你未来长期行为有价值的信息。"
        )

    def build_system_prompt(self) -> str:
        """构建完整的 System Prompt。

        包含：人设、当前时间、工作区路径、长期记忆、记忆指引、技能摘要。

        Returns:
            组装好的 System Prompt 字符串。
        """
        identity = self._load_identity()
        memory = self._load_memory()
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M (%A)")

        parts = []
        if identity:
            parts.append(identity)
        parts.append(f"当前时间：{current_time}")
        parts.append(f"工作区路径：{os.path.abspath(self.workspace)}")

        # ★ 重要：长期记忆
        if memory:
            parts.append(f"## 长期记忆\n以下是你对用户的已有了解：\n{memory}")
        # 记忆更新指引（无论当前是否有记忆都提示，便于首次写入）
        parts.append(self._memory_instructions())

        result = "\n\n".join(parts)

        # 追加技能摘要
        if self.skills_summary:
            result += f"\n\n## 可用技能\n{self.skills_summary}"

        return result

    def build_messages(
        self,
        history: list[dict] | None = None,
        current_message: str = "",
        max_messages: int = 0
    ) -> list[dict]:
        """构建发给 LLM 的消息列表。

        Args:
            history: 历史消息列表（不含 system），可空。
            current_message: 用户当前输入。
            max_messages: 只取最近 N 条历史（0 = 全部）。窗口比压缩便宜：
                压缩要额外调一次模型生成摘要，而窗口只是切掉旧消息。

        Returns:
            messages 列表：[system, *history, user(current_message)]。
        """
        messages = [{"role": "system", "content": self.build_system_prompt()}]

        if history:
            if max_messages and len(history) > max_messages:
                history = history[-max_messages:]
            messages.extend(history)

        if current_message:
            messages.append({"role": "user", "content": current_message})

        return messages
