"""Shell 命令执行工具模块。

两道闸，管两件不同的事：

    DENY_PATTERNS    —— 直接拒绝，连问都不问（`rm -rf`、`mkfs` 这种没有「要不要」）
    RISKY_PATTERNS   —— 允许，但必须人工确认（`mv`、`git push`、`> 覆盖文件` 这类
                        改得动东西、但很多时候正当的操作）

只有黑名单是不够的：漏一条就出事，而且它挡不住 `python -c` 这类套壳。所以真正
该做的是把「不可逆」和「可逆但要小心」分开——前者拦，后者问。白名单（连问都不
问就跑）留作下一步，那需要按项目配命令集，不该由工具自己拍。
"""
import asyncio
import os
import re

from agent.tools.base import Tool


class ExecTool(Tool):
    """Shell 命令执行工具"""

    # 直接拒绝：没有「要不要执行」这一说
    DENY_PATTERNS = [
        r"rm\s+.*-r",              # 递归删除（含 -rf / -fr）
        r"rm\s+-[a-z]*f",          # 强制删除
        r"rmdir\s+/s",
        r"format\s+",
        r"mkfs",
        r"\bshutdown\b",
        r"\breboot\b",
        r"sudo\s+",
        r"\bsu\b",
        r"chmod\s+777",
        r">\s*/dev/",
        r"wget\s+.*\|\s*sh",
        r"curl\s+.*\|\s*bash",
        r"nc\s+-l",
        r"ncat\s+-l",
        r"dd\s+if=",
        r":\(\)\{.*\}",            # fork bomb
        r"\bkill\s+-9\s+1\b",
    ]

    # 需要确认：会改文件 / 改远端 / 装依赖 / 动服务
    RISKY_PATTERNS = [
        (r"\bmv\b", "移动/重命名文件"),
        (r"\bcp\b.*\s-r", "递归复制"),
        (r"\brm\b", "删除文件"),
        (r"\btruncate\b|\bshred\b", "清空/擦除文件"),
        (r">\s*[^&\s]", "覆盖写入文件"),
        (r"\bgit\s+(push|reset\s+--hard|clean|rebase)", "改写远端或丢弃本地提交"),
        (r"\bpip\s+install|\bnpm\s+(i|install)|\bbrew\s+install", "安装依赖"),
        (r"\b(kill|pkill|killall)\b", "结束进程"),
        (r"\b(systemctl|launchctl|docker)\b", "动系统服务/容器"),
        (r"\bchmod\b|\bchown\b", "改权限/属主"),
        (r"\bcrontab\b", "改定时任务"),
    ]

    def __init__(self, workspace: str = ".", timeout: float = 60.0) -> None:
        self.workspace = os.path.abspath(workspace)
        self.timeout = timeout

    @property
    def name(self) -> str:
        return "exec"

    @property
    def description(self) -> str:
        return "执行 Shell 命令并返回输出结果"

    @property
    def parameters(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "要执行的 Shell 命令"
                }
            },
            "required": ["command"]
        }

    def _is_dangerous(self, command: str) -> str | None:
        """
        检测命令是否危险

        Returns:
            拦截信息或 None（放行）
        """
        for pattern in self.DENY_PATTERNS:
            if re.search(pattern, command, re.IGNORECASE):
                return f"安全拦截：检测到危险命令模式 '{pattern}'"
        return None

    def requires_confirmation(self, command: str = "", **kwargs) -> str | None:
        """会改东西的命令要人工确认。

        已经被硬拦的命令不在这里再问一遍：问「要不要执行一条我根本不会执行的
        命令」只会让用户以为点了确认就能过。拒绝先于确认。
        """
        if self._is_dangerous(command or ""):
            return None
        for pattern, why in self.RISKY_PATTERNS:
            if re.search(pattern, command or "", re.IGNORECASE):
                return f"这条命令会{why}：{command}"
        return None

    async def execute(self, command: str, **kwargs) -> str:
        """执行 Shell 命令"""
        # 安全检查
        if deny_msg := self._is_dangerous(command):
            return deny_msg

        try:
            process = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=self.workspace
            )

            try:
                stdout, stderr = await asyncio.wait_for(
                    process.communicate(),
                    timeout=self.timeout
                )
            except asyncio.TimeoutError:
                # 超时后必须真的杀掉子进程，否则它会继续占资源
                process.kill()
                await process.wait()
                return f"命令执行超时（{self.timeout:.0f}秒），已终止"

            # 拼接输出
            output = stdout.decode("utf-8", errors="replace")
            if stderr:
                output += "\n标准错误:" + stderr.decode("utf-8", errors="replace")

            # 截断输出
            if len(output) > 10000:
                output = output[:10000] + "\n...(输出过长，已截断)"

            # 添加退出码
            output += f"\n[退出码: {process.returncode}]"

            return output

        except Exception as e:
            return f"命令执行失败: {str(e)}"
