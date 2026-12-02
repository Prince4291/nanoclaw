"""Trace 记录器：把一轮对话变成一份可回放的证据。

为什么值得单独做一个模块：这个项目在此之前所有「过程」都是推给前端就消失的，
线上任何一次「它怎么答成这样」都只能靠复现。没有现场，就没有优化，也没有
可回归的用例。

落盘格式：一行一个 JSON（JSONL），第一行 meta、中间是事件、最后一行 turn_end。

    workspace/traces/20261123/3f2a....jsonl
    {"kind":"meta","turn_id":...,"session_key":...,"ts":"..."}
    {"kind":"thinking","data":{...},"ts":...}
    {"kind":"tool","data":{"name":"read_file",...},"ts":...}
    {"kind":"tool_result","data":{...},"ts":...}
    {"kind":"turn_end","data":{"outcome":"ok","tokens":812,...},"ts":...}

命令行：
    python -m agent.trace --list                # 列最近的 trace
    python -m agent.trace <turn_id>             # 打印时间线
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from agent.redact import redact


class TraceRecorder:
    """一轮一个文件，事件即时追加（进程被 kill 也留得下已发生的部分）。"""

    def __init__(self, trace_dir: str, session_key: str, turn_id: str) -> None:
        self.session_key = session_key
        self.turn_id = turn_id
        day = time.strftime("%Y%m%d")
        self.dir = Path(trace_dir) / day
        self.path = self.dir / f"{turn_id}.jsonl"
        self._closed = False
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            self._write({"kind": "meta", "turn_id": turn_id,
                         "session_key": session_key,
                         "ts": time.strftime("%Y-%m-%dT%H:%M:%S")})
        except OSError:
            self._closed = True

    def _write(self, record: dict) -> None:
        if self._closed:
            return
        try:
            record.setdefault("ts", round(time.time(), 3))
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(redact(record), ensure_ascii=False) + "\n")
        except OSError:
            self._closed = True

    def event(self, kind: str, data: dict) -> None:
        """记一个过程事件。kind 与推给前端的类型一致，方便对照。"""
        self._write({"kind": kind, "data": data or {}})

    def finish(self, outcome: str, extra: dict | None = None) -> None:
        """收尾：写结果、关闭。重复调用无害。"""
        if self._closed:
            return
        payload = {"outcome": outcome}
        payload.update(extra or {})
        self._write({"kind": "turn_end", "data": payload})
        self._closed = True

    def close(self) -> None:
        self._closed = True


# ────────────────── 读取 / 回放 ──────────────────

def load_trace(path: str | Path) -> list[dict]:
    """读一份 trace。坏行跳过——trace 是证据，不该因为一行坏了整份不可读。"""
    records = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def find_trace(trace_dir: str, turn_id: str) -> Path | None:
    """按 turn_id 找文件（跨日期目录）。"""
    root = Path(trace_dir)
    if not root.exists():
        return None
    hits = sorted(root.glob(f"*/{turn_id}.jsonl"))
    return hits[-1] if hits else None


def list_traces(trace_dir: str, limit: int = 20) -> list[Path]:
    root = Path(trace_dir)
    if not root.exists():
        return []
    files = sorted(root.glob("*/*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    return files[:limit]


def render(records: list[dict]) -> str:
    """把一份 trace 排成给人看的时间线。"""
    lines = []
    for rec in records:
        kind = rec.get("kind")
        data = rec.get("data") or {}
        if kind == "meta":
            # meta 行的字段在顶层（它就是文件头），不在 data 里
            lines.append(f"── turn {rec.get('turn_id')}  session={rec.get('session_key')}")
        elif kind == "turn_end":
            lines.append(f"── end  outcome={data.get('outcome')}  tokens={data.get('tokens')}  "
                         f"elapsed={data.get('elapsed')}s")
        elif kind == "tool":
            lines.append(f"🛠  {data.get('name')} {data.get('arguments', '')}")
        elif kind == "tool_result":
            lines.append(f"✅  {str(data.get('content', ''))[:200]}")
        elif kind == "thinking":
            lines.append(f"💭  {str(data.get('content', ''))[:200]}")
        elif kind == "confirm_required":
            lines.append(f"⏸  需要确认: {data.get('tool')} — {data.get('reason')}")
        elif kind == "cancelled":
            lines.append(f"⏹  已取消: {data.get('reason')}")
        elif kind == "budget_exceeded":
            lines.append(f"💸  预算用尽: {data.get('reason')}")
        elif kind == "error":
            lines.append(f"❌  {data.get('message')}")
        else:
            lines.append(f"·   {kind} {str(data)[:160]}")
    return "\n".join(lines)


def _main() -> None:
    import sys

    trace_dir = os.environ.get("NANOCLAW_TRACE_DIR", "workspace/traces")
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help"):
        print(__doc__)
        return
    if args[0] == "--list":
        for path in list_traces(trace_dir):
            print(path)
        return
    path = find_trace(trace_dir, args[0])
    if path is None:
        print(f"未找到 turn_id={args[0]} 的 trace（目录：{trace_dir}）")
        raise SystemExit(1)
    print(render(load_trace(path)))


if __name__ == "__main__":
    _main()
