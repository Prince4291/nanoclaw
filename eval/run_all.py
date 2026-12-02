"""一键跑全部回归用例。

    python -m eval.run_all                 # 跑全部，打印报告
    python -m eval.run_all --only fuse     # 只跑名字里带 fuse 的
    python -m eval.run_all --json          # 机器可读（CI 用）

任何一条失败，退出码非 0。理由很简单：人可以不看报告，但 CI 不能看不见失败。

每条用例跑在**独立临时目录 + 独立事件循环**里：用例之间共享状态是「测试互相
污染」最隐蔽的来源，而这类污染只会让人怀疑「是不是代码有问题」。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

from eval.cases import CASES


def _run_one(name: str, fn) -> tuple[str, bool, str, float]:
    """跑一条用例：独立 tmp 目录、独立事件循环。"""
    tmp = Path(tempfile.mkdtemp(prefix=f"nanoclaw-eval-{name}-"))
    started = time.monotonic()
    try:
        asyncio.run(fn(tmp))
        return name, True, "", time.monotonic() - started
    except AssertionError as e:
        return name, False, f"断言失败: {e}", time.monotonic() - started
    except Exception:  # noqa: BLE001
        return name, False, traceback.format_exc(limit=6), time.monotonic() - started
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="NanoClaw 回归评测")
    parser.add_argument("--only", nargs="*", default=None, help="只跑名字包含这些子串的用例")
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    args = parser.parse_args()

    selected = CASES
    if args.only:
        selected = [c for c in CASES if any(k in c[0] for k in args.only)]
        if not selected:
            print(f"没有匹配的用例：{args.only}")
            return 2

    results = []
    for name, desc, fn in selected:
        name, ok, err, cost = _run_one(name, fn)
        results.append({"name": name, "desc": desc, "ok": ok, "error": err, "seconds": round(cost, 2)})

    if args.json:
        print(json.dumps({"results": results,
                          "passed": sum(1 for r in results if r["ok"]),
                          "total": len(results)}, ensure_ascii=False, indent=2))
        return 0 if all(r["ok"] for r in results) else 1

    print("=" * 72)
    print("  NanoClaw 回归评测")
    print("=" * 72)
    width = max(len(r["name"]) for r in results) + 2
    for r in results:
        mark = "PASS" if r["ok"] else "FAIL"
        print(f"  [{mark}] {r['name']:<{width}} {r['seconds']:>5.2f}s  {r['desc']}")
        if not r["ok"]:
            for line in r["error"].rstrip().splitlines():
                print(f"         {line}")
    passed = sum(1 for r in results if r["ok"])
    print("-" * 72)
    print(f"  通过 {passed}/{len(results)}")
    print("=" * 72)
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
