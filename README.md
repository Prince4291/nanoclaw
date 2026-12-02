# NanoClaw

一个多渠道（Web / CLI / 飞书）的轻量 Agent 运行框架：调模型 → 用工具 → 结果回灌，直到任务完成。
约六千行 Python（不含依赖），asyncio 驱动，双引擎（手写循环 / LangGraph）。

> 这个 README 只讲**怎么跑**和**几条不能破的约束**。设计上的取舍写在代码注释里
> （每个「为什么不用 X」旁边都有理由），踩过的坑在下面「已知边界」一节。

![一条消息的生命周期：渠道 → 总线 → 网关 → 循环 ⇄ 工具](docs/architecture.png)

## 快速开始

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
cp config.example.json config.json     # 填 api_key / base_url / 模型名
.venv/bin/python main.py               # 打开终端打印的 http://127.0.0.1:8080
```

跑回归评测（不联网、不花钱，16 条）：

```bash
.venv/bin/python -m eval.run_all
.venv/bin/python -m eval.run_all --only fuse confirm   # 只跑部分
```

看某一轮到底发生了什么：

```bash
.venv/bin/python -m agent.trace --list        # 最近的 trace
.venv/bin/python -m agent.trace <turn_id>     # 时间线
```

## 一条消息的生命周期

```
Web/CLI/飞书 ──> MessageBus ──> Gateway ──> Turn ──> AgentLoop / LangGraphAgent
                   队列          超时/预算/追踪        模型 ⇄ 工具
```

- **渠道**只管收发，不碰模型；**总线**两个队列解耦收发；**网关**按 `渠道:用户`
  缓存 Agent、管超时；**循环**只负责调模型和执行工具。
- 控制指令（停止 / 确认 / 取消）**不走总线**：总线的消费者这时正卡在
  `await agent.run()` 里，排队的指令永远轮不到。它们走 `ControlPlane` 旁路。

## 四条不能破的约束

| 约束 | 为什么 | 在哪 |
|---|---|---|
| 单次模型调用 ≤ 60s | SDK 默认 600s，配合单消费者会拖死全站 | `providers/openai_compat.py` |
| 单条消息 ≤ 180s | 兜住「模型没挂但一直在绕」的情况 | `gateway.py` |
| 历史必须合法 | assistant 的每条 `tool_calls` 都要有 `tool` 回执，否则下次加载直接 400 且重启不自愈 | `agent/loop.py` 的 `_settle()` |
| 危险动作先问 | 改文件 / 跑命令 / 写长期记忆，都是不可逆的 | `agent/tools/*.requires_confirmation` |

## 新加的东西

- **Turn**（`agent/turn.py`）：一轮对话的上下文——token/时长预算、取消信号、
  待确认动作、trace。两个引擎共用，行为一致。
- **trace**（`agent/trace.py`）：一轮一个 JSONL，含 meta / thinking / tool /
  tool_result / turn_end。密钥自动打码（`agent/redact.py`）。可回放。
- **评测**（`eval/`）：16 条用例，全部确定性（脚本化模型，不联网）。测的是循环
  本身：熔断有没有补回执、取消会不会留半截历史、预算会不会真停、确认会不会卡死。
- **确认**：`exec` 的命令分三档——硬拦（`rm -rf`）、要确认（`mv`/`git push`/`>`
  覆盖）、直接跑（读操作）。写 `<workspace>/workspace/memory/` 也要确认，且只追加不覆盖。
- **流式**：native 引擎支持 token 级流式（`assistant_delta` 帧）；LangGraph 引擎暂未接。

## 配置项（相对旧版新增）

```jsonc
{
  "request_timeout": 60,        // 单次模型调用超时（秒）
  "max_retries": 1,             // SDK 重试次数
  "agent_task_timeout": 180,    // 单条消息总超时
  "task_token_budget": 0,       // 单条消息 token 预算，0=不限
  "confirm_timeout": 120,       // 等人工确认的超时，超时按拒绝
  "stream": true,               // 流式输出
  "confirm_risky": true,        // 危险命令要确认
  "memory_write_mode": "confirm", // confirm | allow | deny
  "shell_timeout": 60,
  "trace_enabled": true,
  "trace_dir": "workspace/traces",
  "enable_cli": false           // 打开后 Web 与 CLI 可同时用
}
```

## 延迟：怎么量、怎么调

先量，别猜。每轮 trace 里有三样东西：

```bash
.venv/bin/python -m agent.trace <turn_id>
# ·   queue   {'ms': 43}            ← 排队等了多久
# ·   llm_call{'ms': 1723, 'ttft_ms': 820, 'tokens': 620}   ← 模型这一段
```

- **queue 大** → 慢在队列，不在模型。网关是单消费者（见「已知边界」1），
  一条长任务会挡住后面所有人；另外飞书的事件会重投，不去重就等于同一条消息跑两遍。
- **llm_call 大、ttft 也大** → 模型首字就慢：看 prompt 是不是太长（`history_window`）、
  是不是每次都在触发摘要压缩（压缩会额外调一次模型）。
- **llm_call 次数多** → 工具循环轮数多，问题在任务拆分而不是模型。

### 飞书这条链路的四个提速点

1. **先回执再干活**：收到消息 0.2 秒内先发一张「🤔 正在处理…」卡片，后面所有更新
   都 patch 这张卡。感知延迟从「整轮 N 秒」变成「立刻有反应」，`feishu_ack` 可关。
2. **卡片流式**：正文增量按 `patch_interval`（默认 1.2 秒）跳到卡片上；用
   `interactive` + `lark_md`，顺带解决 text 消息不渲染 Markdown 的问题。
3. **事件去重**：按 `message_id` 去重（有界 500 条）。飞书超时/重连会重投同一事件，
   不去重就是同一条消息跑两遍——第二遍的回复晚到很久，看起来像「卡了」。
4. **控制指令走旁路**：飞书里的「停止 / 确认」接进 `ControlPlane`。之前它是排在
   总线里的，而消费者正卡在 `agent.run()`，永远轮不到。

### 会话越长越慢

`history_window`（默认 40 条）之前，每轮都把全部历史塞回去：prompt 随聊天时长线性
膨胀，首字越来越慢，而且几乎每轮都多触发一次「生成摘要」的模型调用。窗口比压缩便宜
——压缩要调一次模型，窗口只是切掉旧消息。

## 已知边界（别当成已经解决了）

1. **网关仍是单消费者**：全局串行，一个用户的长任务会挡住其他人。改法是按
   `session_key` 分片，同 key 串行、跨 key 并行——没做。
2. **沙箱是路径级，不是进程级**：`realpath` 管得住 `read_file`，管不住 `exec`
   里的 `python -c`。生产上要容器 / 低权限用户。
3. **命令黑名单永远漏**：下一步是白名单 + 人工确认，而不是继续加正则。
4. **提示注入**：工具读回来的网页内容直接进上下文，没有做隔离标记；
   `MEMORY.md` 有确认 + 只追加两层防护，但不等于免疫。
5. **Web 的 `client_id` 由客户端指定**：会话即身份，而身份是自称的。生产上要
   服务端签发并绑定 cookie。
6. **没有成本看板**：token 用量已进 trace 和预算，但还没有按会话聚合的视图。

## License

MIT，见 [LICENSE](LICENSE)。
