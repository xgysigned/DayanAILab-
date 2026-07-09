# Chapter 09 Agent Demo

这个目录用于验证第 9 章 Agent 智能体的核心概念：

- 工作流 Agent：固定流程排查运维告警。
- 自主 Agent：动态选择工具调查根因。
- 客服工单 Agent：处理真实业务动作和人工审批边界。
- 主 Agent：根据任务内容路由到不同场景 Agent。

## 运行方式

### 1. 检查配置

如果你已经配置好大模型，先运行：

```powershell
cd F:\桌面\code\JD\aistudy\agent_demo
python check_config.py
```

输出里重点看：

```text
LLM 模式：online
线上配置是否完整：是
AGENT_DEMO_OFFLINE_LLM：0
```

如果要真实发起一次最小模型请求：

```powershell
python check_config.py --smoke-test
```

注意：脚本会遮蔽 `LLM_API_KEY`，不会打印完整密钥。

### 2. 离线流程验证

默认可以离线运行。离线模式会用本地规则模拟大模型的路由和总结，适合没有密钥时理解工具链：

```powershell
$env:AGENT_DEMO_OFFLINE_LLM='1'
python main_agent.py --task "推理服务延迟升高，请帮我排查原因并给处理建议"
```

默认输出是步骤级流式工具链流程，便于学习。执行时会边跑边打印：

- 调用大模型做路由或工具选择。
- 调用哪个工具。
- 工具返回什么摘要。
- 观察到什么。
- 哪些动作需要人工确认。

示例：

```text
=== Agent 流式执行 ===
任务：...
LLM 模式：offline-simulated

调用大模型 -> 主 Agent 路由决策
大模型返回 <- 主 Agent 路由决策：{"agent": "ops_workflow", ...}

调用工具 -> get_alert(...)
工具返回 <- get_alert | 风险：low

调用工具 -> get_metrics(...)
工具返回 <- get_metrics | 风险：low

风险结论：
  是否需要人工确认：是
```

如果不想流式输出，只想结束后打印一份文字流程，可以加 `--no-stream`：

```powershell
python main_agent.py --no-stream --task "推理服务延迟升高，请帮我排查原因并给处理建议"
```

如果需要查看完整结构化调试信息，可以加 `--json`：

```powershell
python main_agent.py --json --task "推理服务延迟升高，请帮我排查原因并给处理建议"
```

### 3. 线上大模型验证

如果要真实调用线上大模型，复制 `.env.example` 为 `.env.local`，配置：

```text
LLM_API_BASE=https://your-model-api.example.com/v1
LLM_API_KEY=your_api_key
LLM_MODEL=your_chat_model
AGENT_DEMO_OFFLINE_LLM=0
```

接口使用 OpenAI-compatible `/chat/completions`。

然后运行主 Agent：

```powershell
python main_agent.py --task "推理服务延迟升高，请帮我排查原因并给处理建议"
```

默认使用快速稳定模式：

- `--routing-mode rule`：主 Agent 用本地规则路由，避免每次路由都请求大模型。
- `--planner-mode plan`：自主 Agent 一次性把工具列表给大模型，让大模型生成排查计划；程序再按计划批量调用工具。
- 最后总结阶段会调用一次大模型。
- 如果线上模型超时，会自动降级为离线总结，不会中断整个 Agent 流程。

如需完全固定流程，可以使用规则计划：

```powershell
python main_agent.py --planner-mode rule --task "自主调查推理服务延迟升高根因"
```

如需演示 ReAct 风格“每一步都由大模型根据上一轮工具结果重新决策”，可以显式开启：

```powershell
python main_agent.py --routing-mode llm --planner-mode react --task "自主调查推理服务延迟升高根因"
```

如果模型响应慢，可以调整超时：

```powershell
$env:AGENT_DEMO_LLM_TIMEOUT='30'
python main_agent.py --task "推理服务延迟升高，请帮我排查原因并给处理建议"
```

期望看到：

```text
LLM 模式：online
主 Agent 路由（规则快速模式）
路由结果：ops_workflow
调用工具 -> get_alert(...)
调用工具 -> get_metrics(...)
调用工具 -> get_recent_deployments(...)
调用工具 -> get_error_logs(...)
调用工具 -> propose_actions(...)
风险结论：
  是否需要人工确认：是
```

### 4. 单独运行场景 Agent

```powershell
python ops_workflow_agent.py
python ops_autonomous_agent.py --task "自主调查推理服务延迟升高根因"
python customer_ticket_agent.py --task "处理客户重复扣费工单 T-9001"
```

### 5. 主 Agent 路由测试

```powershell
python main_agent.py --task "推理服务延迟升高，请帮我排查原因并给处理建议"
python main_agent.py --task "自主调查推理服务延迟升高根因"
python main_agent.py --task "处理客户重复扣费工单 T-9001"
```

这三条命令分别验证：

- `ops_workflow`：固定运维流程。
- `ops_autonomous`：自主选择工具。
- `customer_ticket`：客服工单与人工审核边界。

## Demo 重点

这些脚本不是生产级 Agent 框架，而是学习验证：

- 模型负责决策和总结。
- 程序负责执行工具。
- 工具结果要进入观察。
- 高风险动作要标记人工确认。
- 主 Agent 可以路由多个场景 Agent。
