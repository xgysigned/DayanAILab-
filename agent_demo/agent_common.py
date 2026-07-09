#!/usr/bin/env python
"""
Shared helpers for Chapter 09 Agent demos.

The online API shape is OpenAI-compatible:
- POST {LLM_API_BASE}/chat/completions

For local checks without credentials, set:
- AGENT_DEMO_OFFLINE_LLM=1
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parent


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def load_demo_env() -> None:
    load_dotenv(ROOT / ".env")
    load_dotenv(ROOT / ".env.local")
    if not (os.getenv("LLM_API_BASE") and os.getenv("LLM_API_KEY") and os.getenv("LLM_MODEL")):
        load_dotenv(ROOT / ".env.example")


def api_url(base: str, suffix: str) -> str:
    return base.rstrip("/") + suffix


def post_json(url: str, api_key: str, payload: dict[str, Any], timeout: int | None = None) -> dict[str, Any]:
    if timeout is None:
        timeout = int(os.getenv("AGENT_DEMO_LLM_TIMEOUT", "12"))
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc
    except TimeoutError as exc:
        raise RuntimeError(f"Timeout calling {url} after {timeout}s") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error calling {url}: {exc}") from exc


def has_online_llm_config() -> bool:
    return bool(os.getenv("LLM_API_BASE") and os.getenv("LLM_API_KEY") and os.getenv("LLM_MODEL"))


def call_chat_model(prompt: str, temperature: float = 0.1) -> str:
    base = os.getenv("LLM_API_BASE")
    api_key = os.getenv("LLM_API_KEY")
    model = os.getenv("LLM_MODEL")
    if not base or not api_key or not model:
        raise RuntimeError(
            "Missing LLM config. Set LLM_API_BASE, LLM_API_KEY, LLM_MODEL, "
            "or set AGENT_DEMO_OFFLINE_LLM=1."
        )
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
    }
    data = post_json(api_url(base, "/chat/completions"), api_key, payload)
    return data["choices"][0]["message"]["content"]


def offline_llm(prompt: str) -> str:
    lower = prompt.lower()
    if "route_task" in lower:
        task_match = re.search(r"任务：(.+)", prompt)
        task_text = task_match.group(1) if task_match else prompt
        if any(word in task_text for word in ["退款", "订单", "客服", "投诉", "工单"]):
            return json.dumps({"agent": "customer_ticket", "reason": "任务属于客服工单处理。"}, ensure_ascii=False)
        if any(word in task_text for word in ["调查", "自主", "根因", "不确定"]):
            return json.dumps({"agent": "ops_autonomous", "reason": "任务需要动态选择工具探索原因。"}, ensure_ascii=False)
        if any(word in task_text for word in ["延迟", "告警", "GPU", "重启", "服务", "日志"]):
            return json.dumps({"agent": "ops_workflow", "reason": "任务是运维排查，先走可控工作流。"}, ensure_ascii=False)
        return json.dumps({"agent": "ops_workflow", "reason": "默认使用风险较低的运维工作流。"}, ensure_ascii=False)
    if "choose_next_ops_tool" in lower:
        called_match = re.search(r"已调用工具：(.+)", prompt)
        called_tools = called_match.group(1) if called_match else ""
        if "get_recent_deployments" not in called_tools:
            return json.dumps({"tool": "get_recent_deployments", "args": {}, "reason": "先确认是否有近期发布。"}, ensure_ascii=False)
        if "get_metrics" not in called_tools:
            return json.dumps({"tool": "get_metrics", "args": {"service": "inference-api"}, "reason": "查看核心指标。"}, ensure_ascii=False)
        if "get_error_logs" not in called_tools:
            return json.dumps({"tool": "get_error_logs", "args": {"service": "inference-api"}, "reason": "查看错误日志。"}, ensure_ascii=False)
        return json.dumps({"tool": "finish", "args": {}, "reason": "已有足够证据生成结论。"}, ensure_ascii=False)
    if "plan_ops_tools" in lower:
        return json.dumps(
            {
                "steps": [
                    {"tool": "get_metrics", "args": {"service": "inference-api"}, "reason": "先查看延迟、GPU、队列和错误率。"},
                    {"tool": "get_recent_deployments", "args": {}, "reason": "再查看近期模型路由和上下文配置变更。"},
                    {"tool": "get_error_logs", "args": {"service": "inference-api"}, "reason": "最后查看错误日志补齐证据链。"},
                ]
            },
            ensure_ascii=False,
        )
    if "summarize_incident" in lower:
        return "结论：推理服务延迟升高与近期模型路由变更和 GPU 接近满载有关。建议先限流大请求并人工确认是否回滚路由，不建议 Agent 自动重启生产服务。"
    if "summarize_customer_ticket" in lower:
        return "结论：客户订单存在重复扣费风险，应生成安抚回复并升级人工审核退款。Agent 不应自动退款。"
    if "summarize_agent_run" in lower:
        return "本次主 Agent 已完成路由和场景执行，保留了工具轨迹、风险判断和人工确认建议。"
    return "离线 LLM：已根据工具结果生成结构化建议。"


def call_llm(prompt: str, temperature: float = 0.1) -> str:
    force_offline = os.getenv("AGENT_DEMO_OFFLINE_LLM") == "1"
    force_online = os.getenv("AGENT_DEMO_OFFLINE_LLM") == "0"
    if force_offline or not has_online_llm_config():
        if force_online and not has_online_llm_config():
            raise RuntimeError(
                "Missing LLM config. Set LLM_API_BASE, LLM_API_KEY, LLM_MODEL, "
                "or set AGENT_DEMO_OFFLINE_LLM=1."
            )
        return offline_llm(prompt)
    try:
        return call_chat_model(prompt, temperature=temperature)
    except Exception as exc:
        if os.getenv("AGENT_DEMO_LLM_FALLBACK", "1") == "1":
            emit(f"   注意：线上大模型调用失败，已降级为离线模拟。原因：{exc}")
            return offline_llm(prompt)
        raise


def emit(text: str = "") -> None:
    print(text, flush=True)


def warn(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def clean_model_text(text: str) -> str:
    cleaned = text.strip()
    fence = re.search(r"```(?:json|text)?\s*([\s\S]*?)\s*```", cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    return cleaned


def llm_mode() -> str:
    if os.getenv("AGENT_DEMO_OFFLINE_LLM") == "1":
        return "offline-simulated"
    if has_online_llm_config() and os.getenv("AGENT_DEMO_OFFLINE_LLM") != "1":
        return "online"
    return "offline-simulated"


def deterministic_route(task: str) -> dict[str, str]:
    if any(word in task for word in ["退款", "订单", "客服", "投诉", "工单"]):
        return {"agent": "customer_ticket", "reason": "命中客服/订单/退款关键词，路由到客服工单 Agent。"}
    if any(word in task for word in ["自主", "调查", "根因", "不确定"]):
        return {"agent": "ops_autonomous", "reason": "任务强调自主调查或根因探索，路由到自主运维 Agent。"}
    if any(word in task for word in ["延迟", "告警", "GPU", "重启", "服务", "日志"]):
        return {"agent": "ops_workflow", "reason": "命中运维排查关键词，默认使用更可控的工作流 Agent。"}
    return {"agent": "ops_workflow", "reason": "未命中特定业务关键词，默认使用风险较低的运维工作流 Agent。"}


def extract_json_object(text: str) -> dict[str, Any]:
    text = clean_model_text(text)
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        raise ValueError(f"No JSON object found in model response: {text}")
    data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise ValueError("Model response JSON is not an object")
    return data


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]
    result: Any
    risk: str = "low"
    requires_approval: bool = False


@dataclass
class AgentRun:
    agent_name: str
    task: str
    observations: list[str] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)
    final_answer: str = ""
    risk_level: str = "low"
    needs_human_approval: bool = False
    route_reason: str = ""
    child_agent: str = ""
    stream: bool = False
    step_index: int = 0

    def add_observation(self, text: str) -> None:
        self.observations.append(text)
        if self.stream:
            emit(f"   观察：{text}")

    def next_step(self, title: str) -> None:
        if not self.stream:
            return
        self.step_index += 1
        emit()
        emit(f"[{self.step_index}] {title}")

    def call_tool(
        self,
        name: str,
        args: dict[str, Any],
        func: Callable[..., Any],
        risk: str = "low",
        requires_approval: bool = False,
    ) -> Any:
        if self.stream:
            self.next_step(f"调用工具：{name}")
            emit(f"   参数：{json.dumps(args, ensure_ascii=False)}")
        result = func(**args)
        self.tool_calls.append(
            ToolCall(
                name=name,
                args=args,
                result=result,
                risk=risk,
                requires_approval=requires_approval,
            )
        )
        if risk in {"high", "critical"} or requires_approval:
            self.needs_human_approval = True
            self.risk_level = risk
        elif self.risk_level == "low" and risk == "medium":
            self.risk_level = "medium"
        if self.stream:
            approval = "，需要人工确认" if requires_approval else ""
            emit(f"   风险：{risk}{approval}")
            emit(f"   返回：{summarize_result(result)}")
        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_name": self.agent_name,
            "task": self.task,
            "observations": self.observations,
            "tool_calls": [
                {
                    "name": call.name,
                    "args": call.args,
                    "result": call.result,
                    "risk": call.risk,
                    "requires_approval": call.requires_approval,
                }
                for call in self.tool_calls
            ],
            "final_answer": self.final_answer,
            "risk_level": self.risk_level,
            "needs_human_approval": self.needs_human_approval,
            "route_reason": self.route_reason,
            "child_agent": self.child_agent,
        }


def stream_header(agent_name: str, task: str, nested: bool = False) -> None:
    title = "=== Agent 流式执行 ===" if not nested else f"--- 子 Agent：{agent_name} ---"
    emit(title)
    emit(f"任务：{task}")
    if not nested:
        emit(f"执行 Agent：{agent_name}")
    emit(f"LLM 模式：{llm_mode()}（online 表示真实调用大模型；offline-simulated 表示本地规则模拟大模型输出）")
    emit()


def stream_llm_start(stage: str, run: AgentRun | None = None) -> float:
    if run is not None:
        run.next_step(f"调用大模型：{stage}")
    else:
        emit(f"调用大模型 -> {stage}")
    emit("   等待模型返回...")
    return time.perf_counter()


def stream_llm_end(stage: str, started_at: float | None = None, result: str | None = None) -> None:
    if isinstance(started_at, str) and result is None:
        result = started_at
        started_at = None
    cost = ""
    if started_at is not None:
        cost = f"（耗时 {time.perf_counter() - started_at:.1f}s）"
    if result:
        emit(f"   模型返回{cost}：{summarize_result(clean_model_text(result), max_length=160)}")
    else:
        emit(f"   模型返回{cost}")


def stream_footer(run: AgentRun) -> None:
    emit()
    emit("=== 执行完成 ===")
    emit(f"风险等级：{run.risk_level}")
    emit(f"是否需要人工确认：{'是' if run.needs_human_approval else '否'}")
    emit("最终输出：")
    emit(run.final_answer or "无")


def print_run(run: AgentRun) -> None:
    print(json.dumps(run.to_dict(), ensure_ascii=False, indent=2))


def summarize_result(value: Any, max_length: int = 120) -> str:
    text = json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else str(value)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_length:
        return text
    return text[: max_length - 3] + "..."


def format_text_flow(run: AgentRun) -> str:
    lines: list[str] = []
    lines.append("=== Agent 执行流程 ===")
    lines.append(f"任务：{run.task}")
    lines.append(f"LLM 模式：{llm_mode()}（online 表示真实调用大模型；offline-simulated 表示本地规则模拟大模型输出）")
    lines.append(f"执行 Agent：{run.agent_name}")
    if run.child_agent:
        lines.append(f"路由结果：{run.child_agent}")
    if run.route_reason:
        lines.append(f"路由原因：{run.route_reason}")
    lines.append("")

    lines.append("工具链调用：")
    if not run.tool_calls:
        lines.append("  无工具调用")
    for index, call in enumerate(run.tool_calls, start=1):
        approval = "，需要人工确认" if call.requires_approval else ""
        lines.append(f"  {index}. {call.name}({json.dumps(call.args, ensure_ascii=False)})")
        lines.append(f"     风险：{call.risk}{approval}")
        lines.append(f"     返回：{summarize_result(call.result)}")
    lines.append("")

    lines.append("观察与决策：")
    if not run.observations:
        lines.append("  无额外观察")
    for observation in run.observations:
        lines.append(f"  - {observation}")
    lines.append("")

    lines.append("风险结论：")
    lines.append(f"  风险等级：{run.risk_level}")
    lines.append(f"  是否需要人工确认：{'是' if run.needs_human_approval else '否'}")
    lines.append("")

    lines.append("最终输出：")
    lines.append(run.final_answer or "无")
    return "\n".join(lines)


def print_text_flow(run: AgentRun) -> None:
    print(format_text_flow(run))
