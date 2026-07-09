#!/usr/bin/env python
"""Workflow Agent demo: fixed operations incident investigation."""

from __future__ import annotations

import argparse
from typing import Any

from agent_common import AgentRun, call_llm, load_demo_env, print_run, print_text_flow, stream_footer, stream_header, stream_llm_end, stream_llm_start


def get_alert(alert_id: str) -> dict[str, Any]:
    alerts = {
        "ALERT-1001": {
            "service": "inference-api",
            "level": "critical",
            "message": "P95 latency above 2500ms for 10 minutes",
        }
    }
    return alerts.get(alert_id, alerts["ALERT-1001"])


def get_metrics(service: str) -> dict[str, Any]:
    return {
        "service": service,
        "p95_latency_ms": 2860,
        "error_rate": "2.8%",
        "gpu_utilization": "94%",
        "request_qps": 1380,
    }


def get_recent_deployments(service: str) -> list[dict[str, Any]]:
    return [
        {
            "time": "2026-07-09 10:12",
            "service": service,
            "change": "模型路由权重从 glm-4-air 调整到 glm-4-plus",
            "operator": "release-bot",
        }
    ]


def get_error_logs(service: str) -> list[str]:
    return [
        f"{service} timeout calling model gateway, request_id=req-7712",
        f"{service} queue wait exceeded 1200ms, gpu_pool=pool-a",
        f"{service} fallback model not triggered because route policy is strict",
    ]


def propose_actions() -> list[dict[str, Any]]:
    return [
        {"action": "limit_large_requests", "risk": "medium", "approval": False},
        {"action": "rollback_model_route", "risk": "high", "approval": True},
        {"action": "restart_production_service", "risk": "high", "approval": True},
    ]


def run(task: str = "排查 ALERT-1001 推理服务延迟升高", stream: bool = False, nested: bool = False) -> AgentRun:
    if stream and not nested:
        stream_header("ops_workflow_agent", task)
    run_log = AgentRun(agent_name="ops_workflow_agent", task=task, stream=stream)
    alert = run_log.call_tool("get_alert", {"alert_id": "ALERT-1001"}, get_alert)
    service = alert["service"]
    run_log.add_observation(f"收到 {service} 的 {alert['level']} 告警：{alert['message']}")

    metrics = run_log.call_tool("get_metrics", {"service": service}, get_metrics)
    deployments = run_log.call_tool("get_recent_deployments", {"service": service}, get_recent_deployments)
    logs = run_log.call_tool("get_error_logs", {"service": service}, get_error_logs)
    actions = run_log.call_tool("propose_actions", {}, propose_actions, risk="high", requires_approval=True)

    prompt = f"""
summarize_incident
你是企业运维 Agent。请基于工具结果生成排查结论、证据、建议动作和人工确认项。

告警：{alert}
指标：{metrics}
近期发布：{deployments}
日志：{logs}
候选动作：{actions}

要求：
1. 不要直接执行高风险动作。
2. 标明哪些动作需要人工确认。
3. 输出适合值班工程师阅读。
"""
    if stream and not nested:
        stream_llm_start("总结运维排查结论")
    if nested:
        run_log.final_answer = "子 Agent 已完成运维工具链排查，交由主 Agent 汇总。"
    else:
        run_log.final_answer = call_llm(prompt, temperature=0.1)
    if stream and not nested:
        stream_llm_end("总结运维排查结论", run_log.final_answer)
        stream_footer(run_log)
    return run_log


def main() -> int:
    load_demo_env()
    parser = argparse.ArgumentParser(description="Workflow operations Agent demo")
    parser.add_argument("--task", default="排查 ALERT-1001 推理服务延迟升高")
    parser.add_argument("--json", action="store_true", help="输出完整 JSON 调试信息")
    parser.add_argument("--no-stream", action="store_true", help="不流式输出，结束后打印文字版流程")
    args = parser.parse_args()
    result = run(args.task, stream=not args.json and not args.no_stream)
    if args.json:
        print_run(result)
    elif args.no_stream:
        print_text_flow(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
