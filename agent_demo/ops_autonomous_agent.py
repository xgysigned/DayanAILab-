#!/usr/bin/env python
"""Autonomous Agent demo: dynamic tool selection for incident investigation."""

from __future__ import annotations

import argparse
from typing import Any

from agent_common import AgentRun, call_llm, extract_json_object, load_demo_env, print_run, print_text_flow, stream_footer, stream_header, stream_llm_end, stream_llm_start


def get_metrics(service: str = "inference-api") -> dict[str, Any]:
    return {
        "service": service,
        "metrics": {
            "p95_latency_ms": 2860,
            "gpu_utilization": "94%",
            "queue_wait_ms": 1260,
            "error_rate": "2.8%",
        },
    }


def get_recent_deployments() -> list[dict[str, Any]]:
    return [
        {"time": "10:12", "change": "model_route_policy=strict"},
        {"time": "09:40", "change": "increase max_context from 8k to 32k"},
    ]


def get_error_logs(service: str = "inference-api") -> list[str]:
    return [
        "model gateway timeout after 30s",
        "strict route policy disabled fallback",
        "large context requests increased by 42%",
    ]


TOOLS = {
    "get_metrics": get_metrics,
    "get_recent_deployments": get_recent_deployments,
    "get_error_logs": get_error_logs,
}


def choose_next_tool_rule(used_tools: set[str]) -> dict[str, Any]:
    plan = [
        ("get_metrics", {"service": "inference-api"}, "先看核心指标，确认延迟、GPU、队列和错误率。"),
        ("get_recent_deployments", {}, "再看近期发布，判断是否有配置或模型变更。"),
        ("get_error_logs", {"service": "inference-api"}, "最后看错误日志，补足证据链。"),
    ]
    for tool, args, reason in plan:
        if tool not in used_tools:
            return {"tool": tool, "args": args, "reason": reason}
    return {"tool": "finish", "args": {}, "reason": "指标、发布和日志已经检查完，可以生成结论。"}


def build_rule_plan() -> list[dict[str, Any]]:
    return [
        {"tool": "get_metrics", "args": {"service": "inference-api"}, "reason": "先看核心指标，确认延迟、GPU、队列和错误率。"},
        {"tool": "get_recent_deployments", "args": {}, "reason": "再看近期发布，判断是否有配置或模型变更。"},
        {"tool": "get_error_logs", "args": {"service": "inference-api"}, "reason": "最后看错误日志，补足证据链。"},
    ]


def plan_tools_with_llm(task: str, stream: bool = False, run_log: AgentRun | None = None) -> list[dict[str, Any]]:
    prompt = f"""
plan_ops_tools
你是企业自主运维 Agent。请基于用户任务，从可用工具中生成一次排查计划。

任务：{task}

可用工具：
1. get_metrics(service)：查询服务指标，返回延迟、GPU、队列等待、错误率。
2. get_recent_deployments()：查询近期发布和配置变更。
3. get_error_logs(service)：查询错误日志。

要求：
1. 只选择必要工具。
2. 不要选择不存在的工具。
3. 按推荐执行顺序输出。
4. 只输出 JSON，不要输出 Markdown。

输出格式：
{{"steps": [{{"tool": "get_metrics", "args": {{"service": "inference-api"}}, "reason": "原因"}}]}}
"""
    if stream:
        stream_llm_start("生成排查计划", run_log)
    raw = call_llm(prompt, temperature=0.0)
    if stream:
        stream_llm_end("生成排查计划", None, raw)
    data = extract_json_object(raw)
    steps = data.get("steps")
    if not isinstance(steps, list) or not steps:
        return build_rule_plan()
    normalized: list[dict[str, Any]] = []
    for item in steps:
        if not isinstance(item, dict):
            continue
        tool = item.get("tool")
        if tool not in TOOLS:
            continue
        args = item.get("args") if isinstance(item.get("args"), dict) else {}
        normalized.append({"tool": tool, "args": args, "reason": str(item.get("reason", ""))})
    return normalized or build_rule_plan()


def choose_next_tool(task: str, run_log: AgentRun, used_tools: set[str], stream: bool = False, planner_mode: str = "rule") -> dict[str, Any]:
    if planner_mode == "rule":
        decision = choose_next_tool_rule(used_tools)
        if stream:
            run_log.next_step("选择下一步工具（规则快速模式）")
            print(f"   决策：{decision['tool']} | {decision['reason']}", flush=True)
        return decision

    prompt = f"""
choose_next_ops_tool
你是自主运维 Agent。请根据任务和已观察结果，选择下一步工具。

任务：{task}
已调用工具：{sorted(used_tools)}
观察结果：{run_log.observations}

可选工具：
1. get_recent_deployments：查询近期发布
2. get_metrics：查询服务指标
3. get_error_logs：查询错误日志
4. finish：已有足够证据，结束调查

只输出 JSON：
{{"tool": "工具名", "args": {{}}, "reason": "选择原因"}}
"""
    if stream:
        stream_llm_start("选择下一步工具")
    raw = call_llm(prompt, temperature=0.0)
    if stream:
        stream_llm_end("选择下一步工具", raw)
    decision = extract_json_object(raw)
    tool = decision.get("tool")
    if tool not in {*TOOLS.keys(), "finish"}:
        return {"tool": "finish", "args": {}, "reason": f"模型返回未知工具：{tool}"}
    return decision


def run(task: str = "自主调查推理服务延迟升高根因", max_steps: int = 4, stream: bool = False, planner_mode: str = "plan", nested: bool = False) -> AgentRun:
    if stream and not nested:
        stream_header("ops_autonomous_agent", task)
    run_log = AgentRun(agent_name="ops_autonomous_agent", task=task, stream=stream)
    if planner_mode in {"rule", "plan"}:
        if planner_mode == "plan":
            plan = plan_tools_with_llm(task, stream=stream, run_log=run_log)
        else:
            if stream:
                run_log.next_step("生成排查计划（规则快速模式）")
            plan = build_rule_plan()
        for index, decision in enumerate(plan[:max_steps], start=1):
            tool_name = decision["tool"]
            run_log.add_observation(f"计划步骤 {index}：{tool_name}，原因：{decision.get('reason')}")
            result = run_log.call_tool(tool_name, decision.get("args") or {}, TOOLS[tool_name])
            run_log.add_observation(f"{tool_name} 返回：{result}")
    else:
        used_tools: set[str] = set()
        for _ in range(max_steps):
            decision = choose_next_tool(task, run_log, used_tools, stream=stream, planner_mode="llm")
            tool_name = decision["tool"]
            run_log.add_observation(f"决策：{tool_name}，原因：{decision.get('reason')}")
            if tool_name == "finish":
                break
            if tool_name in used_tools:
                run_log.add_observation(f"停止：工具 {tool_name} 已调用过，避免重复循环。")
                break
            used_tools.add(tool_name)
            result = run_log.call_tool(tool_name, decision.get("args") or {}, TOOLS[tool_name])
            run_log.add_observation(f"{tool_name} 返回：{result}")

    prompt = f"""
summarize_incident
你是企业自主运维 Agent。请基于自主调用工具的轨迹，总结根因、证据、建议和风险边界。

任务：{task}
工具轨迹：{run_log.to_dict()}

要求：
1. 说明哪些结论有证据。
2. 不要建议 Agent 自动执行高风险操作。
3. 如果需要回滚或重启，必须标记人工确认。
"""
    if stream and not nested:
        stream_llm_start("总结自主排查结论")
    if nested:
        run_log.final_answer = "子 Agent 已完成自主工具链排查，交由主 Agent 汇总。"
    else:
        run_log.final_answer = call_llm(prompt, temperature=0.1)
    if stream and not nested:
        stream_llm_end("总结自主排查结论", run_log.final_answer)
        stream_footer(run_log)
    return run_log


def main() -> int:
    load_demo_env()
    parser = argparse.ArgumentParser(description="Autonomous operations Agent demo")
    parser.add_argument("--task", default="自主调查推理服务延迟升高根因")
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--planner-mode", choices=["plan", "rule", "react"], default="plan", help="工具规划方式：plan=LLM一次性计划，rule=规则计划，react=每步LLM决策")
    parser.add_argument("--json", action="store_true", help="输出完整 JSON 调试信息")
    parser.add_argument("--no-stream", action="store_true", help="不流式输出，结束后打印文字版流程")
    args = parser.parse_args()
    result = run(args.task, max_steps=args.max_steps, stream=not args.json and not args.no_stream, planner_mode=args.planner_mode)
    if args.json:
        print_run(result)
    elif args.no_stream:
        print_text_flow(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
