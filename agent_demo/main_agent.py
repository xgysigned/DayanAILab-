#!/usr/bin/env python
"""Master Agent demo: route enterprise tasks to specialized scenario Agents."""

from __future__ import annotations

import argparse
import json

from agent_common import AgentRun, call_llm, deterministic_route, extract_json_object, load_demo_env, print_run, print_text_flow, stream_footer, stream_header, stream_llm_end, stream_llm_start
import customer_ticket_agent
import ops_autonomous_agent
import ops_workflow_agent


AGENTS = {
    "ops_workflow": ops_workflow_agent.run,
    "ops_autonomous": ops_autonomous_agent.run,
    "customer_ticket": customer_ticket_agent.run,
}


def route_task(task: str, stream: bool = False, routing_mode: str = "rule") -> dict[str, str]:
    if routing_mode == "rule":
        if stream:
            print("[1] 主 Agent 路由（规则快速模式）", flush=True)
        decision = deterministic_route(task)
        if stream:
            print(f"   路由结果：{decision['agent']}", flush=True)
            print(f"   原因：{decision['reason']}", flush=True)
        return decision

    prompt = f"""
route_task
你是主 Agent，负责把企业任务分配给专门场景 Agent。

任务：{task}

可选 Agent：
1. ops_workflow：运维告警固定流程排查，风险更可控。
2. ops_autonomous：运维问题自主探索，会动态选择工具。
3. customer_ticket：客服工单处理，涉及订单、退款和人工审核。

只输出 JSON：
{{"agent": "agent_name", "reason": "路由原因"}}
"""
    if stream:
        stream_llm_start("主 Agent 路由决策")
    raw = call_llm(prompt, temperature=0.0)
    if stream:
        stream_llm_end("主 Agent 路由决策", raw)
    decision = extract_json_object(raw)
    agent_name = str(decision.get("agent", "ops_workflow"))
    if agent_name not in AGENTS:
        agent_name = "ops_workflow"
    return {"agent": agent_name, "reason": str(decision.get("reason", ""))}


def run(task: str, stream: bool = False, routing_mode: str = "rule", planner_mode: str = "plan") -> AgentRun:
    if stream:
        stream_header("main_agent", task)
    decision = route_task(task, stream=stream, routing_mode=routing_mode)
    if stream and routing_mode != "rule":
        print(f"路由结果：{decision['agent']} | {decision['reason']}", flush=True)
        print("", flush=True)
    if decision["agent"] == "ops_autonomous":
        child_run = ops_autonomous_agent.run(task, stream=stream, planner_mode=planner_mode, nested=True)
    elif decision["agent"] == "ops_workflow":
        child_run = ops_workflow_agent.run(task, stream=stream, nested=True)
    elif decision["agent"] == "customer_ticket":
        child_run = customer_ticket_agent.run(task, stream=stream, nested=True)
    else:
        child_run = AGENTS[decision["agent"]](task, stream=stream)
    master = AgentRun(agent_name="main_agent", task=task, stream=stream)
    master.child_agent = decision["agent"]
    master.route_reason = decision["reason"]
    master.add_observation(f"路由到 {decision['agent']}：{decision['reason']}")
    master.add_observation(f"子 Agent 风险等级：{child_run.risk_level}")
    master.needs_human_approval = child_run.needs_human_approval
    master.risk_level = child_run.risk_level
    if stream:
        stream_llm_start("主 Agent 汇总子 Agent 结果")
    master.final_answer = call_llm(
        f"""
summarize_agent_run
你是主 Agent，请汇总子 Agent 执行结果，说明路由原因、关键证据、风险和下一步建议。

主任务：{task}
路由决策：{decision}
子 Agent 结果：{json.dumps(child_run.to_dict(), ensure_ascii=False)}
""",
        temperature=0.1,
    )
    if stream:
        stream_llm_end("主 Agent 汇总子 Agent 结果", master.final_answer)
    master.tool_calls = child_run.tool_calls
    if stream:
        stream_footer(master)
    return master


def main() -> int:
    load_demo_env()
    parser = argparse.ArgumentParser(description="Master Agent routing demo")
    parser.add_argument("--task", default="推理服务延迟升高，请帮我排查原因并给处理建议")
    parser.add_argument("--routing-mode", choices=["rule", "llm"], default="rule", help="主 Agent 路由方式，默认 rule 更快更稳定")
    parser.add_argument("--planner-mode", choices=["plan", "rule", "react"], default="plan", help="自主 Agent 工具规划方式：plan=LLM一次性计划，rule=规则计划，react=每步LLM决策")
    parser.add_argument("--json", action="store_true", help="输出完整 JSON 调试信息")
    parser.add_argument("--no-stream", action="store_true", help="不流式输出，结束后打印文字版流程")
    args = parser.parse_args()
    result = run(args.task, stream=not args.json and not args.no_stream, routing_mode=args.routing_mode, planner_mode=args.planner_mode)
    if args.json:
        print_run(result)
    elif args.no_stream:
        print_text_flow(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
