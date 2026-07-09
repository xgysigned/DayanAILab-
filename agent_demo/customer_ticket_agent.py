#!/usr/bin/env python
"""Customer service Agent demo: ticket analysis with approval boundary."""

from __future__ import annotations

import argparse
from typing import Any

from agent_common import AgentRun, call_llm, load_demo_env, print_run, print_text_flow, stream_footer, stream_header, stream_llm_end, stream_llm_start


def get_ticket(ticket_id: str) -> dict[str, Any]:
    return {
        "ticket_id": ticket_id,
        "user_id": "U10086",
        "content": "客户反馈企业版套餐重复扣费，要求退款并补偿。",
        "channel": "enterprise_wechat",
    }


def get_order_history(user_id: str) -> list[dict[str, Any]]:
    return [
        {"order_id": "O-771", "amount": 9800, "status": "paid", "time": "2026-07-08 22:01"},
        {"order_id": "O-772", "amount": 9800, "status": "paid", "time": "2026-07-08 22:03"},
    ]


def get_policy(policy_name: str) -> dict[str, Any]:
    return {
        "policy": policy_name,
        "rule": "疑似重复扣费可生成退款建议，但金额超过 5000 元必须人工审核。",
    }


def create_reply_draft(ticket: dict[str, Any], orders: list[dict[str, Any]], policy: dict[str, Any]) -> dict[str, Any]:
    return {
        "reply": "您好，我们已看到疑似重复扣费记录，已为您升级人工审核。审核通过后会按企业版退款流程处理。",
        "reason": "存在两笔金额相同且时间接近的企业版订单，符合人工审核条件。",
        "must_review": True,
    }


def run(task: str = "处理客户重复扣费工单 T-9001", stream: bool = False, nested: bool = False) -> AgentRun:
    if stream and not nested:
        stream_header("customer_ticket_agent", task)
    run_log = AgentRun(agent_name="customer_ticket_agent", task=task, stream=stream)
    ticket = run_log.call_tool("get_ticket", {"ticket_id": "T-9001"}, get_ticket)
    orders = run_log.call_tool("get_order_history", {"user_id": ticket["user_id"]}, get_order_history)
    policy = run_log.call_tool("get_policy", {"policy_name": "refund"}, get_policy)
    draft = run_log.call_tool(
        "create_reply_draft",
        {"ticket": ticket, "orders": orders, "policy": policy},
        create_reply_draft,
        risk="high",
        requires_approval=True,
    )

    prompt = f"""
summarize_customer_ticket
你是企业客服 Agent。请基于工单、订单、退款规则和回复草稿输出处理建议。

工单：{ticket}
订单：{orders}
规则：{policy}
回复草稿：{draft}

要求：
1. 说明为什么不能自动退款。
2. 给出客服可用的回复建议。
3. 标记人工审核项。
"""
    if stream and not nested:
        stream_llm_start("总结客服工单处理建议")
    if nested:
        run_log.final_answer = "子 Agent 已完成客服工单工具链处理，交由主 Agent 汇总。"
    else:
        run_log.final_answer = call_llm(prompt, temperature=0.1)
    if stream and not nested:
        stream_llm_end("总结客服工单处理建议", run_log.final_answer)
        stream_footer(run_log)
    return run_log


def main() -> int:
    load_demo_env()
    parser = argparse.ArgumentParser(description="Customer ticket Agent demo")
    parser.add_argument("--task", default="处理客户重复扣费工单 T-9001")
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
