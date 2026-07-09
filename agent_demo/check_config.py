#!/usr/bin/env python
"""Check Agent demo LLM runtime config without printing secrets."""

from __future__ import annotations

import argparse
import os

from agent_common import call_llm, has_online_llm_config, llm_mode, load_demo_env


def mask(value: str | None, keep: int = 6) -> str:
    if not value:
        return "NOT SET"
    if len(value) <= keep * 2:
        return "***"
    return f"{value[:keep]}...{value[-keep:]}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Check Agent demo LLM config")
    parser.add_argument("--smoke-test", action="store_true", help="真实发起一次最小 LLM 调用")
    args = parser.parse_args()

    load_demo_env()
    print("=== Agent Demo 配置检查 ===")
    print(f"LLM 模式：{llm_mode()}")
    print(f"LLM_API_BASE：{os.getenv('LLM_API_BASE') or 'NOT SET'}")
    print(f"LLM_API_KEY：{mask(os.getenv('LLM_API_KEY'))}")
    print(f"LLM_MODEL：{os.getenv('LLM_MODEL') or 'NOT SET'}")
    print(f"AGENT_DEMO_OFFLINE_LLM：{os.getenv('AGENT_DEMO_OFFLINE_LLM') or 'NOT SET'}")
    print(f"线上配置是否完整：{'是' if has_online_llm_config() else '否'}")

    if args.smoke_test:
        if os.getenv("AGENT_DEMO_OFFLINE_LLM") != "0":
            print("\n跳过 smoke test：AGENT_DEMO_OFFLINE_LLM 不是 0。")
            return 0
        print("\n开始 smoke test：向大模型发送一次最小请求...")
        answer = call_llm("请只回复：Agent demo online ok", temperature=0.0)
        print("模型返回：")
        print(answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

