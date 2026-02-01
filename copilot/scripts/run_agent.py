#!/usr/bin/env python3
"""Agent demo — query metrics via LangChain tools."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from copilot.agent.tools import build_tools, tool_list_checkpoints, tool_read_station_metrics
from ivp.config_loader import load_yaml
from ivp.env_loader import load_dotenv
from ivp.logging_utils import setup_logger

load_dotenv(ROOT / ".env")
logger = setup_logger("copilot_agent")

DEFAULT_QUESTION = "工位A最新的训练指标是什么？"


def _run_tools_directly() -> int:
    print(tool_read_station_metrics())
    print(tool_list_checkpoints())
    return 0


def _extract_answer(result) -> str:
    if isinstance(result, dict) and "messages" in result:
        for msg in reversed(result["messages"]):
            content = getattr(msg, "content", None)
            if content:
                return str(content)
    return str(result)


def main() -> int:
    api_key = os.environ.get("DASHSCOPE_API_KEY")
    if not api_key:
        logger.info("No API key — running tools directly")
        return _run_tools_directly()

    cfg = load_yaml(ROOT / "copilot" / "config.yaml")
    model = cfg.get("llm", {}).get("model", "qwen-plus")

    try:
        from langchain.agents import create_agent
        from langchain_community.chat_models import ChatTongyi

        llm = ChatTongyi(model=model, dashscope_api_key=api_key)
        agent = create_agent(
            llm,
            build_tools(),
            system_prompt="你是工业视觉平台运维助手。优先调用工具读取指标，再用中文简洁回答。",
        )
        result = agent.invoke({"messages": [("user", DEFAULT_QUESTION)]})
        print(_extract_answer(result))
        return 0
    except Exception as e:
        logger.warning("Agent failed (%s) — falling back to direct tools", e)
        return _run_tools_directly()


if __name__ == "__main__":
    raise SystemExit(main())
