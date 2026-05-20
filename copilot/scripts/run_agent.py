#!/usr/bin/env python3
"""Agent demo — query metrics via LangChain tools."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from copilot.agent.tools import build_tools
from ivp.logging_utils import setup_logger

logger = setup_logger("copilot_agent")


def main() -> int:
    if not os.environ.get("DASHSCOPE_API_KEY"):
        logger.info("No API key — running tools directly")
        from copilot.agent.tools import tool_list_checkpoints, tool_read_station_metrics

        print(tool_read_station_metrics())
        print(tool_list_checkpoints())
        return 0

    from langchain.agents import AgentType, initialize_agent
    from langchain_community.llms import Tongyi

    llm = Tongyi(model="qwen-max", dashscope_api_key=os.environ["DASHSCOPE_API_KEY"])
    tools = build_tools()
    agent = initialize_agent(tools, llm, agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION, verbose=True)
    print(agent.run("工位A最新的训练指标是什么？"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
