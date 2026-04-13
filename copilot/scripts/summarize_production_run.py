#!/usr/bin/env python3
"""Print LLM or template summary of latest production line run."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from copilot.production_summary import summarize_production_run
from ivp.env_loader import load_dotenv
from ivp.logging_utils import setup_logger

load_dotenv(ROOT / ".env")
logger = setup_logger("production_summary")


def main() -> int:
    p = argparse.ArgumentParser(description="Summarize production_run.json for operators.")
    p.add_argument("--input", type=Path, default=ROOT / "results" / "orchestrator" / "production_run.json")
    p.add_argument("--llm", action="store_true", help="Use DashScope LLM (needs API key)")
    p.add_argument("--config", type=Path, default=ROOT / "copilot" / "config.yaml")
    args = p.parse_args()

    try:
        text = summarize_production_run(args.input, use_llm=args.llm, config_path=args.config)
    except FileNotFoundError as e:
        logger.error("%s — run: python orchestrator\\run_production_line.py", e)
        return 1

    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
