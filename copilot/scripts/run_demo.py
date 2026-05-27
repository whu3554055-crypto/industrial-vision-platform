#!/usr/bin/env python3
"""Copilot Lite demo — RAG over vision SOP."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from copilot.rag_pipeline import run_query
from ivp.env_loader import load_dotenv
from ivp.logging_utils import setup_logger

load_dotenv(ROOT / ".env")

logger = setup_logger("copilot_demo")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("question", nargs="?", default="漏检增多应该怎么调参？")
    args = p.parse_args()

    logger.info("Question: %s", args.question)
    answer = run_query(args.question)
    print(answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
