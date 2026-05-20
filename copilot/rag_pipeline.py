"""Copilot RAG pipeline using LangChain."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
COPILOT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from copilot.rag.index_builder import build_or_load_index
from copilot.rag.qa_chain import answer_question


def run_query(question: str, config_path: Path | None = None) -> str:
    cfg_path = config_path or COPILOT_ROOT / "config.yaml"
    index, chunks = build_or_load_index(cfg_path)
    return answer_question(question, index, chunks, cfg_path)
