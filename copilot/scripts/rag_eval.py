#!/usr/bin/env python3
"""RAG Top-K retrieval hit-rate self-test against golden questions."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.config_loader import load_yaml
from ivp.logging_utils import setup_logger
from ivp.metrics_io import save_metrics

logger = setup_logger("rag_eval")


def _hit(question: str, keywords: list[str], top_k: int, index) -> tuple[bool, list[str]]:
    docs = index.similarity_search(question, k=top_k)
    snippets = [d.page_content for d in docs]
    merged = "\n".join(snippets).lower()
    matched = [kw for kw in keywords if kw.lower() in merged]
    return bool(matched), snippets


def run_eval(config_path: Path, golden_path: Path, top_k: int = 5) -> dict:
    from copilot.rag.index_builder import build_or_load_index

    cfg = load_yaml(config_path)
    golden = load_yaml(golden_path)
    index, _chunks = build_or_load_index(config_path)

    results = []
    hits = 0
    for item in golden.get("questions", []):
        ok, snippets = _hit(item["question"], item["keywords"], top_k, index)
        hits += int(ok)
        results.append(
            {
                "id": item["id"],
                "question": item["question"],
                "hit": ok,
                "keywords_expected": item["keywords"],
                "top_snippet_preview": snippets[0][:200] if snippets else "",
            }
        )

    total = len(results)
    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "top_k": top_k,
        "total": total,
        "hits": hits,
        "hit_rate": round(hits / total, 4) if total else 0.0,
        "pass_threshold": 0.8,
        "passed": (hits / total >= 0.8) if total else False,
        "results": results,
    }
    return report


def main() -> int:
    p = argparse.ArgumentParser(description="RAG Top-K golden-question hit rate eval.")
    p.add_argument("--config", type=Path, default=ROOT / "copilot" / "config.yaml")
    p.add_argument("--golden", type=Path, default=ROOT / "copilot" / "rag" / "golden_questions.yaml")
    p.add_argument("--top-k", type=int, default=None, help="Override config retrieval.top_k")
    p.add_argument("--output", type=Path, default=ROOT / "results" / "copilot" / "rag_eval.json")
    args = p.parse_args()

    cfg = load_yaml(args.config)
    top_k = args.top_k or cfg["retrieval"]["top_k"]

    report = run_eval(args.config, args.golden, top_k)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    save_metrics("copilot", "rag_eval", report)

    logger.info(
        "RAG Top-%d hit rate: %d/%d (%.0f%%) — %s",
        top_k,
        report["hits"],
        report["total"],
        report["hit_rate"] * 100,
        "PASS" if report["passed"] else "FAIL",
    )
    for r in report["results"]:
        mark = "OK" if r["hit"] else "MISS"
        logger.info("  [%s] %s — %s", mark, r["id"], r["question"])

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
