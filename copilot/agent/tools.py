"""LangChain Agent tools for vision platform ops."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.paths import get_project_root, results_dir


def tool_read_station_metrics(station: str = "station_a") -> str:
    path = results_dir(station) / "train_metrics.json"
    if not path.exists():
        return f"No metrics at {path}"
    with open(path, "r", encoding="utf-8") as f:
        return json.dumps(json.load(f), indent=2, ensure_ascii=False)


def tool_read_production_run() -> str:
    from copilot.production_summary import load_production_run, summarize_template

    path = get_project_root() / "results" / "orchestrator" / "production_run.json"
    if not path.exists():
        return f"No production run at {path} — run orchestrator/run_production_line.py first"
    run = load_production_run(path)
    return summarize_template(run)


def tool_list_checkpoints() -> str:
    ckpt = get_project_root() / "checkpoints"
    if not ckpt.exists():
        return "No checkpoints directory"
    files = [str(p.relative_to(ckpt)) for p in ckpt.rglob("*.pt")]
    return "\n".join(files) or "empty"


def build_tools():
    from langchain.tools import tool

    @tool
    def read_training_metrics(station: str = "station_a") -> str:
        """Read latest training metrics JSON for a station."""
        return tool_read_station_metrics(station)

    @tool
    def list_model_checkpoints() -> str:
        """List available .pt checkpoint files."""
        return tool_list_checkpoints()

    @tool
    def read_production_inspection_summary() -> str:
        """Read latest fake production line A→E inspection summary."""
        return tool_read_production_run()

    return [read_training_metrics, list_model_checkpoints, read_production_inspection_summary]
