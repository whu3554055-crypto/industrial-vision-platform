"""Summarize orchestrator production_run.json for operators / Copilot."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.config_loader import load_yaml
from ivp.paths import get_project_root


def load_production_run(path: Path | None = None) -> dict:
    run_path = path or (get_project_root() / "results" / "orchestrator" / "production_run.json")
    if not run_path.exists():
        raise FileNotFoundError(f"No production run at {run_path}")
    with open(run_path, "r", encoding="utf-8") as f:
        return json.load(f)


def summarize_template(run: dict) -> str:
    part = run.get("part_id", "未知")
    overall = run.get("overall_verdict", "UNKNOWN")
    lines = [
        f"【检验摘要】工件 {part}，综合判定：{overall}",
        "",
    ]
    for s in run.get("stations", []):
        name = s.get("station", "")
        verdict = s.get("verdict", "")
        msg = s.get("message", "")
        lines.append(f"- {name}: {verdict} — {msg}")
    ng = [s for s in run.get("stations", []) if s.get("verdict") == "NG"]
    if ng:
        lines.extend(["", "【不合格工位】", *[f"  · {s['station']}: {s['message']}" for s in ng]])
    elif overall == "OK":
        lines.extend(["", "五工位均通过，可放行。"])
    return "\n".join(lines)


def summarize_with_llm(run: dict, config_path: Path | None = None) -> str:
    import os

    api_key = os.environ.get("DASHSCOPE_API_KEY")
    if not api_key:
        return summarize_template(run) + "\n\n（未配置 DASHSCOPE_API_KEY，以上为模板摘要）"

    cfg = load_yaml(config_path or ROOT / "copilot" / "config.yaml")
    from langchain_community.chat_models import ChatTongyi
    from langchain_core.messages import HumanMessage

    llm = ChatTongyi(model=cfg.get("llm", {}).get("model", "qwen-plus"), dashscope_api_key=api_key)
    payload = json.dumps(run, ensure_ascii=False, indent=2)
    prompt = (
        "你是冲压件视觉质检产线工程师。根据以下 JSON 检验结果，"
        "用 3–6 句中文写操作员可读的检验摘要：综合结论、各工位要点、若有 NG 说明处置建议。\n\n"
        f"{payload}"
    )
    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        return str(getattr(response, "content", response))
    except Exception as e:
        return summarize_template(run) + f"\n\n（LLM 调用失败: {e}）"


def summarize_production_run(
    path: Path | None = None,
    *,
    use_llm: bool = False,
    config_path: Path | None = None,
) -> str:
    run = load_production_run(path)
    if use_llm:
        return summarize_with_llm(run, config_path)
    return summarize_template(run)
