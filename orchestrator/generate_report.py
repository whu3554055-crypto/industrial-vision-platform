#!/usr/bin/env python3
"""Generate HTML inspection report from production line run JSON."""

from __future__ import annotations

import argparse
import html
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.logging_utils import setup_logger

logger = setup_logger("inspection_report")

VERDICT_STYLE = {
    "OK": ("#16a34a", "通过"),
    "NG": ("#dc2626", "不合格"),
    "SKIP": ("#6b7280", "跳过"),
}


def _badge(verdict: str) -> str:
    color, label = VERDICT_STYLE.get(verdict, ("#6b7280", verdict))
    return f'<span style="color:{color};font-weight:bold;">{label}</span>'


def render_html(run: dict) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    part_id = html.escape(str(run.get("part_id", "")))
    overall = run.get("overall_verdict", "UNKNOWN")
    oc, ol = VERDICT_STYLE.get(overall, ("#6b7280", overall))

    rows = []
    for s in run.get("stations", []):
        sid = html.escape(s.get("station", ""))
        verdict = s.get("verdict", "")
        msg = html.escape(s.get("message", ""))
        details = html.escape(json.dumps(s.get("details", {}), ensure_ascii=False, indent=2))
        rows.append(
            f"<tr><td>{sid}</td><td>{_badge(verdict)}</td><td>{msg}</td>"
            f"<td><pre style='margin:0;font-size:12px'>{details}</pre></td></tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8"/>
  <title>检验日报 — {part_id}</title>
  <style>
    body {{ font-family: "Segoe UI", sans-serif; margin: 24px; color: #111; }}
    h1 {{ font-size: 1.4rem; }}
    .overall {{ font-size: 1.2rem; padding: 12px; border-radius: 8px;
                background: #f3f4f6; border-left: 6px solid {oc}; }}
    table {{ border-collapse: collapse; width: 100%; margin-top: 16px; }}
    th, td {{ border: 1px solid #e5e7eb; padding: 8px; vertical-align: top; text-align: left; }}
    th {{ background: #f9fafb; }}
    footer {{ margin-top: 24px; color: #6b7280; font-size: 12px; }}
  </style>
</head>
<body>
  <h1>Industrial Vision Platform — 检验日报</h1>
  <p>工件号：<strong>{part_id}</strong> &nbsp;|&nbsp; 生成时间：{ts}</p>
  <div class="overall">综合判定：<span style="color:{oc};font-weight:bold;">{ol}</span>
    ({html.escape(overall)})</div>
  <p>{html.escape(run.get("description", ""))}</p>
  <table>
    <thead><tr><th>工位</th><th>判定</th><th>摘要</th><th>明细</th></tr></thead>
    <tbody>{"".join(rows)}</tbody>
  </table>
  <footer>IVP orchestrator — Phase 4 假产线演示报告</footer>
</body>
</html>"""


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=ROOT / "results" / "orchestrator" / "production_run.json")
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()

    if not args.input.exists():
        logger.error("Missing input: %s", args.input)
        return 1

    with open(args.input, "r", encoding="utf-8") as f:
        run = json.load(f)

    out = args.output
    if out is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = ROOT / "results" / "orchestrator" / "reports" / f"inspection_{stamp}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(run), encoding="utf-8")
    logger.info("Report: %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
