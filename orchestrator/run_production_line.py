#!/usr/bin/env python3
"""Sequential fake production line: one part through stations A→E."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.logging_utils import setup_logger
from ivp.metrics_io import save_metrics
from orchestrator.generate_report import main as generate_report_main
from orchestrator.production_runners import run_production_line

logger = setup_logger("production_line")


def main() -> int:
    p = argparse.ArgumentParser(description="Run sequential A→E production line demo.")
    p.add_argument("--config", type=Path, default=ROOT / "orchestrator" / "production_line.yaml")
    p.add_argument("--no-report", action="store_true", help="Skip HTML report generation")
    args = p.parse_args()

    config_path = args.config if args.config.is_absolute() else (ROOT / args.config).resolve()

    import yaml

    with open(config_path, "r", encoding="utf-8") as f:
        line_cfg = yaml.safe_load(f)

    logger.info("Production line start — part %s", line_cfg.get("part_id"))
    result = run_production_line(line_cfg)
    result["timestamp"] = datetime.now(timezone.utc).isoformat()
    result["config"] = str(config_path.relative_to(ROOT)).replace("\\", "/")

    out_json = ROOT / "results" / "orchestrator" / "production_run.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    save_metrics("orchestrator", "production_run", result)
    logger.info("Wrote %s", out_json)

    for s in result["stations"]:
        logger.info(
            "[%s] %s — %s — %s",
            "OK" if s["verdict"] != "NG" else "FAIL",
            s["station"],
            s["verdict"],
            s["message"],
        )
    logger.info("Overall verdict: %s", result["overall_verdict"])

    if not args.no_report:
        sys.argv = ["generate_report", "--input", str(out_json)]
        generate_report_main()

    # 流程跑通即成功；工件 NG/OK 见 overall_verdict 与报告
    failed = [s for s in result["stations"] if not s.get("ok", False)]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
