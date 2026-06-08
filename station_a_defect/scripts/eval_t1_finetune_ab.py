#!/usr/bin/env python3
"""T1 权重回本机后：对 8n/11n 各跑 analyze_hard_cases --compare。

干什么：
  读取 checkpoints/station_a/ab/ 下双路 best.pt，自动跑难例对比验收，
  打印 per_class FN/FP 摘要（与 T0 定版对照）。

通俗类比：
  两位选手交卷后，用同一套阅卷标准（dedupe + per-class conf）各批改一次。

大概逻辑：
  1. 检查 ab/best_8n_finetune_v2.pt 与 best_11n_finetune_v2.pt
  2. subprocess 调 analyze_hard_cases.py --compare --output-name hard_cases_{8n|11n}_finetune
  3. 读 compare JSON 打印 acceptance

产出：results/station_a/hard_cases_8n_finetune_compare.json 等
文档：docs/training/STATION_A_T1_MODELSCOPE.md §4
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.logging_utils import setup_logger

logger = setup_logger("eval_t1_ab")

AB_DIR = ROOT / "checkpoints" / "station_a" / "ab"
ANALYZE_PY = ROOT / "station_a_defect" / "scripts" / "analyze_hard_cases.py"

RUNS = (
    ("8n", AB_DIR / "best_8n_finetune_v2.pt", "hard_cases_8n_finetune"),
    ("11n", AB_DIR / "best_11n_finetune_v2.pt", "hard_cases_11n_finetune"),
)


def _run_compare(weights: Path, output_name: str, top_k: int) -> int:
    cmd = [
        sys.executable,
        str(ANALYZE_PY),
        "--compare",
        "--top-k",
        str(top_k),
        "--weights",
        str(weights),
        "--output-name",
        output_name,
    ]
    logger.info("RUN: %s", " ".join(cmd))
    return subprocess.call(cmd, cwd=str(ROOT))


def _print_summary(tag: str, output_name: str) -> None:
    path = ROOT / "results" / "station_a" / f"{output_name}_compare.json"
    if not path.exists():
        logger.warning("Missing %s", path)
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    pc = data.get("per_class", {})
    acc = data.get("acceptance", {})
    logger.info(
        "[%s] per_class FN=%s FP=%s | passed_fn=%s passed_fp_40pct=%s",
        tag,
        pc.get("total_fn"),
        pc.get("total_fp"),
        acc.get("passed_fn"),
        acc.get("passed_fp_40pct"),
    )


def main() -> int:
    p = argparse.ArgumentParser(description="Eval T1 8n/11n weights with --compare.")
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--zip", type=Path, default=None, help="Unpack modelscope_t1_output.zip into ab/ first")
    args = p.parse_args()

    if args.zip is not None:
        import zipfile

        AB_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(args.zip) as zf:
            zf.extractall(ROOT)
        logger.info("Extracted %s -> %s", args.zip, ROOT)

    rc = 0
    for tag, weights, output_name in RUNS:
        if not weights.exists():
            logger.error("Missing %s — download modelscope_t1_output.zip or run training first", weights)
            rc = 1
            continue
        if _run_compare(weights, output_name, args.top_k) != 0:
            rc = 1
            continue
        _print_summary(tag, output_name)

    if rc == 0:
        logger.info("T0 reference (per-class): FN=186 FP=174 — adopt only if improves without breaking passed_fn")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
