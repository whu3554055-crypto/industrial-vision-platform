#!/usr/bin/env python3
"""阈值扫描：在 val 集上网格搜索 conf×iou，找 mAP 较优的组合（L0 基线验收之二）。

干什么：
  不逐张看图，而是在验证集上批量试多组「灵敏度旋钮」组合，
  记录每组对应的 mAP50，供分析/对比用（产线默认阈值仍以 config.yaml 拍板为准）。

通俗类比：
  像调试金属探测器的「灵敏度」和「去重距离」——
  · conf：多敏感才报警（低→多报、高→少报）
  · iou：两个框多近算同一个缺陷（NMS 用）
  在练习场(val)上把旋钮拧一圈，记下哪档综合得分(mAP50)最高；
  真正上线用哪档，还要看过杀/漏检权衡（见 analyze_hard_cases）。

大概逻辑：
  1. 从 config.yaml 读取 conf/iou 候选列表（默认各 4 档，共 16 组）
  2. 对每组调用 model.val() 在 val 集上评估
  3. 保存 grid[{conf, iou, map50}, ...] 到 JSON

产出：results/station_a/threshold_sweep.json
（analyze_hard_cases --use-sweep-best 可读取其中最优 mAP50 组合做对比，非部署默认）
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.config_loader import env_override_data_root, load_yaml
from ivp.logging_utils import setup_logger
from ivp.metrics_io import save_metrics

logger = setup_logger("threshold_sweep")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT / "station_a_defect" / "config.yaml")
    p.add_argument(
        "--weights",
        type=Path,
        default=ROOT / "checkpoints" / "station_a" / "best.pt",
        help="Model weights (default: checkpoints/station_a/best.pt)",
    )
    args = p.parse_args()

    cfg = env_override_data_root(load_yaml(args.config))
    sweep = cfg["evaluation"].get("threshold_sweep", {})
    conf_list = sweep.get("conf", [0.25])
    iou_list = sweep.get("iou", [0.45])

    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    results_grid = []

    for conf in conf_list:
        for iou in iou_list:
            metrics = model.val(
                data=cfg["data"]["data_yaml"],
                conf=conf,
                iou=iou,
                verbose=False,
            )
            row = {"conf": conf, "iou": iou}
            if hasattr(metrics, "box"):
                row["map50"] = float(getattr(metrics.box, "map50", 0))
                row["map"] = float(getattr(metrics.box, "map", 0))
            results_grid.append(row)
            logger.info("conf=%.2f iou=%.2f map50=%.4f", conf, iou, row.get("map50", 0))

    path = save_metrics("station_a", "threshold_sweep", {"grid": results_grid})
    logger.info("Saved: %s", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
