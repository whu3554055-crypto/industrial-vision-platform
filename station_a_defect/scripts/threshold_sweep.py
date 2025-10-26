#!/usr/bin/env python3
"""Sweep conf/iou thresholds on validation set."""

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
    p.add_argument("--weights", type=Path, required=True)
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
