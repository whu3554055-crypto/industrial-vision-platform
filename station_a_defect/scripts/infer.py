#!/usr/bin/env python3
"""Run YOLO inference on images or directory."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.config_loader import load_yaml
from ivp.logging_utils import setup_logger

logger = setup_logger("infer_yolo")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT / "station_a_defect" / "config.yaml")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--conf", type=float, default=None)
    p.add_argument("--iou", type=float, default=None)
    args = p.parse_args()

    cfg = load_yaml(args.config)
    ev = cfg["evaluation"]
    conf = args.conf if args.conf is not None else ev["conf_threshold"]
    iou = args.iou if args.iou is not None else ev["iou_threshold"]

    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    results = model.predict(
        source=str(args.source),
        conf=conf,
        iou=iou,
        save=True,
        project=str(ROOT / "results" / "station_a" / "predict"),
        name="infer",
        exist_ok=True,
    )
    logger.info("Predictions: %d batch(es)", len(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
