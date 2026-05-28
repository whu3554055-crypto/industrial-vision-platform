#!/usr/bin/env python3
"""Sub-pixel edge measurement on ROI."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.logging_utils import setup_logger
from ivp.metrics_io import save_metrics

logger = setup_logger("measure")


def load_mm_per_pixel(calib_path: Path) -> float | None:
    if not calib_path.exists():
        return None
    with open(calib_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data.get("mm_per_pixel")


def measure_width_px(img: np.ndarray, low: int, high: int) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, low, high)
    ys, xs = np.where(edges > 0)
    if len(xs) < 2:
        return 0.0
    return float(np.max(xs) - np.min(xs))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--calib", type=Path, default=ROOT / "data" / "processed" / "calibration" / "camera_intrinsics.yaml")
    p.add_argument("--tolerance", type=float, default=0.1)
    args = p.parse_args()

    img = cv2.imread(str(args.image))
    if img is None:
        logger.error("Cannot read %s", args.image)
        return 1

    width_px = measure_width_px(img, 50, 150)
    mm_per_px = load_mm_per_pixel(args.calib)
    width_mm = width_px * mm_per_px if mm_per_px else None

    logger.info("Width: %.2f px", width_px)
    if width_mm is not None:
        logger.info("Width: %.3f mm (mm_per_px=%.6f)", width_mm, mm_per_px)
    else:
        logger.info("Set mm_per_pixel in calib yaml after scale calibration")

    metrics_path = save_metrics(
        "station_b",
        "verify_metrics",
        {
            "task": "edge_width_measurement",
            "image": str(args.image),
            "width_px": round(width_px, 4),
            "width_mm": round(width_mm, 4) if width_mm is not None else None,
            "mm_per_pixel": mm_per_px,
            "tolerance_mm": args.tolerance,
        },
    )
    logger.info("Saved metrics: %s", metrics_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
