#!/usr/bin/env python3
"""Verify calibration module — synthetic Charuco or existing intrinsics."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.config_loader import load_yaml
from ivp.logging_utils import setup_logger
from station_b_measure.charuco_utils import detect_charuco

logger = setup_logger("verify_calibration")


def render_synthetic_charuco(cfg: dict) -> np.ndarray:
    b = cfg["calibration"]["board"]
    aruco_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, b.get("aruco_dict", "DICT_4X4_50")))
    board = cv2.aruco.CharucoBoard(
        (b["squares_x"], b["squares_y"]),
        b["square_length_mm"],
        b["marker_length_mm"],
        aruco_dict,
    )
    img = board.generateImage((800, 1000), marginSize=20)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def measure_edge_distance_px(img: np.ndarray) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    ys, xs = np.where(edges > 0)
    if len(xs) < 2:
        return 0.0
    return float(np.max(xs) - np.min(xs))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT / "station_b_measure" / "config.yaml")
    args = p.parse_args()

    cfg = load_yaml(args.config)
    img = render_synthetic_charuco(cfg)
    ok_detect = False
    b = cfg["calibration"]["board"]
    aruco_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, b.get("aruco_dict", "DICT_4X4_50")))
    board = cv2.aruco.CharucoBoard(
        (b["squares_x"], b["squares_y"]),
        b["square_length_mm"],
        b["marker_length_mm"],
        aruco_dict,
    )
    detector = cv2.aruco.ArucoDetector(aruco_dict)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ok_detect, _, _ = detect_charuco(gray, board, aruco_dict)

    logger.info("Synthetic Charuco detection: %s", "PASS" if ok_detect else "FAIL")

    calib_path = Path(cfg["calibration"]["output_file"])
    if calib_path.exists():
        logger.info("Existing calibration file: %s", calib_path)
    else:
        logger.info("No calibration file yet (expected before real capture)")

    dist_px = measure_edge_distance_px(img)
    logger.info("OpenCV edge pipeline smoke: edge span=%.1f px", dist_px)

    return 0 if ok_detect else 1


if __name__ == "__main__":
    raise SystemExit(main())
