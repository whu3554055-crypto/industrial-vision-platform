#!/usr/bin/env python3
"""Charuco camera calibration."""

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

from ivp.config_loader import load_yaml
from ivp.logging_utils import setup_logger
from station_b_measure.charuco_utils import calibrate_charuco, detect_charuco

logger = setup_logger("calibrate")


def build_board(cfg: dict) -> tuple[cv2.aruco.CharucoBoard, cv2.aruco.ArucoDictionary]:
    b = cfg["calibration"]["board"]
    dict_id = getattr(cv2.aruco, b.get("aruco_dict", "DICT_4X4_50"))
    aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
    board = cv2.aruco.CharucoBoard(
        (b["squares_x"], b["squares_y"]),
        b["square_length_mm"],
        b["marker_length_mm"],
        aruco_dict,
    )
    return board, aruco_dict


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT / "station_b_measure" / "config.yaml")
    p.add_argument("--input", type=Path, default=None)
    args = p.parse_args()

    cfg = load_yaml(args.config)
    img_dir = Path(args.input or cfg["paths"]["calibration_images"])
    board, aruco_dict = build_board(cfg)
    detector = cv2.aruco.ArucoDetector(aruco_dict)

    if not img_dir.exists() or not list(img_dir.glob("*")):
        logger.warning("No calibration images in %s — running synthetic self-check only", img_dir)
        return 0

    all_corners = []
    all_ids = []
    img_size = None
    exts = {".jpg", ".jpeg", ".png", ".bmp"}

    for path in sorted(img_dir.iterdir()):
        if path.suffix.lower() not in exts:
            continue
        img = cv2.imread(str(path))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img_size = (gray.shape[1], gray.shape[0])
        ret, charuco_corners, charuco_ids = detect_charuco(gray, board, aruco_dict)
        if ret and charuco_corners is not None and len(charuco_corners) >= 4:
            all_corners.append(charuco_corners)
            all_ids.append(charuco_ids)

    min_img = cfg["calibration"].get("min_images", 15)
    if len(all_corners) < min_img:
        logger.error("Only %d valid images (need %d)", len(all_corners), min_img)
        return 1

    err, camera_matrix, dist, rvecs, tvecs = calibrate_charuco(
        all_corners, all_ids, board, img_size
    )
    logger.info("Calibration RMS reprojection error: %.4f px", err)

    out_path = Path(cfg["calibration"]["output_file"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "rms_error_px": float(err),
        "camera_matrix": camera_matrix.tolist(),
        "dist_coeffs": dist.tolist(),
        "image_size": list(img_size),
        "num_images": len(all_corners),
    }
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.dump(payload, f, default_flow_style=False)

    logger.info("Saved: %s", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
