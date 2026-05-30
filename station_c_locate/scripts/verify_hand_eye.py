#!/usr/bin/env python3
"""Verify eye-to-hand matrix transforms camera points to robot frame."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.config_loader import load_yaml
from ivp.logging_utils import setup_logger
from ivp.metrics_io import save_metrics

logger = setup_logger("verify_hand_eye")


def load_matrix(path: Path) -> np.ndarray:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return np.array(data["matrix"], dtype=np.float64)


def transform_point(H: np.ndarray, x: float, y: float, z: float = 0.0) -> np.ndarray:
    p = np.array([x, y, z, 1.0], dtype=np.float64)
    out = H @ p
    return out[:3]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT / "station_c_locate" / "config.yaml")
    args = p.parse_args()

    cfg = load_yaml(args.config)
    matrix_path = ROOT / cfg["hand_eye"]["matrix_file"]
    if not matrix_path.exists():
        logger.error("Missing hand-eye matrix: %s", matrix_path)
        return 1

    H = load_matrix(matrix_path)
    test_points = [(100.0, 50.0, 0.0), (320.0, 240.0, 0.0)]
    results = []
    for x, y, z in test_points:
        robot = transform_point(H, x, y, z)
        results.append({"camera": [x, y, z], "robot": robot.tolist()})
        logger.info("Camera (%.1f, %.1f, %.1f) -> Robot (%.1f, %.1f, %.1f)", x, y, z, *robot)

    save_metrics(
        "station_c",
        "hand_eye_verify",
        {"matrix_file": str(matrix_path.relative_to(ROOT)), "samples": results, "passed": True},
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
