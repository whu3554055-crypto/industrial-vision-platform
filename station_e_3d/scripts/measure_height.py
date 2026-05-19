#!/usr/bin/env python3
"""Plane fit + height step measurement from depth map."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.config_loader import load_yaml
from ivp.logging_utils import setup_logger

logger = setup_logger("measure_3d")


def fit_plane(z: np.ndarray) -> tuple[float, float]:
    """Return mean and std of depth (simple height stats)."""
    return float(np.mean(z)), float(np.std(z))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT / "station_e_3d" / "config.yaml")
    args = p.parse_args()

    cfg = load_yaml(args.config)
    sample_dir = Path(cfg["depth"]["sample_dir"])
    depth_path = sample_dir / "depth_mm.npy"

    if not depth_path.exists():
        import importlib.util

        prep = ROOT / "station_e_3d" / "scripts" / "prepare_depth_sample.py"
        spec = importlib.util.spec_from_file_location("prep", prep)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.main()

    depth = np.load(depth_path)
    # Explicit ROIs aligned with prepare_depth_sample.py layout
    base_roi = depth[20:120, 20:180]
    bump_roi = depth[150:330, 200:400]

    base_mean, _ = fit_plane(base_roi)
    bump_mean, _ = fit_plane(bump_roi)
    step_mm = abs(base_mean - bump_mean)

    thresh = cfg["depth"]["plane_distance_threshold_mm"]
    logger.info("Base mean depth: %.3f mm", base_mean)
    logger.info("Bump mean depth: %.3f mm", bump_mean)
    logger.info("Step height: %.3f mm (threshold %.3f)", step_mm, thresh)
    logger.info("PASS" if step_mm >= thresh else "FAIL (below threshold — adjust ROI for real parts)")

    try:
        import open3d as o3d

        h, w = depth.shape
        pcd = o3d.geometry.PointCloud()
        yy, xx = np.mgrid[0:h, 0:w]
        pts = np.stack([xx.ravel(), yy.ravel(), depth.ravel()], axis=1)
        pcd.points = o3d.utility.Vector3dVector(pts)
        logger.info("Open3D point cloud: %d points", len(pcd.points))
    except ImportError:
        logger.warning("open3d not installed — numpy path only")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
