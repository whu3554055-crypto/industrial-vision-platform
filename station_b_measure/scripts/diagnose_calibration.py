#!/usr/bin/env python3
"""Per-image Charuco calibration diagnostics."""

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
from station_b_measure.charuco_utils import calibrate_charuco, detect_charuco


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT / "station_b_measure" / "config.yaml")
    p.add_argument("--input", type=Path, default=None)
    args = p.parse_args()

    cfg = load_yaml(args.config)
    b = cfg["calibration"]["board"]
    aruco_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, b.get("aruco_dict", "DICT_4X4_50")))
    board = cv2.aruco.CharucoBoard(
        (b["squares_x"], b["squares_y"]),
        b["square_length_mm"],
        b["marker_length_mm"],
        aruco_dict,
    )
    img_dir = Path(args.input or cfg["paths"]["calibration_images"])
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    full_corners = (b["squares_x"] - 1) * (b["squares_y"] - 1)

    all_corners: list[np.ndarray] = []
    all_ids: list[np.ndarray] = []
    paths_used: list[str] = []
    img_size = None
    total_files = 0

    for path in sorted(img_dir.iterdir()):
        if path.suffix.lower() not in exts:
            continue
        total_files += 1
        img = cv2.imread(str(path))
        if img is None:
            print(f"SKIP read fail: {path.name}")
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img_size = (gray.shape[1], gray.shape[0])
        ret, cc, ci = detect_charuco(gray, board, aruco_dict)
        n = len(cc) if cc is not None else 0
        status = "OK" if ret and n >= 4 else "FAIL"
        print(f"{status:4} {path.name:30} corners={n:2d}  size={gray.shape[1]}x{gray.shape[0]}")
        if ret and cc is not None and n >= 4:
            all_corners.append(cc)
            all_ids.append(ci)
            paths_used.append(path.name)

    print("---")
    print(f"Total image files: {total_files}")
    print(f"Valid for calib (>=4 corners): {len(all_corners)}")
    print(f"Full board charuco corners: {full_corners}")

    if len(all_corners) < 4 or img_size is None:
        return 1

    err, K, dist, rvecs, tvecs = calibrate_charuco(all_corners, all_ids, board, img_size)
    print(f"Overall RMS: {err:.4f} px")

    obj_pts = board.getChessboardCorners()
    per_img: list[tuple[float, int, str]] = []
    for i, (cc, ci, name) in enumerate(zip(all_corners, all_ids, paths_used)):
        pts3d = obj_pts[ci.flatten()]
        proj, _ = cv2.projectPoints(pts3d, rvecs[i], tvecs[i], K, dist)
        proj = proj.reshape(-1, 2)
        obs = cc.reshape(-1, 2)
        e = float(np.linalg.norm(obs - proj, axis=1).mean())
        per_img.append((e, len(ci), name))

    per_img.sort(reverse=True)
    print("Worst 5 images (mean reproj px):")
    for e, n, name in per_img[:5]:
        print(f"  {e:.3f} px  corners={n}  {name}")
    print("Best 5 images:")
    for e, n, name in per_img[-5:]:
        print(f"  {e:.3f} px  corners={n}  {name}")

    low_corner = sum(1 for _, n, _ in per_img if n < full_corners // 2)
    print(f"Images with < half board corners ({full_corners // 2}): {low_corner}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
