#!/usr/bin/env python3
"""Generate synthetic Charuco calibration images and run offline calibration.

No printer/camera required. Renders a virtual board with known intrinsics,
detects Charuco corners, calibrates, and writes mm_per_pixel for measure.py.
"""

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

logger = setup_logger("synth_calib")


def build_board(cfg: dict) -> tuple[cv2.aruco.CharucoBoard, cv2.aruco.ArucoDictionary, dict]:
    b = cfg["calibration"]["board"]
    dict_id = getattr(cv2.aruco, b.get("aruco_dict", "DICT_4X4_50"))
    aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
    board = cv2.aruco.CharucoBoard(
        (b["squares_x"], b["squares_y"]),
        b["square_length_mm"],
        b["marker_length_mm"],
        aruco_dict,
    )
    return board, aruco_dict, b


def default_true_camera(img_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    w, h = img_size
    focal = float(max(w, h)) * 0.72
    K = np.array(
        [[focal, 0.0, w / 2.0], [0.0, focal, h / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist = np.array([0.11, -0.07, 0.0012, -0.0006, 0.018], dtype=np.float64)
    return K, dist


def board_extent_mm(board_cfg: dict) -> tuple[float, float]:
    return (
        board_cfg["squares_x"] * board_cfg["square_length_mm"],
        board_cfg["squares_y"] * board_cfg["square_length_mm"],
    )


def render_flat_board(board: cv2.aruco.CharucoBoard, board_cfg: dict, margin: int = 40) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    board_w_mm, board_h_mm = board_extent_mm(board_cfg)
    px_per_mm = 12.0
    img_w = int(board_w_mm * px_per_mm + 2 * margin)
    img_h = int(board_h_mm * px_per_mm + 2 * margin)
    flat = board.generateImage((img_w, img_h), marginSize=margin, borderBits=1)
    inner_w = img_w - 2 * margin
    inner_h = img_h - 2 * margin
    src_pts = np.array(
        [
            [margin, margin],
            [margin + inner_w, margin],
            [margin + inner_w, margin + inner_h],
            [margin, margin + inner_h],
        ],
        dtype=np.float32,
    )
    obj_corners = np.array(
        [
            [0.0, 0.0, 0.0],
            [board_w_mm, 0.0, 0.0],
            [board_w_mm, board_h_mm, 0.0],
            [0.0, board_h_mm, 0.0],
        ],
        dtype=np.float32,
    )
    return flat, src_pts, obj_corners


def random_pose(
    rng: np.random.Generator,
    obj_corners: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    img_size: tuple[int, int],
    margin: int = 60,
    max_tries: int = 200,
) -> tuple[np.ndarray, np.ndarray] | None:
    w, h = img_size
    for _ in range(max_tries):
        rvec = rng.uniform(-0.35, 0.35, size=3).astype(np.float64)
        tvec = np.array(
            [[rng.uniform(-120, 120)], [rng.uniform(-90, 90)], [rng.uniform(450, 850)]],
            dtype=np.float64,
        )
        proj, _ = cv2.projectPoints(obj_corners, rvec, tvec, K, dist)
        pts = proj.reshape(-1, 2)
        if (
            pts[:, 0].min() > margin
            and pts[:, 0].max() < w - margin
            and pts[:, 1].min() > margin
            and pts[:, 1].max() < h - margin
        ):
            return rvec, tvec
    return None


def render_scene(
    flat_board: np.ndarray,
    src_pts: np.ndarray,
    obj_corners: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    img_size: tuple[int, int],
    rng: np.random.Generator,
) -> np.ndarray:
    w, h = img_size
    dst_pts, _ = cv2.projectPoints(obj_corners, rvec, tvec, K, dist)
    dst_pts = dst_pts.reshape(-1, 2).astype(np.float32)
    H = cv2.getPerspectiveTransform(src_pts, dst_pts)

    bg = np.full((h, w, 3), 210, dtype=np.uint8)
    warped = cv2.warpPerspective(flat_board, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=210)
    if warped.ndim == 2:
        warped_bgr = cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR)
    else:
        warped_bgr = warped

    mask = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY) < 200
    bg[mask] = warped_bgr[mask]

    noise = rng.normal(0, 2.0, bg.shape).astype(np.float32)
    noisy = np.clip(bg.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(noisy, (3, 3), 0.4)


def compute_mm_per_pixel(
    board_cfg: dict,
    K: np.ndarray,
    dist: np.ndarray,
    board_w_mm: float,
    board_h_mm: float,
    working_distance_mm: float,
) -> float:
    """Pixel scale at board center, board parallel to image plane."""
    rvec = np.zeros((3, 1), dtype=np.float64)
    center = np.array([board_w_mm / 2.0, board_h_mm / 2.0, 0.0], dtype=np.float32)
    tvec = np.array([[0.0], [0.0], [working_distance_mm]], dtype=np.float64)
    tvec -= (cv2.Rodrigues(rvec)[0] @ center.reshape(3, 1)).astype(np.float64)

    sq = float(board_cfg["square_length_mm"])
    p1 = np.array([[center[0] - sq / 2.0, center[1], 0.0]], dtype=np.float32)
    p2 = np.array([[center[0] + sq / 2.0, center[1], 0.0]], dtype=np.float32)
    proj1, _ = cv2.projectPoints(p1, rvec, tvec, K, dist)
    proj2, _ = cv2.projectPoints(p2, rvec, tvec, K, dist)
    px_dist = float(np.linalg.norm(proj1.reshape(2) - proj2.reshape(2)))
    return sq / px_dist if px_dist > 0 else 0.0


def collect_detections(
    img_dir: Path,
    board: cv2.aruco.CharucoBoard,
    aruco_dict: cv2.aruco.Dictionary,
    min_images: int,
) -> tuple[list[np.ndarray], list[np.ndarray], tuple[int, int] | None]:
    all_corners: list[np.ndarray] = []
    all_ids: list[np.ndarray] = []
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
        ok, corners, ids = detect_charuco(gray, board, aruco_dict)
        if ok and corners is not None and len(corners) >= 4:
            all_corners.append(corners)
            all_ids.append(ids)

    if len(all_corners) < min_images or img_size is None:
        return all_corners, all_ids, img_size
    return all_corners, all_ids, img_size


def main() -> int:
    p = argparse.ArgumentParser(description="Synthetic Charuco calibration (no hardware).")
    p.add_argument("--config", type=Path, default=ROOT / "station_b_measure" / "config.yaml")
    p.add_argument("--output-dir", type=Path, default=ROOT / "data" / "raw" / "calibration_synth")
    p.add_argument("--num-images", type=int, default=30)
    p.add_argument("--image-size", type=str, default="4160,1860", help="width,height")
    p.add_argument("--working-distance-mm", type=float, default=600.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-render", action="store_true", help="Reuse images already in output-dir")
    args = p.parse_args()

    cfg = load_yaml(args.config)
    board, aruco_dict, board_cfg = build_board(cfg)
    min_images = int(cfg["calibration"].get("min_images", 15))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    w_str, h_str = args.image_size.split(",")
    img_size = (int(w_str.strip()), int(h_str.strip()))
    K_true, dist_true = default_true_camera(img_size)
    board_w_mm, board_h_mm = board_extent_mm(board_cfg)
    flat_board, src_pts, obj_corners = render_flat_board(board, board_cfg)
    rng = np.random.default_rng(args.seed)

    if not args.skip_render:
        logger.info("Rendering %d synthetic views -> %s", args.num_images, out_dir)
        saved = 0
        tries = 0
        while saved < args.num_images and tries < args.num_images * 30:
            tries += 1
            pose = random_pose(rng, obj_corners, K_true, dist_true, img_size)
            if pose is None:
                continue
            rvec, tvec = pose
            scene = render_scene(flat_board, src_pts, obj_corners, rvec, tvec, K_true, dist_true, img_size, rng)
            fname = out_dir / f"synth_{saved:03d}.png"
            cv2.imwrite(str(fname), scene)
            saved += 1
        if saved < min_images:
            logger.error("Only rendered %d images (need %d)", saved, min_images)
            return 1
        logger.info("Saved %d synthetic calibration images", saved)

    all_corners, all_ids, detected_size = collect_detections(out_dir, board, aruco_dict, min_images)
    if len(all_corners) < min_images or detected_size is None:
        logger.error("Only %d valid detections (need %d)", len(all_corners), min_images)
        return 1

    err, K_est, dist_est, _, _ = calibrate_charuco(all_corners, all_ids, board, detected_size)
    mm_per_px = compute_mm_per_pixel(
        board_cfg, K_true, dist_true, board_w_mm, board_h_mm, args.working_distance_mm
    )

    fx_err = abs(K_est[0, 0] - K_true[0, 0]) / K_true[0, 0] * 100
    logger.info("Calibration RMS reprojection error: %.4f px", err)
    logger.info("Ground-truth fx=%.1f, estimated fx=%.1f (delta %.2f%%)", K_true[0, 0], K_est[0, 0], fx_err)
    logger.info("mm_per_pixel at Z=%.0f mm: %.6f", args.working_distance_mm, mm_per_px)

    out_path = Path(cfg["calibration"]["output_file"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "synthetic": True,
        "rms_error_px": float(err),
        "camera_matrix": K_est.tolist(),
        "dist_coeffs": dist_est.tolist(),
        "image_size": list(detected_size),
        "num_images": len(all_corners),
        "mm_per_pixel": float(mm_per_px),
        "working_distance_mm": float(args.working_distance_mm),
        "source_images": str(out_dir.relative_to(ROOT)).replace("\\", "/"),
        "ground_truth_camera_matrix": K_true.tolist(),
        "ground_truth_dist_coeffs": dist_true.tolist(),
    }
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.dump(payload, f, default_flow_style=False, sort_keys=False)

    logger.info("Saved: %s", out_path)

    target_rms = 0.5
    if err > target_rms:
        logger.warning("RMS %.4f px > %.1f px target — check rendering/detection", err, target_rms)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
