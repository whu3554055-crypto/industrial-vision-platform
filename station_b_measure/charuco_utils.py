"""OpenCV Charuco helpers (4.5–4.x API compatible)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def detect_charuco(
    gray: np.ndarray,
    board: cv2.aruco.CharucoBoard,
    aruco_dict: cv2.aruco.Dictionary,
) -> tuple[bool, np.ndarray | None, np.ndarray | None]:
    """Return (ok, charuco_corners, charuco_ids)."""
    if hasattr(cv2.aruco, "CharucoDetector"):
        detector = cv2.aruco.CharucoDetector(board)
        charuco_corners, charuco_ids, _, _ = detector.detectBoard(gray)
        ok = charuco_corners is not None and charuco_ids is not None and len(charuco_ids) >= 4
        return ok, charuco_corners, charuco_ids

    detector = cv2.aruco.ArucoDetector(aruco_dict)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None or len(ids) < 4:
        return False, None, None
    if hasattr(cv2.aruco, "interpolateCornersCharuco"):
        ret, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
            corners, ids, gray, board
        )
        return bool(ret), charuco_corners, charuco_ids

    return False, None, None


def calibrate_charuco(
    all_corners: list[np.ndarray],
    all_ids: list[np.ndarray],
    board: cv2.aruco.CharucoBoard,
    image_size: tuple[int, int],
) -> tuple[float, np.ndarray, np.ndarray, list[Any], list[Any]]:
    if hasattr(cv2.aruco, "calibrateCameraCharuco"):
        return cv2.aruco.calibrateCameraCharuco(
            all_corners, all_ids, board, image_size, None, None
        )
    raise RuntimeError("calibrateCameraCharuco not available in this OpenCV build")
