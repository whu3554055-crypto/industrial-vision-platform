"""Template matching helpers with rotation pyramid."""

from __future__ import annotations

import cv2
import numpy as np


def nms_peaks(score: np.ndarray, threshold: float, min_dist: int) -> list[tuple[int, int, float]]:
    hits: list[tuple[int, int, float]] = []
    working = score.copy()
    while True:
        _, max_val, _, max_loc = cv2.minMaxLoc(working)
        if max_val < threshold:
            break
        x, y = max_loc
        hits.append((x, y, float(max_val)))
        cv2.circle(working, (x, y), min_dist, 0, -1)
    return hits


def rotate_image(image: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    return cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def match_template_pyramid(
    scene: np.ndarray,
    template: np.ndarray,
    angles: list[float],
    threshold: float,
    nms_distance_px: int,
) -> list[dict]:
    """Match template at multiple rotations; keep best score per NMS peak."""
    candidates: list[dict] = []
    tpl_h, tpl_w = template.shape[:2]

    for angle in angles:
        rotated = rotate_image(template, angle) if abs(angle) > 1e-6 else template
        res = cv2.matchTemplate(scene, rotated, cv2.TM_CCOEFF_NORMED)
        for x, y, score in nms_peaks(res, threshold, nms_distance_px):
            candidates.append(
                {"x": x, "y": y, "score": score, "angle_deg": angle, "w": tpl_w, "h": tpl_h}
            )

    if not candidates:
        return []

    candidates.sort(key=lambda c: c["score"], reverse=True)
    merged: list[dict] = []
    for cand in candidates:
        if all(
            (cand["x"] - kept["x"]) ** 2 + (cand["y"] - kept["y"]) ** 2 >= nms_distance_px**2
            for kept in merged
        ):
            merged.append(cand)
    return merged
