#!/usr/bin/env python3
"""Template matching localization with NMS peaks."""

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

logger = setup_logger("locate")


def nms_peaks(score: np.ndarray, threshold: float, min_dist: int) -> list[tuple[int, int, float]]:
    hits = []
    working = score.copy()
    while True:
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(working)
        if max_val < threshold:
            break
        x, y = max_loc
        hits.append((x, y, float(max_val)))
        cv2.circle(working, (x, y), min_dist, 0, -1)
    return hits


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT / "station_c_locate" / "config.yaml")
    p.add_argument("--scene", type=Path, default=None)
    args = p.parse_args()

    cfg = load_yaml(args.config)
    tpl_path = Path(cfg["template"]["template_path"])
    scene_path = Path(args.scene or cfg["paths"]["test_image"])

    samples_dir = ROOT / "data" / "samples" / "locate"
    samples_dir.mkdir(parents=True, exist_ok=True)

    if not tpl_path.exists():
        # generate simple template + scene for learning
        tpl = np.zeros((60, 60, 3), dtype=np.uint8)
        cv2.rectangle(tpl, (10, 10), (50, 50), (0, 255, 0), -1)
        cv2.imwrite(str(samples_dir / "template.png"), tpl)
        scene = np.zeros((400, 400, 3), dtype=np.uint8)
        scene[120:180, 200:260] = tpl
        cv2.imwrite(str(samples_dir / "scene_001.jpg"), scene)
        tpl_path = samples_dir / "template.png"
        scene_path = samples_dir / "scene_001.jpg"
        logger.info("Generated sample template/scene under %s", samples_dir)

    template = cv2.imread(str(tpl_path), cv2.IMREAD_COLOR)
    scene = cv2.imread(str(scene_path), cv2.IMREAD_COLOR)
    if template is None or scene is None:
        logger.error("Failed to load images")
        return 1

    res = cv2.matchTemplate(scene, template, cv2.TM_CCOEFF_NORMED)
    hits = nms_peaks(res, cfg["template"]["threshold"], cfg["template"]["nms_distance_px"])

    h, w = template.shape[:2]
    for i, (x, y, score) in enumerate(hits):
        angle_deg = 0.0  # Phase 2: rotated template pyramid
        logger.info("Match #%d: (x=%d, y=%d, score=%.3f, theta=%.1f)", i, x, y, score, angle_deg)
        cv2.rectangle(scene, (x, y), (x + w, y + h), (0, 0, 255), 2)

    out = ROOT / "results" / "station_c" / "locate_result.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), scene)
    logger.info("Saved visualization: %s", out)
    return 0 if hits else 1


if __name__ == "__main__":
    raise SystemExit(main())
