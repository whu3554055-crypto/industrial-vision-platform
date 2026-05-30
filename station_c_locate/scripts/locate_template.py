#!/usr/bin/env python3
"""Template matching localization with rotation pyramid + NMS."""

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
from ivp.metrics_io import save_metrics
from station_c_locate.locate_utils import match_template_pyramid

logger = setup_logger("locate")


def _generate_samples(samples_dir: Path, angle_deg: float = 12.0) -> tuple[Path, Path]:
    samples_dir.mkdir(parents=True, exist_ok=True)
    tpl = np.zeros((60, 60, 3), dtype=np.uint8)
    cv2.rectangle(tpl, (10, 10), (50, 50), (0, 255, 0), -1)
    tpl_path = samples_dir / "template.png"
    cv2.imwrite(str(tpl_path), tpl)

    scene = np.zeros((400, 400, 3), dtype=np.uint8)
    scene[120:180, 200:260] = tpl
    if abs(angle_deg) > 1e-6:
        h, w = scene.shape[:2]
        matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
        scene = cv2.warpAffine(scene, matrix, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))

    scene_path = samples_dir / "scene_rotated.jpg"
    cv2.imwrite(str(scene_path), scene)
    return tpl_path, scene_path


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT / "station_c_locate" / "config.yaml")
    p.add_argument("--scene", type=Path, default=None)
    args = p.parse_args()

    cfg = load_yaml(args.config)
    tpl_cfg = cfg["template"]
    tpl_path = Path(tpl_cfg["template_path"])
    scene_path = Path(args.scene or cfg["paths"]["test_image"])
    samples_dir = ROOT / "data" / "samples" / "locate"

    if not tpl_path.exists() or not scene_path.exists():
        tpl_path, scene_path = _generate_samples(samples_dir, angle_deg=12.0)
        logger.info("Generated rotated sample template/scene under %s", samples_dir)

    template = cv2.imread(str(tpl_path), cv2.IMREAD_COLOR)
    scene = cv2.imread(str(scene_path), cv2.IMREAD_COLOR)
    if template is None or scene is None:
        logger.error("Failed to load images")
        return 1

    angles = tpl_cfg.get("rotation_angles", [-15, -10, -5, 0, 5, 10, 15])
    hits = match_template_pyramid(
        scene,
        template,
        angles,
        tpl_cfg["threshold"],
        tpl_cfg["nms_distance_px"],
    )

    for i, hit in enumerate(hits):
        logger.info(
            "Match #%d: (x=%d, y=%d, score=%.3f, theta=%.1f)",
            i,
            hit["x"],
            hit["y"],
            hit["score"],
            hit["angle_deg"],
        )
        cv2.rectangle(scene, (hit["x"], hit["y"]), (hit["x"] + hit["w"], hit["y"] + hit["h"]), (0, 0, 255), 2)

    out = ROOT / "results" / "station_c" / "locate_result.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), scene)
    logger.info("Saved visualization: %s", out)

    best = hits[0] if hits else None
    save_metrics(
        "station_c",
        "verify_metrics",
        {
            "task": "template_match_rotation",
            "matches": len(hits),
            "best_score": best["score"] if best else 0.0,
            "best_angle_deg": best["angle_deg"] if best else None,
            "rotation_angles": angles,
            "passed": bool(hits),
        },
    )

    return 0 if hits else 1


if __name__ == "__main__":
    raise SystemExit(main())
