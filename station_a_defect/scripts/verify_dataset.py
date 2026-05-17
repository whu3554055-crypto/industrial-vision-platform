#!/usr/bin/env python3
"""Validate YOLO dataset layout and label sanity."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.config_loader import env_override_data_root, load_yaml
from ivp.logging_utils import setup_logger

logger = setup_logger("verify_dataset")


def verify_split(data_root: Path, split: str) -> dict:
    img_dir = data_root / "images" / split
    lbl_dir = data_root / "labels" / split
    stats = {"split": split, "images": 0, "labels": 0, "missing_labels": [], "invalid_boxes": 0}

    if not img_dir.exists():
        logger.warning("Missing image dir: %s", img_dir)
        return stats

    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    images = [p for p in img_dir.iterdir() if p.suffix.lower() in exts]
    stats["images"] = len(images)

    for img_path in images:
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            stats["missing_labels"].append(img_path.name)
            continue
        stats["labels"] += 1
        with open(lbl_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    stats["invalid_boxes"] += 1
                    continue
                _, xc, yc, bw, bh = parts
                for v in (xc, yc, bw, bh):
                    fv = float(v)
                    if fv < 0 or fv > 1:
                        stats["invalid_boxes"] += 1

    return stats


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "station_a_defect" / "config.yaml")
    args = parser.parse_args()

    cfg = env_override_data_root(load_yaml(args.config))
    data_yaml = Path(cfg["data"]["data_yaml"])
    data_root = Path(cfg["data"]["root_dir"])

    if not data_yaml.exists():
        logger.error("data.yaml not found: %s", data_yaml)
        logger.error("Run: python station_a_defect/scripts/prepare_neu_det.py --synthetic-mini")
        return 1

    with open(data_yaml, "r", encoding="utf-8") as f:
        meta = yaml.safe_load(f)

    logger.info("data.yaml: %s", data_yaml)
    logger.info("classes: %s", meta.get("names"))

    failed = False
    for split in ("train", "val", "test"):
        st = verify_split(data_root, split)
        logger.info(
            "%s: images=%d labels=%d missing=%d invalid_boxes=%d",
            st["split"],
            st["images"],
            st["labels"],
            len(st["missing_labels"]),
            st["invalid_boxes"],
        )
        if st["images"] == 0 and split == "train":
            failed = True
        if st["missing_labels"] or st["invalid_boxes"]:
            failed = True

    if failed:
        logger.error("Dataset verification FAILED")
        return 1

    logger.info("Dataset verification PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
