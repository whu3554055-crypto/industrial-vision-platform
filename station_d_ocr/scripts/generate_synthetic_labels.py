#!/usr/bin/env python3
"""Generate synthetic label images for OCR training/verify."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.logging_utils import setup_logger

logger = setup_logger("ocr_synth")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=200)
    p.add_argument("--output", type=Path, default=ROOT / "data" / "processed" / "ocr_synth")
    args = p.parse_args()

    img_dir = args.output / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    labels = []
    rng = random.Random(42)

    for i in range(args.count):
        text = f"AB{rng.randint(10000000, 99999999)}"
        img = np.ones((80, 320, 3), dtype=np.uint8) * 240
        cv2.putText(img, text, (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 2)
        path = img_dir / f"label_{i:04d}.jpg"
        cv2.imwrite(str(path), img)
        labels.append((path.name, text))

    with open(args.output / "labels.txt", "w", encoding="utf-8") as f:
        for name, text in labels:
            f.write(f"{name}\t{text}\n")

    logger.info("Generated %d images at %s", args.count, img_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
