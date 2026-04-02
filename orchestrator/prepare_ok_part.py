#!/usr/bin/env python3
"""Create a plain 'OK' part image with no defects for production-line demo."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.logging_utils import setup_logger

logger = setup_logger("prepare_ok_part")


def main() -> int:
    out_dir = ROOT / "data" / "samples" / "production_line"
    out_dir.mkdir(parents=True, exist_ok=True)
    # 均匀灰底模拟无缺陷表面
    img = np.full((640, 640, 3), 180, dtype=np.uint8)
    cv2.GaussianBlur(img, (9, 9), 0, dst=img)
    path = out_dir / "ok_part.jpg"
    cv2.imwrite(str(path), img)
    logger.info("OK part sample: %s", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
