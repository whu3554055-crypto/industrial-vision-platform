#!/usr/bin/env python3
"""Create synthetic RGB + depth pair for 3D height demo."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.logging_utils import setup_logger

logger = setup_logger("prepare_depth")


def main() -> int:
    out = ROOT / "data" / "samples" / "depth"
    out.mkdir(parents=True, exist_ok=True)

    rgb = np.ones((480, 640, 3), dtype=np.uint8) * 180
    cv2.rectangle(rgb, (200, 150), (400, 330), (120, 120, 120), -1)
    cv2.imwrite(str(out / "rgb.png"), rgb)

    # depth in mm, base 1000, bump +5mm on rectangle region
    depth = np.ones((480, 640), dtype=np.float32) * 1000.0
    depth[150:330, 200:400] = 995.0
    np.save(str(out / "depth_mm.npy"), depth)

    logger.info("Synthetic depth sample: %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
