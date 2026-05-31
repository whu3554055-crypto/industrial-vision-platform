#!/usr/bin/env python3
"""Copy a short image sequence from NEU test set for BoT-SORT smoke."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.logging_utils import setup_logger

logger = setup_logger("prepare_track")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--output", type=Path, default=ROOT / "data" / "samples" / "track_seq")
    args = p.parse_args()

    src_dir = ROOT / "data" / "processed" / "neu_det" / "images" / "test"
    if not src_dir.exists():
        logger.error("NEU test images not found: %s", src_dir)
        return 1

    out = Path(args.output)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    images = sorted(src_dir.glob("*.jpg"))[: args.count]
    for i, src in enumerate(images):
        dst = out / f"frame_{i:04d}.jpg"
        shutil.copy2(src, dst)

    logger.info("Prepared %d frames at %s", len(images), out)
    return 0 if images else 1


if __name__ == "__main__":
    raise SystemExit(main())
