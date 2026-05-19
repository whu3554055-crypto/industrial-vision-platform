#!/usr/bin/env python3
"""BoT-SORT tracking via ultralytics (requires trained weights)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.config_loader import load_yaml
from ivp.logging_utils import setup_logger

logger = setup_logger("track")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT / "station_e_3d" / "config.yaml")
    p.add_argument("--source", type=Path, required=True, help="Video or image folder")
    args = p.parse_args()

    cfg = load_yaml(args.config)
    weights = Path(cfg["tracking"]["weights"])
    if not weights.exists():
        logger.error("Weights not found: %s — train station A first", weights)
        return 1

    from ultralytics import YOLO

    model = YOLO(str(weights))
    model.track(
        source=str(args.source),
        tracker="botsort.yaml",
        save=True,
        project=str(ROOT / "results" / "station_e" / "track"),
        name="run",
        exist_ok=True,
    )
    logger.info("Tracking complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
