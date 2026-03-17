#!/usr/bin/env python3
"""BoT-SORT tracking via ultralytics (requires trained weights)."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.config_loader import load_yaml
from ivp.logging_utils import setup_logger
from ivp.metrics_io import save_metrics

logger = setup_logger("track")


def _ensure_sample(source: Path) -> Path:
    if source.exists() and any(source.glob("*.jpg")):
        return source
    prep = ROOT / "station_e_3d" / "scripts" / "prepare_track_sample.py"
    spec = importlib.util.spec_from_file_location("prepare_track", prep)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main()
    return source


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT / "station_e_3d" / "config.yaml")
    p.add_argument("--source", type=Path, default=ROOT / "data" / "samples" / "track_seq")
    args = p.parse_args()

    cfg = load_yaml(args.config)
    weights = Path(cfg["tracking"]["weights"])
    if not weights.exists():
        logger.error("Weights not found: %s — train station A first", weights)
        return 1

    source = _ensure_sample(Path(args.source))

    from ultralytics import YOLO

    model = YOLO(str(weights))
    results = model.track(
        source=str(source),
        tracker="botsort.yaml",
        save=True,
        project=str(ROOT / "results" / "station_e" / "track"),
        name="run",
        exist_ok=True,
        stream=True,
        verbose=False,
    )

    frames = 0
    total_boxes = 0
    ids_seen: set[int] = set()

    for r in results:
        frames += 1
        if r.boxes is not None and len(r.boxes):
            total_boxes += len(r.boxes)
            if r.boxes.id is not None:
                for tid in r.boxes.id.tolist():
                    ids_seen.add(int(tid))

    logger.info("Frames: %d, detections: %d, unique track IDs: %d", frames, total_boxes, len(ids_seen))

    passed = frames > 0 and total_boxes > 0
    save_metrics(
        "station_e",
        "track_metrics",
        {
            "task": "botsort_tracking",
            "source": str(source.relative_to(ROOT)).replace("\\", "/"),
            "weights": str(weights.relative_to(ROOT)).replace("\\", "/"),
            "frames": frames,
            "total_detections": total_boxes,
            "unique_track_ids": len(ids_seen),
            "passed": passed,
        },
    )
    logger.info("Tracking complete")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
