#!/usr/bin/env python3
"""Export YOLO weights to ONNX."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.config_loader import load_yaml
from ivp.logging_utils import setup_logger

logger = setup_logger("export_onnx")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT / "station_a_defect" / "config.yaml")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()

    cfg = load_yaml(args.config)
    exp = cfg.get("export", {})

    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    out = model.export(
        format="onnx",
        opset=exp.get("opset", 12),
        simplify=exp.get("simplify", True),
        dynamic=exp.get("dynamic", False),
    )
    out_path = Path(out)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        import shutil

        shutil.copy2(out_path, args.output)
        out_path = args.output

    logger.info("ONNX exported: %s", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
