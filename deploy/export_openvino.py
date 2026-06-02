#!/usr/bin/env python3
"""Convert Station A ONNX model to OpenVINO IR (XML + BIN)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.logging_utils import setup_logger

logger = setup_logger("export_openvino")


def export_openvino(onnx_path: Path, output_dir: Path, model_name: str = "best") -> Path:
    import openvino as ov

    if not onnx_path.exists():
        raise FileNotFoundError(onnx_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    xml_path = output_dir / f"{model_name}.xml"

    logger.info("Converting %s -> OpenVINO IR", onnx_path)
    model = ov.convert_model(str(onnx_path))
    ov.save_model(model, str(xml_path))
    logger.info("OpenVINO IR saved: %s (+ .bin)", xml_path)
    return xml_path


def main() -> int:
    p = argparse.ArgumentParser(description="Export ONNX to OpenVINO IR for CPU deployment.")
    p.add_argument("--onnx", type=Path, default=ROOT / "checkpoints" / "station_a" / "best.onnx")
    p.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "checkpoints" / "station_a" / "openvino",
    )
    p.add_argument("--name", default="best", help="Output base name (best.xml / best.bin)")
    args = p.parse_args()

    try:
        export_openvino(args.onnx, args.output_dir, args.name)
    except ImportError:
        logger.error("openvino not installed — run: pip install openvino")
        return 1
    except FileNotFoundError as e:
        logger.error("%s — export ONNX first: python station_a_defect\\scripts\\export_onnx.py", e)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
