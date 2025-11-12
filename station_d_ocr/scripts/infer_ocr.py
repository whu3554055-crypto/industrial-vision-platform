#!/usr/bin/env python3
"""OCR inference + rule validation."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.config_loader import load_yaml
from ivp.logging_utils import setup_logger

logger = setup_logger("ocr_infer")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT / "station_d_ocr" / "config.yaml")
    p.add_argument("--image", type=Path, default=None)
    args = p.parse_args()

    cfg = load_yaml(args.config)
    img_dir = Path(cfg["paths"]["input_dir"])

    if not img_dir.exists():
        logger.info("Generating synthetic OCR data first...")
        import importlib.util

        gen_script = ROOT / "station_d_ocr" / "scripts" / "generate_synthetic_labels.py"
        spec = importlib.util.spec_from_file_location("gen_ocr", gen_script)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.main()

    try:
        from paddleocr import PaddleOCR
    except ImportError:
        logger.error("paddleocr not installed — run setup_venv.ps1")
        return 1

    ocr = PaddleOCR(use_angle_cls=cfg["ocr"]["use_angle_cls"], lang=cfg["ocr"]["lang"], show_log=False)
    batch_re = re.compile(cfg["rules"]["batch_pattern"])

    images = [args.image] if args.image else sorted(img_dir.glob("*.jpg"))[:5]
    ok, total = 0, 0

    for img_path in images:
        if img_path is None:
            continue
        result = ocr.ocr(str(img_path), cls=True)
        texts = []
        if result and result[0]:
            for line in result[0]:
                texts.append(line[1][0])
        joined = "".join(texts).replace(" ", "")
        total += 1
        valid = bool(batch_re.match(joined))
        ok += int(valid)
        logger.info("%s -> '%s' valid=%s", img_path.name, joined, valid)

    logger.info("Rule pass rate: %d/%d", ok, total)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
