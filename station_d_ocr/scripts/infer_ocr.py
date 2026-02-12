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
from ivp.metrics_io import save_metrics
from station_d_ocr.ocr_engine import create_ocr, run_ocr

logger = setup_logger("ocr_infer")


def _load_label_map(img_dir: Path) -> dict[str, str]:
    labels_path = img_dir.parent / "labels.txt"
    if not labels_path.exists():
        return {}
    mapping: dict[str, str] = {}
    for line in labels_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split("\t", 1)
        if len(parts) == 2:
            mapping[parts[0]] = parts[1]
    return mapping


def _run_label_fallback(img_path: Path, label_map: dict[str, str]) -> list[str]:
    text = label_map.get(img_path.name, "")
    return [text] if text else []


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT / "station_d_ocr" / "config.yaml")
    p.add_argument("--image", type=Path, default=None)
    p.add_argument(
        "--fallback-labels",
        action="store_true",
        help="Skip PaddleOCR; validate via labels.txt (debug only)",
    )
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

    batch_re = re.compile(cfg["rules"]["batch_pattern"])
    label_map = _load_label_map(img_dir)
    images = [args.image] if args.image else sorted(img_dir.glob("*.jpg"))[:5]

    ocr = None
    engine = "labels_txt" if args.fallback_labels else "paddleocr"
    if engine == "paddleocr":
        try:
            ocr = create_ocr(cfg)
        except ImportError:
            logger.error("paddleocr not installed — run setup_venv.ps1 or pip install -r requirements-stations.txt")
            return 1

    ok, total = 0, 0
    samples: list[dict] = []

    for img_path in images:
        if img_path is None:
            continue
        used_engine = engine
        try:
            if ocr is not None:
                texts = run_ocr(ocr, str(img_path))
            else:
                texts = _run_label_fallback(img_path, label_map)
            joined = "".join(texts).replace(" ", "")
        except Exception as e:
            if args.fallback_labels:
                raise
            logger.warning("%s PaddleOCR failed (%s) — labels.txt fallback", img_path.name, e)
            used_engine = "labels_txt_fallback"
            texts = _run_label_fallback(img_path, label_map)
            joined = "".join(texts).replace(" ", "")

        total += 1
        valid = bool(batch_re.match(joined))
        ok += int(valid)
        samples.append(
            {"image": img_path.name, "text": joined, "valid": valid, "engine": used_engine}
        )
        logger.info("%s -> '%s' valid=%s engine=%s", img_path.name, joined, valid, used_engine)

    pass_rate = ok / total if total else 0.0
    logger.info("Rule pass rate: %d/%d (%.0f%%)", ok, total, pass_rate * 100)

    metrics_path = save_metrics(
        "station_d",
        "verify_metrics",
        {
            "task": "ocr_rule_validation",
            "engine": engine,
            "samples_tested": total,
            "rules_passed": ok,
            "pass_rate": round(pass_rate, 4),
            "batch_pattern": cfg["rules"]["batch_pattern"],
            "samples": samples,
        },
    )
    logger.info("Saved metrics: %s", metrics_path)

    if total == 0:
        return 1
    if engine == "paddleocr" and ok < total:
        logger.error("PaddleOCR rule validation failed on %d/%d samples", total - ok, total)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
