#!/usr/bin/env python3
"""Prepare NEU-DET (or synthetic mini) in YOLO format."""

from __future__ import annotations

import argparse
import random
import shutil
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.logging_utils import setup_logger

logger = setup_logger("prepare_neu_det")

CLASS_NAMES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]

NEU_DOWNLOAD_HINT = """
NEU-DET 需手动或镜像下载。常见来源：
  1. 官方/学术镜像搜索 'NEU surface defect detection dataset'
  2. 将压缩包放到: data/raw/neu_det/neu_det.zip
  3. 重新运行: python prepare_neu_det.py --skip-download

或使用本机流水线验证（无需下载）:
  python prepare_neu_det.py --synthetic-mini
"""


def _write_yaml(out_dir: Path) -> None:
    data = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: name for i, name in enumerate(CLASS_NAMES)},
    }
    with open(out_dir / "data.yaml", "w", encoding="utf-8") as f:
        yaml.dump(data, f, allow_unicode=True, default_flow_style=False)


def create_synthetic_mini(out_dir: Path, images_per_class: int = 10) -> None:
    """Create tiny YOLO dataset for local pipeline verify."""
    logger.info("Creating synthetic mini dataset at %s", out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)

    for split, ratio in [("train", 0.7), ("val", 0.15), ("test", 0.15)]:
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    rng = random.Random(42)
    all_items: list[tuple[int, np.ndarray, list[tuple[float, float, float, float]]]] = []

    for cls_id, cls_name in enumerate(CLASS_NAMES):
        for i in range(images_per_class):
            img = rng.randint(180, 220) * np.ones((200, 200), dtype=np.uint8)
            # defect blob
            cx = rng.randint(40, 160)
            cy = rng.randint(40, 160)
            w = rng.randint(15, 50)
            h = rng.randint(10, 40)
            x1, y1 = max(0, cx - w // 2), max(0, cy - h // 2)
            x2, y2 = min(199, cx + w // 2), min(199, cy + h // 2)
            cv2.rectangle(img, (x1, y1), (x2, y2), 80, -1)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            xc = ((x1 + x2) / 2) / 200
            yc = ((y1 + y2) / 2) / 200
            bw = (x2 - x1) / 200
            bh = (y2 - y1) / 200
            all_items.append((cls_id, img_rgb, [(xc, yc, bw, bh)]))

    rng.shuffle(all_items)
    n = len(all_items)
    n_train = int(n * 0.7)
    n_val = int(n * 0.15)

    splits = (
        ("train", all_items[:n_train]),
        ("val", all_items[n_train : n_train + n_val]),
        ("test", all_items[n_train + n_val :]),
    )

    for split, items in splits:
        for idx, (cls_id, img, boxes) in enumerate(items):
            stem = f"{CLASS_NAMES[cls_id]}_{split}_{idx:04d}"
            img_path = out_dir / "images" / split / f"{stem}.jpg"
            lbl_path = out_dir / "labels" / split / f"{stem}.txt"
            cv2.imwrite(str(img_path), img)
            with open(lbl_path, "w", encoding="utf-8") as f:
                for xc, yc, bw, bh in boxes:
                    f.write(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")

    _write_yaml(out_dir)
    logger.info("Synthetic mini: %d images total", n)


def voc_to_yolo_bbox(xmin: float, ymin: float, xmax: float, ymax: float, w: int, h: int):
    xc = ((xmin + xmax) / 2) / w
    yc = ((ymin + ymax) / 2) / h
    bw = (xmax - xmin) / w
    bh = (ymax - ymin) / h
    return xc, yc, bw, bh


def convert_voc_layout(raw_dir: Path, out_dir: Path) -> None:
    """Convert PASCAL VOC style NEU-DET to YOLO."""
    import xml.etree.ElementTree as ET

    xml_files = list(raw_dir.rglob("*.xml"))
    if not xml_files:
        raise FileNotFoundError(f"No XML annotations under {raw_dir}")

    pairs: list[tuple[Path, Path]] = []
    for xml_path in xml_files:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        filename = root.findtext("filename") or xml_path.stem + ".jpg"
        img_candidates = list(raw_dir.rglob(filename))
        if not img_candidates:
            img_candidates = list(raw_dir.rglob(xml_path.stem + ".*"))
        img_candidates = [p for p in img_candidates if p.suffix.lower() in {".jpg", ".bmp", ".png"}]
        if not img_candidates:
            logger.warning("No image for %s", xml_path)
            continue
        pairs.append((img_candidates[0], xml_path))

    rng = random.Random(42)
    rng.shuffle(pairs)
    n = len(pairs)
    n_train, n_val = int(n * 0.7), int(n * 0.15)
    split_map = (
        ("train", pairs[:n_train]),
        ("val", pairs[n_train : n_train + n_val]),
        ("test", pairs[n_train + n_val :]),
    )

    if out_dir.exists():
        shutil.rmtree(out_dir)

    name_to_id = {n: i for i, n in enumerate(CLASS_NAMES)}

    for split, items in split_map:
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        for img_path, xml_path in items:
            tree = ET.parse(xml_path)
            root = tree.getroot()
            size = root.find("size")
            w = int(size.findtext("width"))
            h = int(size.findtext("height"))
            stem = img_path.stem
            out_img = out_dir / "images" / split / f"{stem}{img_path.suffix.lower()}"
            out_lbl = out_dir / "labels" / split / f"{stem}.txt"
            shutil.copy2(img_path, out_img)
            lines = []
            for obj in root.findall("object"):
                cls_name = obj.findtext("name").strip().lower().replace(" ", "_")
                if cls_name not in name_to_id:
                    for k in name_to_id:
                        if k in cls_name or cls_name in k:
                            cls_name = k
                            break
                if cls_name not in name_to_id:
                    logger.warning("Unknown class %s in %s", cls_name, xml_path)
                    continue
                bb = obj.find("bndbox")
                xmin = float(bb.findtext("xmin"))
                ymin = float(bb.findtext("ymin"))
                xmax = float(bb.findtext("xmax"))
                ymax = float(bb.findtext("ymax"))
                xc, yc, bw, bh = voc_to_yolo_bbox(xmin, ymin, xmax, ymax, w, h)
                lines.append(f"{name_to_id[cls_name]} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")
            with open(out_lbl, "w", encoding="utf-8") as f:
                f.writelines(lines)

    _write_yaml(out_dir)
    logger.info("Converted %d VOC samples to YOLO at %s", n, out_dir)


def extract_zip(zip_path: Path, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest)
    # find directory with xml or images
    if list(dest.rglob("*.xml")):
        return dest
    subdirs = [p for p in dest.iterdir() if p.is_dir()]
    return subdirs[0] if len(subdirs) == 1 else dest


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare NEU-DET YOLO dataset")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "processed" / "neu_det")
    parser.add_argument("--raw-zip", type=Path, default=ROOT / "data" / "raw" / "neu_det" / "neu_det.zip")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw" / "neu_det" / "extracted")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--synthetic-mini", action="store_true", help="No download; create mini set for verify")
    args = parser.parse_args()

    if args.synthetic_mini:
        create_synthetic_mini(args.output)
        return 0

    raw_dir = args.raw_dir
    if args.raw_zip.exists():
        logger.info("Extracting %s", args.raw_zip)
        raw_dir = extract_zip(args.raw_zip, args.raw_dir)
    elif not raw_dir.exists() or not list(raw_dir.rglob("*.xml")):
        print(NEU_DOWNLOAD_HINT)
        if args.skip_download:
            logger.error("Raw data not found. Use --synthetic-mini for local verify.")
            return 1
        return 1

    convert_voc_layout(raw_dir, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
