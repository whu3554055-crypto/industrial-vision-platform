#!/usr/bin/env python3
"""准备 V2-Lite AD 数据集：ok_bank（无缺陷补丁）+ pseudo_defect（合成伪缺陷）。

NEU-DET 的 train 图几乎张张有缺陷标注，没有「整图 OK」。本脚本做法：
  · ok_bank：从 train 图裁剪与所有 GT 框不重叠的补丁，模拟「合格表面纹理」
  · pseudo_defect：在 ok_bank 补丁上叠加粉尘/反光/油渍，供 L2 测 AD 误报

用法（本机 venv）：
  python station_a_defect\\scripts\\prepare_ad_datasets.py
  python station_a_defect\\scripts\\prepare_ad_datasets.py --count-ok 200 --count-pseudo 50

产出：
  data/processed/ad/ok_bank/*.jpg
  data/processed/ad/pseudo_defect/*.jpg
  results/station_a/ad_datasets.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.config_loader import env_override_data_root, load_yaml
from ivp.logging_utils import setup_logger
from ivp.metrics_io import save_metrics

logger = setup_logger("prepare_ad_datasets")

DEFAULT_OK_DIR = ROOT / "data" / "processed" / "ad" / "ok_bank"
DEFAULT_PSEUDO_DIR = ROOT / "data" / "processed" / "ad" / "pseudo_defect"


def load_yolo_boxes(label_path: Path, img_w: int, img_h: int) -> list[np.ndarray]:
    if not label_path.exists():
        return []
    boxes: list[np.ndarray] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.strip().split()
        xc, yc, bw, bh = map(float, parts[1:5])
        x1 = (xc - bw / 2) * img_w
        y1 = (yc - bh / 2) * img_h
        x2 = (xc + bw / 2) * img_w
        y2 = (yc + bh / 2) * img_h
        boxes.append(np.array([x1, y1, x2, y2], dtype=np.float32))
    return boxes


def expand_box(box: np.ndarray, margin_px: float) -> np.ndarray:
    return np.array(
        [
            box[0] - margin_px,
            box[1] - margin_px,
            box[2] + margin_px,
            box[3] + margin_px,
        ],
        dtype=np.float32,
    )


def rects_overlap(a: np.ndarray, b: np.ndarray) -> bool:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    return x2 > x1 and y2 > y1


def patch_is_clear(px: int, py: int, pw: int, ph: int, gt_boxes: list[np.ndarray], margin_px: float) -> bool:
    patch = np.array([px, py, px + pw, py + ph], dtype=np.float32)
    for box in gt_boxes:
        if rects_overlap(patch, expand_box(box, margin_px)):
            return False
    return True


def sample_ok_patches(
    image_paths: list[Path],
    label_dir: Path,
    out_dir: Path,
    count: int,
    patch_size: int,
    margin_px: float,
    rng: random.Random,
    attempts_per_image: int = 40,
) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[dict] = []
    order = image_paths.copy()
    rng.shuffle(order)

    for img_path in order:
        if len(saved) >= count:
            break
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        h, w = img.shape[:2]
        if w < patch_size or h < patch_size:
            continue
        gt_boxes = load_yolo_boxes(label_dir / f"{img_path.stem}.txt", w, h)

        for _ in range(attempts_per_image):
            if len(saved) >= count:
                break
            px = rng.randint(0, w - patch_size)
            py = rng.randint(0, h - patch_size)
            if not patch_is_clear(px, py, patch_size, patch_size, gt_boxes, margin_px):
                continue
            patch = img[py : py + patch_size, px : px + patch_size]
            name = f"ok_{len(saved) + 1:05d}.jpg"
            cv2.imwrite(str(out_dir / name), patch)
            saved.append(
                {
                    "file": name,
                    "source_image": img_path.name,
                    "patch_xy": [px, py],
                    "patch_size": patch_size,
                }
            )

    return saved


def add_dust(patch: np.ndarray, rng: random.Random) -> np.ndarray:
    out = patch.copy()
    h, w = out.shape[:2]
    n = rng.randint(8, 35)
    for _ in range(n):
        cx, cy = rng.randint(0, w - 1), rng.randint(0, h - 1)
        r = rng.randint(1, max(2, min(w, h) // 20))
        shade = rng.randint(190, 255)
        cv2.circle(out, (cx, cy), r, int(shade), -1)
    return out


def add_glare(patch: np.ndarray, rng: random.Random) -> np.ndarray:
    out = patch.astype(np.float32)
    h, w = out.shape[:2]
    angle = rng.uniform(0, np.pi)
    cx, cy = w / 2, h / 2
    yy, xx = np.ogrid[:h, :w]
    v = (xx - cx) * np.cos(angle) + (yy - cy) * np.sin(angle)
    sigma = min(w, h) * 0.35
    mask = np.exp(-(v * v) / (2 * sigma * sigma))
    strength = rng.uniform(0.25, 0.55)
    out = np.clip(out + mask * 255 * strength, 0, 255).astype(np.uint8)
    return out


def add_smudge(patch: np.ndarray, rng: random.Random) -> np.ndarray:
    out = patch.copy()
    h, w = out.shape[:2]
    cx, cy = rng.randint(w // 4, 3 * w // 4), rng.randint(h // 4, 3 * h // 4)
    ax, ay = rng.randint(w // 6, w // 3), rng.randint(h // 8, h // 4)
    blurred = cv2.GaussianBlur(out, (0, 0), sigmaX=rng.uniform(2.0, 5.0))
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(mask, (cx, cy), (ax, ay), rng.randint(0, 180), 0, 360, 255, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), 3)
    alpha = (mask.astype(np.float32) / 255.0) * rng.uniform(0.35, 0.65)
    out = np.clip(out * (1 - alpha) + blurred * alpha, 0, 255).astype(np.uint8)
    return out


PSEUDO_FNS = {
    "dust": add_dust,
    "glare": add_glare,
    "smudge": add_smudge,
}


def build_pseudo_defects(
    ok_dir: Path,
    out_dir: Path,
    count: int,
    rng: random.Random,
) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ok_files = sorted(ok_dir.glob("*.jpg"))
    if not ok_files:
        logger.error("ok_bank is empty — run ok_bank step first")
        return []

    saved: list[dict] = []
    kinds = list(PSEUDO_FNS.keys())
    for i in range(count):
        src = ok_files[i % len(ok_files)]
        kind = kinds[i % len(kinds)]
        patch = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
        if patch is None:
            continue
        out_img = PSEUDO_FNS[kind](patch, rng)
        name = f"pseudo_{kind}_{i + 1:03d}.jpg"
        cv2.imwrite(str(out_dir / name), out_img)
        saved.append({"file": name, "source_ok": src.name, "effect": kind})

    return saved


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build ok_bank and pseudo_defect for AD (V2-Lite L0).")
    p.add_argument("--config", type=Path, default=ROOT / "station_a_defect" / "config.yaml")
    p.add_argument("--split", default="train", help="YOLO split to sample ok patches from (default: train)")
    p.add_argument("--count-ok", type=int, default=200)
    p.add_argument("--count-pseudo", type=int, default=50)
    p.add_argument("--patch-size", type=int, default=128)
    p.add_argument("--margin-px", type=float, default=8.0, help="Expand GT boxes by this many pixels when rejecting crops")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ok-dir", type=Path, default=DEFAULT_OK_DIR)
    p.add_argument("--pseudo-dir", type=Path, default=DEFAULT_PSEUDO_DIR)
    p.add_argument("--skip-ok", action="store_true")
    p.add_argument("--skip-pseudo", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    rng = random.Random(args.seed)
    cfg = env_override_data_root(load_yaml(args.config))

    data_yaml = Path(cfg["data"]["data_yaml"])
    if not data_yaml.exists():
        logger.error("Missing %s — run prepare_neu_det.py first", data_yaml)
        return 1

    with open(data_yaml, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)
    data_root = Path(data_cfg["path"])
    img_dir = data_root / "images" / args.split
    label_dir = data_root / "labels" / args.split
    if not img_dir.exists():
        logger.error("Missing image dir %s", img_dir)
        return 1

    image_paths = sorted(img_dir.glob("*.jpg"))
    if not image_paths:
        logger.error("No images in %s", img_dir)
        return 1

    ok_records: list[dict] = []
    pseudo_records: list[dict] = []

    if not args.skip_ok:
        logger.info(
            "Sampling %d OK patches (%dpx) from %s (%d images)",
            args.count_ok,
            args.patch_size,
            args.split,
            len(image_paths),
        )
        ok_records = sample_ok_patches(
            image_paths,
            label_dir,
            args.ok_dir,
            args.count_ok,
            args.patch_size,
            args.margin_px,
            rng,
        )
        logger.info("ok_bank: %d patches -> %s", len(ok_records), args.ok_dir)
        if len(ok_records) < args.count_ok:
            logger.warning(
                "Only %d/%d ok patches — try smaller --patch-size or increase train images",
                len(ok_records),
                args.count_ok,
            )

    if not args.skip_pseudo:
        logger.info("Building %d pseudo_defect images", args.count_pseudo)
        pseudo_records = build_pseudo_defects(args.ok_dir, args.pseudo_dir, args.count_pseudo, rng)
        logger.info("pseudo_defect: %d images -> %s", len(pseudo_records), args.pseudo_dir)

    payload = {
        "split": args.split,
        "patch_size": args.patch_size,
        "margin_px": args.margin_px,
        "ok_bank_dir": str(args.ok_dir.relative_to(ROOT)).replace("\\", "/"),
        "pseudo_defect_dir": str(args.pseudo_dir.relative_to(ROOT)).replace("\\", "/"),
        "ok_count": len(ok_records),
        "pseudo_count": len(pseudo_records),
        "ok_target": args.count_ok,
        "pseudo_target": args.count_pseudo,
        "ok_samples": ok_records[:5],
        "pseudo_samples": pseudo_records[:5],
    }
    metrics_path = save_metrics("station_a", "ad_datasets", payload)
    logger.info("Manifest: %s", metrics_path)

    ok_ok = len(ok_records) >= args.count_ok
    pseudo_ok = len(pseudo_records) >= args.count_pseudo
    if not args.skip_ok and not ok_ok:
        return 1
    if not args.skip_pseudo and not pseudo_ok:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
