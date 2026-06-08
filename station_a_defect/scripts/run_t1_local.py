#!/usr/bin/env python3
"""T1 本机一键：8n fine-tune + 11n A/B（按显存防 OOM）。

干什么：
  检测 CUDA 显存 → 推荐 batch → 调 run_t1_finetune_ab.py；
  使用根目录 .venv，无需魔搭 .venv-ms。

通俗类比：
  本地两选手加训，先量油箱再定配速，避免半路抛锚（OOM）。

大概逻辑：
  1. preflight：best.pt、数据集、可选 yolo11n 缓存
  2. ivp.gpu_batch 算 batch（config finetune.batch_size 为上限）
  3. subprocess run_t1_finetune_ab.py

产出：
  checkpoints/station_a/ab/best_8n_finetune_v2.pt
  checkpoints/station_a/ab/best_11n_finetune_v2.pt

文档：docs/training/STATION_A_T1_LOCAL.md
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.config_loader import env_override_data_root, load_yaml
from ivp.gpu_batch import detect_cuda_vram_gb, recommend_yolo_batch
from ivp.logging_utils import setup_logger

logger = setup_logger("run_t1_local")

RUN_T1 = ROOT / "station_a_defect" / "scripts" / "run_t1_finetune_ab.py"
PROD_BEST = ROOT / "checkpoints" / "station_a" / "best.pt"
YOLO11N = ROOT / "checkpoints" / "station_a" / "cache" / "yolo11n.pt"
DATA_TRAIN = ROOT / "data" / "processed" / "neu_det" / "images" / "train"
_MIN_PT_BYTES = 4_000_000


def _preflight(*, require_11n: bool) -> None:
    missing: list[str] = []
    if not PROD_BEST.exists() or PROD_BEST.stat().st_size < _MIN_PT_BYTES:
        missing.append(str(PROD_BEST))
    if not DATA_TRAIN.is_dir():
        missing.append(str(DATA_TRAIN))
    if require_11n and (not YOLO11N.exists() or YOLO11N.stat().st_size < _MIN_PT_BYTES):
        missing.append(
            f"{YOLO11N} — run: python station_a_defect/scripts/pack_modelscope_upload.py "
            "(only fetches yolo11n) or see docs/training/STATION_A_T1_LOCAL.md"
        )
    if missing:
        raise FileNotFoundError("Preflight failed:\n  " + "\n  ".join(missing))
    logger.info("Preflight OK")


def _resolve_batch(cfg: dict, override: int | None) -> int:
    if override is not None:
        return override
    finetune = cfg.get("training", {}).get("finetune", {})
    imgsz = int(cfg.get("model", {}).get("imgsz", 640))
    cap = finetune.get("batch_size")
    vram = detect_cuda_vram_gb()
    if vram is not None:
        batch = recommend_yolo_batch(vram, imgsz=imgsz)
        logger.info("GPU VRAM %.1f GB → recommended batch=%d (imgsz=%d)", vram, batch, imgsz)
    else:
        batch = int(cap) if cap is not None else 4
        logger.warning("CUDA unavailable — batch=%d (CPU training will be very slow)", batch)
    if cap is not None and batch > int(cap):
        logger.info("Capped batch %d → config finetune.batch_size=%d", batch, cap)
        batch = int(cap)
    return batch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="T1 local: 8n + 11n with VRAM-safe batch.")
    p.add_argument("--config", type=Path, default=ROOT / "station_a_defect" / "config.yaml")
    p.add_argument("--batch-size", type=int, default=None, help="Override auto-detected batch")
    p.add_argument("--smoke", action="store_true", help="3 epochs per run")
    p.add_argument("--skip-verify", action="store_true")
    p.add_argument("--skip-8n", action="store_true")
    p.add_argument("--skip-11n", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Print batch and exit")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    os.chdir(ROOT)
    cfg = env_override_data_root(load_yaml(args.config))
    _preflight(require_11n=not args.skip_11n)

    batch = _resolve_batch(cfg, args.batch_size)
    if args.dry_run:
        logger.info("dry-run: batch_size=%d", batch)
        return 0

    cmd = [sys.executable, str(RUN_T1), "--batch-size", str(batch)]
    if args.smoke:
        cmd.append("--smoke")
    if args.skip_verify:
        cmd.append("--skip-verify")
    if args.skip_8n:
        cmd.append("--skip-8n")
    if args.skip_11n:
        cmd.append("--skip-11n")

    logger.info("RUN: %s", " ".join(cmd))
    logger.info(
        "OOM tip: set finetune.batch_size lower in config.yaml, or rerun with --batch-size 2"
    )
    return subprocess.call(cmd, cwd=str(ROOT))


if __name__ == "__main__":
    raise SystemExit(main())
