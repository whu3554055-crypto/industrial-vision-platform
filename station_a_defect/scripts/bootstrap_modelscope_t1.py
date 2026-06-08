#!/usr/bin/env python3
"""T1 魔搭一键入口（Python 版，避免 .sh 在 Windows 打包后 CRLF 报错）。

干什么：
  检测 CUDA → pip 装 ultralytics → 调 run_t1_finetune_ab.py --pack。
  与 bootstrap_modelscope_t1.sh 等价；魔搭/Linux 优先用本脚本。

通俗类比：
  与 .sh 是同一趟班车，只是换 Python 司机，不踩换行符的坑。

大概逻辑：
  1. 设 IVP_ROOT / DATA_ROOT（可用环境变量覆盖）
  2. 检查 torch.cuda
  3. pip install 依赖
  4. subprocess 跑 run_t1_finetune_ab.py

产出：modelscope_t1_output.zip（由 run_t1_finetune_ab 生成）
文档：docs/training/STATION_A_T1_MODELSCOPE.md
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

from ivp.logging_utils import setup_logger

logger = setup_logger("bootstrap_modelscope_t1")

RUN_T1 = ROOT / "station_a_defect" / "scripts" / "run_t1_finetune_ab.py"
PIP_DEPS = ("ultralytics", "PyYAML", "opencv-python-headless")


def _ensure_env() -> None:
    os.environ.setdefault("IVP_ROOT", str(ROOT))
    os.environ.setdefault("DATA_ROOT", str(ROOT / "data" / "processed" / "neu_det"))
    logger.info("IVP_ROOT=%s", os.environ["IVP_ROOT"])
    logger.info("DATA_ROOT=%s", os.environ["DATA_ROOT"])


def _check_cuda() -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA — create a GPU Notebook on ModelScope")
    logger.info("CUDA: %s", torch.cuda.get_device_name(0))


def _pip_install() -> None:
    """魔搭预装 tensorflow/spacy 等，全量 resolve 常报 ERROR；YOLO 只需 torch+ultralytics。"""
    try:
        import ultralytics  # noqa: F401

        logger.info("ultralytics already importable — skip ultralytics pip")
    except ImportError:
        cmd = [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "ultralytics"]
        logger.info("RUN: %s", " ".join(cmd))
        subprocess.check_call(cmd)

    for pkg in ("PyYAML", "opencv-python-headless"):
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

    import ultralytics  # noqa: F401

    logger.info("ultralytics import OK")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ModelScope T1 bootstrap (Python, CRLF-safe).")
    p.add_argument("--smoke", action="store_true", help="3 epochs per run")
    p.add_argument("--batch-size", type=int, default=None)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    os.chdir(ROOT)
    _ensure_env()
    _check_cuda()
    _pip_install()

    cmd = [sys.executable, str(RUN_T1), "--pack"]
    if args.smoke:
        cmd.append("--smoke")
    if args.batch_size is not None:
        cmd.extend(["--batch-size", str(args.batch_size)])
    elif os.environ.get("BATCH_SIZE"):
        cmd.extend(["--batch-size", os.environ["BATCH_SIZE"]])

    logger.info("RUN: %s", " ".join(cmd))
    rc = subprocess.call(cmd, cwd=str(ROOT))
    if rc != 0:
        return rc

    out_zip = ROOT / "modelscope_t1_output.zip"
    logger.info("=== Done ===")
    logger.info("Download: %s", out_zip)
    if out_zip.exists():
        logger.info("Size: %d KB", out_zip.stat().st_size // 1024)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
