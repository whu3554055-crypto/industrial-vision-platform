#!/usr/bin/env python3
"""T1 魔搭一键：独立 .venv-ms + 锁定依赖，再跑 run_t1_finetune_ab。

干什么：
  在仓库内建 .venv-ms（--system-site-packages 继承 DSW 的 torch/CUDA），
  pip 装 requirements-modelscope.txt，用 venv 的 python 训练。

通俗类比：
  不跟别人共用厨房，自己搭一个小灶台，调料版本自己定。

大概逻辑：
  1. preflight 校验数据/权重/脚本齐全
  2. 创建或复用 .venv-ms，装锁定依赖并验 numpy/opencv/ultralytics
  3. 验 CUDA 可用后 subprocess 调 run_t1_finetune_ab.py --pack

产出：modelscope_t1_output.zip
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

VENV_DIR = ROOT / ".venv-ms"
REQ_FILE = ROOT / "station_a_defect" / "requirements-modelscope.txt"
RUN_T1 = ROOT / "station_a_defect" / "scripts" / "run_t1_finetune_ab.py"
TRAIN_PY = ROOT / "station_a_defect" / "scripts" / "train.py"
SYNC_PY = ROOT / "station_a_defect" / "scripts" / "sync_data_yaml_path.py"
PROD_BEST = ROOT / "checkpoints" / "station_a" / "best.pt"
YOLO11N = ROOT / "checkpoints" / "station_a" / "cache" / "yolo11n.pt"
_MIN_PT_BYTES = 4_000_000

PIP_INDEXES = (
    "https://mirrors.aliyun.com/pypi/simple/",
    "https://pypi.tuna.tsinghua.edu.cn/simple",
    "https://pypi.mirrors.ustc.edu.cn/simple/",
    "https://pypi.org/simple",
)


def _venv_python_path() -> Path:
    return VENV_DIR / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def venv_python() -> Path:
    py = _venv_python_path()
    if not py.exists():
        raise FileNotFoundError(f"venv python missing: {py}")
    return py


def _ensure_env() -> None:
    os.environ.setdefault("IVP_ROOT", str(ROOT))
    os.environ.setdefault("DATA_ROOT", str(ROOT / "data" / "processed" / "neu_det"))
    logger.info("IVP_ROOT=%s", os.environ["IVP_ROOT"])
    logger.info("DATA_ROOT=%s", os.environ["DATA_ROOT"])


def _preflight(*, require_11n: bool = True) -> None:
    """解压/路径/权重不全时在装 venv 前 fail fast。"""
    missing: list[str] = []
    for label, path in (
        ("requirements", REQ_FILE),
        ("run_t1", RUN_T1),
        ("train", TRAIN_PY),
        ("sync_data_yaml", SYNC_PY),
        ("phase1 best.pt", PROD_BEST),
    ):
        if not path.exists():
            missing.append(f"{label}: {path}")

    data_root = Path(os.environ["DATA_ROOT"])
    if not (data_root / "data.yaml").exists():
        missing.append(f"data.yaml: {data_root / 'data.yaml'}")
    if not (data_root / "images" / "train").is_dir():
        missing.append(f"images/train: {data_root / 'images' / 'train'}")

    if missing:
        raise FileNotFoundError(
            "Preflight failed — zip incomplete or wrong IVP_ROOT:\n  "
            + "\n  ".join(missing)
        )

    if PROD_BEST.stat().st_size < _MIN_PT_BYTES:
        raise FileNotFoundError(f"Phase 1 best.pt too small (<4MB): {PROD_BEST}")

    if require_11n:
        if not YOLO11N.exists() or YOLO11N.stat().st_size < _MIN_PT_BYTES:
            raise FileNotFoundError(
                f"Missing bundled yolo11n.pt (re-pack with pack_modelscope_upload.py): {YOLO11N}"
            )

    logger.info("Preflight OK: data + weights + scripts")


def _create_venv() -> None:
    py = _venv_python_path()
    if py.exists():
        logger.info("venv exists: %s", VENV_DIR)
        return
    if VENV_DIR.exists():
        import shutil

        logger.warning("Broken venv dir without python — removing %s", VENV_DIR)
        shutil.rmtree(VENV_DIR)
    logger.info("Creating venv (system-site-packages for torch/CUDA): %s", VENV_DIR)
    subprocess.check_call([sys.executable, "-m", "venv", "--system-site-packages", str(VENV_DIR)])
    if not py.exists():
        raise FileNotFoundError(
            f"venv creation failed: {py}\n"
            "Try: python -m venv --system-site-packages .venv-ms  (from repo root)"
        )


def _pip_in_venv(args: list[str]) -> None:
    py = venv_python()
    last_err: subprocess.CalledProcessError | None = None
    for index in PIP_INDEXES:
        cmd = [str(py), "-m", "pip", "install", "-q", "-i", index, *args]
        logger.info("RUN: %s", " ".join(cmd))
        try:
            subprocess.check_call(cmd)
            return
        except subprocess.CalledProcessError as exc:
            last_err = exc
            logger.warning("pip failed: %s", index)
    raise RuntimeError("pip install failed") from last_err


def _setup_venv_deps() -> None:
    if not REQ_FILE.exists():
        raise FileNotFoundError(f"Missing {REQ_FILE}")
    _pip_in_venv(["--upgrade", "pip"])
    _pip_in_venv(["--force-reinstall", "-r", str(REQ_FILE)])

    py = venv_python()
    check = subprocess.check_output(
        [
            str(py),
            "-c",
            "import numpy,cv2,ultralytics; "
            "assert hasattr(numpy, 'trapz'), 'need numpy 1.x (trapz missing)'; "
            "print(numpy.__version__, cv2.__version__, ultralytics.__version__)",
        ],
        text=True,
    ).strip()
    logger.info("venv OK: numpy/cv2/ultralytics %s", check)


def _check_cuda_in_venv() -> None:
    py = venv_python()
    subprocess.check_call(
        [
            str(py),
            "-c",
            "import torch; assert torch.cuda.is_available(); "
            "print('CUDA', torch.cuda.get_device_name(0))",
        ],
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ModelScope T1: isolated venv + train.")
    p.add_argument("--smoke", action="store_true", help="3-epoch smoke test")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument(
        "--recreate-venv",
        action="store_true",
        help="Delete .venv-ms and rebuild",
    )
    p.add_argument(
        "--preflight-only",
        action="store_true",
        help="Only validate zip/paths/deps; skip training",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    os.chdir(ROOT)
    _ensure_env()
    _preflight()

    if args.recreate_venv and VENV_DIR.exists():
        import shutil

        shutil.rmtree(VENV_DIR)
        logger.info("Removed old venv")

    _create_venv()
    _setup_venv_deps()
    _check_cuda_in_venv()

    logger.info("Syncing data.yaml for Linux paths...")
    if subprocess.call([str(venv_python()), str(SYNC_PY)], cwd=str(ROOT)) != 0:
        logger.error("sync_data_yaml_path failed")
        return 1

    if args.preflight_only:
        logger.info("=== Preflight-only OK (venv + CUDA + data.yaml) ===")
        return 0

    py = venv_python()
    cmd = [str(py), str(RUN_T1), "--pack"]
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
    logger.info("=== Done === Download: %s", out_zip)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
