#!/usr/bin/env python3
"""L2 本机前置检查：数据、依赖、backbone 是否可离线跑 train_ad.py。

干什么：
  训练前一次性核对 ok_bank / pseudo / anomalib / GPU / backbone 缓存，
  缺项打印可复制修复命令，避免 train_ad 跑到一半才失败。

用法：
  python station_a_defect\\scripts\\verify_ad_ready.py
  python station_a_defect\\scripts\\verify_ad_ready.py --fix-hint

产出：终端 PASSED / FAILED；exit 0/1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.cave.ad_backbone import is_backbone_cached, timm_cache_path
from ivp.cave.ad_roi import parse_ad_cfg
from ivp.config_loader import env_override_data_root, load_yaml
from ivp.logging_utils import setup_logger

logger = setup_logger("verify_ad_ready")


def _count_jpg(folder: Path) -> int:
    if not folder.exists():
        return 0
    return len(list(folder.glob("*.jpg"))) + len(list(folder.glob("*.png")))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Preflight checks for L2 train_ad.py (local).")
    p.add_argument("--config", type=Path, default=ROOT / "station_a_defect" / "config.yaml")
    return p.parse_args()


def check_ad_ready(cfg: dict) -> tuple[bool, list[str], list[str]]:
    """返回 (passed, errors, fix_hints)。"""
    ad_cfg = parse_ad_cfg(cfg)
    min_ok = int(cfg.get("ad", {}).get("min_ok_count", 200))
    min_pseudo = int(cfg.get("ad", {}).get("min_pseudo_count", 50))

    ok_dir = Path(ad_cfg["ok_bank_dir"])
    pseudo_dir = Path(ad_cfg["pseudo_defect_dir"])
    weights_path = Path(ad_cfg["weights_path"])
    backbone = ad_cfg["backbone"]

    ok_n = _count_jpg(ok_dir)
    pseudo_n = _count_jpg(pseudo_dir)
    cached = is_backbone_cached(backbone)

    errors: list[str] = []
    hints: list[str] = []

    try:
        import anomalib  # noqa: F401
    except ImportError:
        errors.append("anomalib not installed")
        hints.append('pip install "anomalib>=2.0.0,<3.0"')

    if ok_n < min_ok:
        errors.append(f"ok_bank {ok_n} < {min_ok}")
        hints.append("python station_a_defect\\scripts\\prepare_ad_datasets.py")

    if pseudo_n < min_pseudo:
        errors.append(f"pseudo_defect {pseudo_n} < {min_pseudo}")
        hints.append("python station_a_defect\\scripts\\prepare_ad_datasets.py")

    if not cached and not weights_path.exists():
        errors.append(f"backbone not cached and missing {weights_path}")
        hints.append("python station_a_defect\\scripts\\download_ad_backbone.py")

    try:
        import torch  # noqa: F401
    except ImportError:
        errors.append("torch not installed")

    return len(errors) == 0, errors, hints


def main() -> int:
    args = parse_args()
    cfg = env_override_data_root(load_yaml(args.config))
    ad_cfg = parse_ad_cfg(cfg)
    passed, errors, hints = check_ad_ready(cfg)

    if is_backbone_cached(ad_cfg["backbone"]):
        logger.info("backbone cache: %s", timm_cache_path(ad_cfg["backbone"]))
    elif Path(ad_cfg["weights_path"]).exists():
        logger.info("backbone local file: %s", ad_cfg["weights_path"])

    try:
        import torch

        if torch.cuda.is_available():
            logger.info("CUDA: %s", torch.cuda.get_device_name(0))
        else:
            logger.warning("CUDA not available — train_ad will use CPU (slower)")
    except ImportError:
        pass

    ok_n = _count_jpg(Path(ad_cfg["ok_bank_dir"]))
    pseudo_n = _count_jpg(Path(ad_cfg["pseudo_defect_dir"]))
    logger.info("ok_bank: %d  pseudo_defect: %d", ok_n, pseudo_n)

    if not passed:
        logger.error("verify_ad_ready FAILED:")
        for e in errors:
            logger.error("  - %s", e)
        logger.error("Fix:")
        for h in hints:
            logger.error("  %s", h)
        return 1

    logger.info("verify_ad_ready PASSED — run: python station_a_defect\\scripts\\train_ad.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
