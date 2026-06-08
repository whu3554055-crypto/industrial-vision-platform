#!/usr/bin/env python3
"""下载 PatchCore backbone 权重到本机（弱网/离线 L2 前置，只需成功一次）。

干什么：
  将 wide_resnet50_2 的 .pth 下载到 config 指定路径；
  后续 train_ad.py 会拷入 timm 缓存，并可用 --offline 完全离线训练。

用法：
  python station_a_defect\\scripts\\download_ad_backbone.py
  python station_a_defect\\scripts\\download_ad_backbone.py --backbone resnet18

产出：checkpoints/station_a/backbones/*.pth
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.cave.ad_backbone import BACKBONE_URLS, ensure_backbone_ready, is_backbone_cached, timm_cache_path
from ivp.config_loader import load_yaml
from ivp.logging_utils import setup_logger

logger = setup_logger("download_ad_backbone")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download timm backbone for PatchCore (L2).")
    p.add_argument("--config", type=Path, default=ROOT / "station_a_defect" / "config.yaml")
    p.add_argument("--backbone", type=str, default=None, help="Override config ad.model.backbone")
    p.add_argument("--out", type=Path, default=None, help="Override output .pth path")
    return p.parse_args()


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s", url)
    logger.info("  -> %s", dest)
    urllib.request.urlretrieve(url, dest)
    if not dest.exists() or dest.stat().st_size < 1_000_000:
        raise RuntimeError(f"Download failed or file too small: {dest}")


def main() -> int:
    args = parse_args()
    cfg = load_yaml(args.config)
    ad = cfg.get("ad", {})
    model = ad.get("model", {})
    backbone = args.backbone or model.get("backbone", "wide_resnet50_2")
    default_out = Path(
        model.get(
            "weights_path",
            ROOT / "checkpoints" / "station_a" / "backbones" / "wide_resnet50_racm-8234f177.pth",
        )
    )
    out = args.out or default_out

    if is_backbone_cached(backbone):
        logger.info("timm cache already has %s: %s", backbone, timm_cache_path(backbone))
        if out.exists():
            logger.info("Local copy exists: %s", out)
            return 0

    url = BACKBONE_URLS.get(backbone)
    if not url:
        logger.error("No download URL for backbone %s — add to ad_backbone.BACKBONE_URLS", backbone)
        return 1

    try:
        download_file(url, out)
    except Exception as exc:
        logger.error("Download failed: %s", exc)
        logger.error("Manual: browser open %s → save as %s", url, out)
        return 1

    ensure_backbone_ready(backbone, out, try_download=False)
    logger.info("OK: %s (timm cache seeded)", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
