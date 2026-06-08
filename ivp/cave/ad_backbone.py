"""PatchCore backbone 权重：离线/弱网环境下绕过 HuggingFace。

干什么：
  timm 默认优先从 huggingface.co 拉 wide_resnet50_2；国内/企业网常失败。
  本模块把用户本机 .pth 拷进 timm 缓存，并设 TIMM_USE_OLD_CACHE + HF_HUB_OFFLINE。

通俗类比：
  像先把「标准答案册」手动放进抽屉，再告诉程序「只许开抽屉，别上网订」。

大概逻辑：
  1. 查 timm 对该 backbone 的 GitHub 直链与缓存文件名
  2. 若 config 指定 weights_path 且文件存在 → 复制到 torch hub checkpoints
  3. 缓存仍缺失则尝试直链下载；失败则打印手动下载说明并 exit 1

调用方：station_a_defect/scripts/train_ad.py
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import Any

from ivp.logging_utils import setup_logger

logger = setup_logger("ad_backbone")

# timm wide_resnet50_2 官方 GitHub 直链（非 HuggingFace）
BACKBONE_URLS: dict[str, str] = {
    "wide_resnet50_2": (
        "https://github.com/rwightman/pytorch-image-models/releases/download/"
        "v0.1-weights/wide_resnet50_racm-8234f177.pth"
    ),
    "resnet18": (
        "https://github.com/huggingface/pytorch-image-models/releases/download/"
        "v0.1-rsb-weights/resnet18_a1_0-d63eafa0.pth"
    ),
}


def timm_cache_path(backbone: str) -> Path:
    from timm.models._hub import get_cache_dir
    from timm.models._registry import get_pretrained_cfg

    cfg = get_pretrained_cfg(backbone)
    if cfg is None or not cfg.url:
        raise ValueError(f"Unknown timm backbone: {backbone}")
    filename = cfg.url.rsplit("/", 1)[-1]
    return Path(get_cache_dir()) / filename


def is_backbone_cached(backbone: str) -> bool:
    from timm.models._hub import check_cached_file
    from timm.models._registry import get_pretrained_cfg

    cfg = get_pretrained_cfg(backbone)
    if cfg is None or not cfg.url:
        return False
    return bool(check_cached_file(cfg.url))


def _enable_offline_timm() -> None:
    os.environ["TIMM_USE_OLD_CACHE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"


def _manual_hint(backbone: str, local_path: Path, cache_path: Path) -> str:
    url = BACKBONE_URLS.get(backbone, "(see timm model card)")
    return (
        f"\nPatchCore backbone '{backbone}' weights not in timm cache.\n"
        f"Network to HuggingFace/GitHub failed — use manual download:\n"
        f"  1. Browser or phone hotspot download:\n"
        f"     {url}\n"
        f"  2. Save as:\n"
        f"     {local_path}\n"
        f"  3. Re-run: python station_a_defect\\scripts\\train_ad.py\n"
        f"     (script copies to timm cache: {cache_path})\n"
        f"  Or on Kaggle (network OK): same train_ad.py without local file.\n"
    )


def seed_timm_backbone_cache(
    backbone: str,
    weights_path: Path | None,
    *,
    try_download: bool = True,
) -> Path:
    """确保 timm 能从本地缓存加载 backbone，返回缓存路径。"""
    cache_path = timm_cache_path(backbone)
    local_path = weights_path

    if is_backbone_cached(backbone):
        _enable_offline_timm()
        logger.info("Backbone cache hit: %s", cache_path)
        return cache_path

    if local_path and local_path.exists():
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_path, cache_path)
        if is_backbone_cached(backbone):
            _enable_offline_timm()
            logger.info("Seeded timm cache from %s -> %s", local_path, cache_path)
            return cache_path
        logger.warning("Copied %s but hash check failed — file may be corrupt", local_path)

    if try_download:
        url = BACKBONE_URLS.get(backbone)
        if url and local_path:
            try:
                import urllib.request

                local_path = Path(local_path)
                local_path.parent.mkdir(parents=True, exist_ok=True)
                logger.info("Downloading backbone to local path: %s", local_path)
                urllib.request.urlretrieve(url, local_path)
                if local_path.exists() and is_backbone_cached(backbone) is False:
                    shutil.copy2(local_path, cache_path)
                if is_backbone_cached(backbone):
                    _enable_offline_timm()
                    logger.info("Backbone ready (local + timm cache)")
                    return cache_path
            except Exception as exc:
                logger.warning("Download to local path failed: %s", exc)

        if url:
            try:
                from timm.models._hub import download_cached_file

                logger.info("Trying timm download (GitHub): %s", url)
                download_cached_file(url, progress=True)
                if is_backbone_cached(backbone):
                    _enable_offline_timm()
                    logger.info("Downloaded backbone to %s", cache_path)
                    return cache_path
            except Exception as exc:
                logger.warning("timm download failed: %s", exc)

    default_local = local_path or Path("checkpoints/station_a/backbones") / cache_path.name
    msg = _manual_hint(backbone, default_local.resolve(), cache_path)
    logger.error(msg)
    raise SystemExit(1)


def ensure_backbone_ready(
    backbone: str,
    weights_path: Path | None = None,
    *,
    try_download: bool = True,
) -> Path:
    """train_ad 入口：准备 backbone 并开启 offline timm。"""
    return seed_timm_backbone_cache(backbone, weights_path, try_download=try_download)


def load_patchcore_backbone_weights(patchcore_model: Any, backbone: str) -> None:
    """Patchcore(pre_trained=False) 后从本地 .pth 加载，避免 timm 1.x 访问 HuggingFace。"""
    import torch

    _enable_offline_timm()
    cache_path = timm_cache_path(backbone)
    if not cache_path.exists():
        msg = f"Backbone weights missing: {cache_path}"
        raise FileNotFoundError(msg)

    state = torch.load(cache_path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    inner = patchcore_model.model.feature_extractor.feature_extractor
    result = inner.load_state_dict(state, strict=False)
    if result.missing_keys:
        logger.debug("Backbone missing_keys (expected for layer4/fc): %s", result.missing_keys[:3])
    logger.info("Loaded PatchCore backbone from %s", cache_path)
