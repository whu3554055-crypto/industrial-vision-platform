#!/usr/bin/env python3
"""将 data.yaml 的 path 同步为当前环境可解析的目录（魔搭/Linux 必跑）。

干什么：
  本机 prepare 会把 Windows 绝对路径写入 data.yaml；上传到魔搭后 Ultralytics
  仍读该 path 会找不到图。本脚本按 DATA_ROOT 或仓库默认路径重写 path。

通俗类比：
  像把快递单上的「本市地址」改成「当前城市地址」，包裹才能送到。

大概逻辑：
  1. 读 station_a_defect/config.yaml 定位 data.yaml
  2. path ← DATA_ROOT 或 IVP_ROOT/data/processed/neu_det
  3. 写回 data.yaml

产出：更新后的 data/processed/neu_det/data.yaml
调用方：bootstrap_modelscope_t1.sh、run_t1_finetune_ab.py、pack 前可选
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.config_loader import env_override_data_root, load_yaml
from ivp.logging_utils import setup_logger

logger = setup_logger("sync_data_yaml")


def resolve_data_root(cfg: dict) -> Path:
    env_root = os.environ.get("DATA_ROOT")
    if env_root:
        return Path(env_root).resolve()
    ivp_root = os.environ.get("IVP_ROOT")
    if ivp_root:
        return (Path(ivp_root) / "data" / "processed" / "neu_det").resolve()
    return Path(cfg["data"]["root_dir"]).resolve()


def sync_path(data_yaml: Path, data_root: Path) -> str:
    meta = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    old = meta.get("path")
    new = str(data_root)
    meta["path"] = new
    data_yaml.write_text(
        yaml.dump(meta, allow_unicode=True, default_flow_style=False),
        encoding="utf-8",
    )
    logger.info("data.yaml path: %s -> %s", old, new)
    return new


def main() -> int:
    p = argparse.ArgumentParser(description="Sync neu_det data.yaml path for current machine.")
    p.add_argument("--config", type=Path, default=ROOT / "station_a_defect" / "config.yaml")
    p.add_argument("--portable-dot", action="store_true", help="Set path to '.' (for zip upload packs)")
    args = p.parse_args()

    cfg = env_override_data_root(load_yaml(args.config))
    data_yaml = Path(cfg["data"]["data_yaml"])
    if not data_yaml.exists():
        logger.error("Missing %s", data_yaml)
        return 1

    if args.portable_dot:
        sync_path(data_yaml, Path("."))
    else:
        data_root = resolve_data_root(cfg)
        if not (data_root / "images" / "train").exists():
            logger.error("images/train missing under %s", data_root)
            return 1
        sync_path(data_yaml, data_root)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
