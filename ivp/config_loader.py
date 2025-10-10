"""YAML configuration loader with path resolution."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from ivp.paths import get_project_root, resolve_data_path


def load_yaml(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path).resolve()
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    _resolve_paths(cfg, get_project_root())
    return cfg


def _resolve_paths(node: Any, base: Path) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            if key.endswith("_dir") or key.endswith("_path") or key in (
                "root",
                "data_yaml",
                "weights",
                "source",
            ):
                if isinstance(value, str) and not os.path.isabs(value):
                    node[key] = str(resolve_data_path(value, base))
            else:
                _resolve_paths(value, base)
    elif isinstance(node, list):
        for item in node:
            _resolve_paths(item, base)


def merge_cli_overrides(cfg: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    out = dict(cfg)
    for key, value in overrides.items():
        if value is None:
            continue
        parts = key.split(".")
        target = out
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        target[parts[-1]] = value
    return out


def env_override_data_root(cfg: dict[str, Any], env_key: str = "DATA_ROOT") -> dict[str, Any]:
    root = os.environ.get(env_key)
    if not root:
        return cfg
    if "data" in cfg and isinstance(cfg["data"], dict):
        cfg = dict(cfg)
        cfg["data"] = dict(cfg["data"])
        cfg["data"]["root_dir"] = root
    return cfg
