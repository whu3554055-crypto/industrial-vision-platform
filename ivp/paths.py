"""Project path conventions."""

from __future__ import annotations

import os
from pathlib import Path


def get_project_root() -> Path:
    env = os.environ.get("IVP_ROOT")
    if env:
        return Path(env).resolve()
    # platform/ -> project root
    return Path(__file__).resolve().parent.parent


def resolve_data_path(relative: str, base: Path | None = None) -> Path:
    root = base or get_project_root()
    p = Path(relative)
    if p.is_absolute():
        return p
    return (root / p).resolve()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def checkpoints_dir(station: str) -> Path:
    root = get_project_root()
    d = root / "checkpoints" / station
    return ensure_dir(d)


def results_dir(station: str) -> Path:
    root = get_project_root()
    env = os.environ.get("RUNS_DIR")
    if env:
        d = Path(env) / station
    else:
        d = root / "results" / station
    return ensure_dir(d)
