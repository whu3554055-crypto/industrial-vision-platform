"""Structured logging helpers."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from ivp.paths import ensure_dir, get_project_root


def setup_logger(name: str, log_file: str | None = None, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(level)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    if log_file:
        log_path = Path(log_file)
        if not log_path.is_absolute():
            log_path = get_project_root() / log_path
        ensure_dir(log_path.parent)
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger
