"""Read/write JSON metrics for training reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ivp.paths import ensure_dir, results_dir


def save_metrics(station: str, name: str, payload: dict[str, Any]) -> Path:
    out_dir = results_dir(station)
    path = out_dir / f"{name}.json"
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return path


def load_metrics(station: str, name: str) -> dict[str, Any]:
    path = results_dir(station) / f"{name}.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
