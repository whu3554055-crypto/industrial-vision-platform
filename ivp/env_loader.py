"""Load KEY=VALUE pairs from project .env into os.environ (no overwrite)."""

from __future__ import annotations

import os
import re
from pathlib import Path

_LINE_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+?)\s*$")


def load_dotenv(path: Path, override: bool = False) -> int:
    """Return number of variables set."""
    if not path.exists():
        return 0
    count = 0
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = _LINE_RE.match(line)
        if not m:
            continue
        key, value = m.group(1), m.group(2)
        if not override and os.environ.get(key):
            continue
        os.environ[key] = value
        count += 1
    return count
