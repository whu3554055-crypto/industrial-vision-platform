#!/usr/bin/env python3
"""Verify template matching pipeline."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
script = ROOT / "station_c_locate" / "scripts" / "locate_template.py"
spec = importlib.util.spec_from_file_location("locate_template", script)
mod = importlib.util.module_from_spec(spec)
sys.modules["locate_template"] = mod
spec.loader.exec_module(mod)
raise SystemExit(mod.main())
