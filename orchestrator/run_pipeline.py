#!/usr/bin/env python3
"""Multi-station pipeline orchestrator (sequential demo)."""

from __future__ import annotations

import importlib.util
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.config_loader import load_yaml
from ivp.logging_utils import setup_logger

logger = setup_logger("orchestrator")


@dataclass
class StationResult:
    station: str
    ok: bool
    message: str


def _run_script(rel_path: str) -> StationResult:
    script = ROOT / rel_path
    station = script.parts[0]
    spec = importlib.util.spec_from_file_location(station, script)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
        code = mod.main()
        return StationResult(station, code == 0, f"exit={code}")
    except Exception as e:
        return StationResult(station, False, str(e))


def main() -> int:
    cfg = load_yaml(ROOT / "config.yaml")
    enabled = cfg["orchestrator"]["enabled_stations"]
    workers = cfg["orchestrator"].get("max_workers", 4)

    verify_scripts = {
        "station_a_defect": "station_a_defect/scripts/verify_dataset.py",
        "station_b_measure": "station_b_measure/scripts/verify_calibration.py",
        "station_c_locate": "station_c_locate/scripts/verify_locate.py",
        "station_d_ocr": "station_d_ocr/scripts/generate_synthetic_labels.py",
        "station_e_3d": "station_e_3d/scripts/prepare_depth_sample.py",
    }

    jobs = [verify_scripts[s] for s in enabled if s in verify_scripts]
    results: list[StationResult] = []

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_run_script, j): j for j in jobs}
        for fut in as_completed(futs):
            results.append(fut.result())

    for r in sorted(results, key=lambda x: x.station):
        logger.info("[%s] %s — %s", "OK" if r.ok else "FAIL", r.station, r.message)

    failed = sum(1 for r in results if not r.ok)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
