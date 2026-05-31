#!/usr/bin/env python3
"""Multi-station pipeline orchestrator — verify smoke and optional demo inference."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.config_loader import load_yaml
from ivp.logging_utils import setup_logger
from ivp.metrics_io import save_metrics

logger = setup_logger("orchestrator")


@dataclass
class JobSpec:
    station: str
    script: str
    args: list[str] = field(default_factory=list)
    phase: str = "verify"


@dataclass
class StationResult:
    station: str
    phase: str
    script: str
    ok: bool
    message: str


VERIFY_JOBS: list[JobSpec] = [
    JobSpec("station_a_defect", "station_a_defect/scripts/verify_dataset.py"),
    JobSpec("station_b_measure", "station_b_measure/scripts/verify_calibration.py"),
    JobSpec("station_c_locate", "station_c_locate/scripts/verify_locate.py"),
    JobSpec("station_d_ocr", "station_d_ocr/scripts/generate_synthetic_labels.py"),
    JobSpec("station_e_3d", "station_e_3d/scripts/prepare_depth_sample.py"),
]

DEMO_JOBS: list[JobSpec] = [
    JobSpec(
        "station_b_measure",
        "station_b_measure/scripts/generate_synthetic_calibration.py",
        ["--skip-render"],
        phase="demo",
    ),
    JobSpec(
        "station_b_measure",
        "station_b_measure/scripts/measure.py",
        ["--image", "data/raw/calibration_synth/synth_000.png"],
        phase="demo",
    ),
    JobSpec("station_d_ocr", "station_d_ocr/scripts/infer_ocr.py", phase="demo"),
    JobSpec("station_e_3d", "station_e_3d/scripts/measure_height.py", phase="demo"),
    JobSpec("station_c_locate", "station_c_locate/scripts/verify_hand_eye.py", phase="demo"),
    JobSpec("station_e_3d", "station_e_3d/scripts/track.py", phase="demo"),
]


def _run_script(job: JobSpec) -> StationResult:
    script = ROOT / job.script
    station = job.station
    argv_backup = sys.argv[:]
    try:
        sys.argv = [str(script), *job.args]
        spec = importlib.util.spec_from_file_location(f"{station}_{job.phase}", script)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        code = mod.main()
        return StationResult(station, job.phase, job.script, code == 0, f"exit={code}")
    except Exception as e:
        return StationResult(station, job.phase, job.script, False, str(e))
    finally:
        sys.argv = argv_backup


def _select_jobs(mode: str, enabled: list[str]) -> list[JobSpec]:
    jobs: list[JobSpec] = []
    if mode in {"verify", "all"}:
        jobs.extend(j for j in VERIFY_JOBS if j.station in enabled)
    if mode in {"demo", "all"}:
        jobs.extend(j for j in DEMO_JOBS if j.station in enabled)
    return jobs


def _summarize_by_station(results: list[StationResult]) -> dict[str, dict[str, bool]]:
    summary: dict[str, dict[str, bool]] = {}
    for r in results:
        summary.setdefault(r.station, {})[r.phase] = r.ok
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description="Run multi-station verify and/or demo jobs.")
    p.add_argument("--mode", choices=["verify", "demo", "all"], default=None)
    p.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    args = p.parse_args()

    cfg = load_yaml(args.config)
    orch = cfg.get("orchestrator", {})
    enabled = orch.get("enabled_stations", [])
    mode = args.mode or orch.get("mode", "verify")
    workers = orch.get("max_workers", 4)

    jobs = _select_jobs(mode, enabled)
    if not jobs:
        logger.error("No jobs for mode=%s enabled=%s", mode, enabled)
        return 1

    verify_jobs = [j for j in jobs if j.phase == "verify"]
    demo_jobs = [j for j in jobs if j.phase == "demo"]
    logger.info(
        "Orchestrator mode=%s verify=%d demo=%d workers=%d",
        mode,
        len(verify_jobs),
        len(demo_jobs),
        workers,
    )
    results: list[StationResult] = []

    if verify_jobs:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_run_script, job): job for job in verify_jobs}
            for fut in as_completed(futs):
                results.append(fut.result())

    for job in demo_jobs:
        results.append(_run_script(job))

    results.sort(key=lambda r: (r.station, r.phase, r.script))

    print("\n========== Orchestrator Summary ==========")
    for r in results:
        status = "OK" if r.ok else "FAIL"
        print(f"[{status}] {r.station} ({r.phase}) — {r.script} — {r.message}")
        logger.info("[%s] %s (%s) — %s — %s", status, r.station, r.phase, r.script, r.message)
    print("==========================================\n")

    station_summary = _summarize_by_station(results)
    failed = sum(1 for r in results if not r.ok)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "enabled_stations": enabled,
        "failed": failed,
        "passed": len(results) - failed,
        "station_summary": station_summary,
        "results": [asdict(r) for r in results],
    }
    out_path = save_metrics("orchestrator", "last_run", payload)
    logger.info("Wrote %s", out_path)

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
