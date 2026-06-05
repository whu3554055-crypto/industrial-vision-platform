#!/usr/bin/env python3
"""Phase 5: multi-part capture queue + parallel A-station inference."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.config_loader import load_yaml
from ivp.inference_backend import create_backend
from ivp.logging_utils import setup_logger
from ivp.metrics_io import save_metrics
from ivp.pipeline_queue import PipelineQueue, simulate_capture

logger = setup_logger("queued_line")


def main() -> int:
    p = argparse.ArgumentParser(description="Queued multi-part line inspection (station A).")
    p.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "orchestrator" / "queued_line_manifest.yaml",
    )
    p.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    args = p.parse_args()

    manifest_path = args.manifest if args.manifest.is_absolute() else (ROOT / args.manifest).resolve()
    import yaml

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = yaml.safe_load(f)

    cfg = load_yaml(args.config)
    deploy = cfg.get("deploy", {})
    backend_name = deploy.get("backend", "onnx")
    workers = manifest.get("inference_workers", deploy.get("inference_workers", 2))
    queue_size = manifest.get("queue_size", deploy.get("queue_size", 32))
    fps = float(manifest.get("capture_fps", 10))

    model_path = Path(deploy["model_path"]) if deploy.get("model_path") else None
    conf = deploy.get("conf", 0.25)
    iou = deploy.get("iou", 0.45)

    def factory():
        return create_backend(backend_name, model_path=model_path, conf=conf, iou=iou)

    parts = []
    for item in manifest.get("parts", []):
        img = ROOT / item["image"]
        if not img.exists():
            logger.warning("Skip missing image: %s", img)
            continue
        parts.append({"image": str(img), "part_id": item["part_id"]})

    if not parts:
        logger.error("No valid parts in manifest")
        return 1

    try:
        factory()
    except FileNotFoundError as e:
        logger.error("%s", e)
        return 1

    pipeline = PipelineQueue(factory, num_workers=workers, queue_size=queue_size)
    logger.info(
        "Queued line: %d parts @ %.1f fps | workers=%d queue=%d backend=%s",
        len(parts),
        fps,
        workers,
        queue_size,
        backend_name,
    )

    report = simulate_capture(pipeline, [], fps=fps, parts=parts)
    ok_n = sum(1 for r in report["results"] if r.verdict == "OK")
    ng_n = sum(1 for r in report["results"] if r.verdict == "NG")

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "manifest": str(manifest_path.relative_to(ROOT)).replace("\\", "/"),
        "backend": backend_name,
        "capture_fps": fps,
        "workers": workers,
        "queue_size": queue_size,
        "parts_total": len(parts),
        "ok_count": ok_n,
        "ng_count": ng_n,
        "throughput_fps": report["throughput_fps"],
        "latency_mean_ms": report["latency_mean_ms"],
        "dropped": report["stats"]["dropped"],
        "parts": [
            {
                "part_id": r.part_id,
                "verdict": r.verdict,
                "detections": len(r.detections),
                "latency_ms": r.latency_ms,
                "image": Path(r.image_path).name,
            }
            for r in report["results"]
        ],
    }

    out = ROOT / "results" / "orchestrator" / "queued_line.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    save_metrics("orchestrator", "queued_line", summary)

    logger.info(
        "Done: OK=%d NG=%d throughput=%.2f fps dropped=%d -> %s",
        ok_n,
        ng_n,
        report["throughput_fps"],
        report["stats"]["dropped"],
        out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
