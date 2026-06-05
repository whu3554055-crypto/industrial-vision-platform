#!/usr/bin/env python3
"""Demo: simulated camera feed -> multi-thread inference queue."""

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
from ivp.pipeline_queue import simulate_capture

logger = setup_logger("pipeline_queue")


def main() -> int:
    p = argparse.ArgumentParser(description="Multi-thread capture+inference queue demo.")
    p.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    p.add_argument(
        "--images",
        type=Path,
        default=ROOT / "data" / "processed" / "neu_det" / "images" / "test",
    )
    p.add_argument("--limit", type=int, default=20, help="Max images to feed")
    p.add_argument("--fps", type=float, default=5.0, help="Simulated capture rate")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--backend", choices=["pt", "onnx", "openvino"], default=None)
    args = p.parse_args()

    cfg = load_yaml(args.config)
    deploy = cfg.get("deploy", {})
    backend_name = args.backend or deploy.get("backend", "onnx")
    workers = args.workers or deploy.get("inference_workers", 2)
    queue_size = deploy.get("queue_size", 32)

    images = sorted(args.images.glob("*.jpg"))[: args.limit]
    if not images:
        logger.error("No images in %s", args.images)
        return 1

    model_path = Path(deploy["model_path"]) if deploy.get("model_path") else None
    conf = deploy.get("conf", 0.25)
    iou = deploy.get("iou", 0.45)

    def _factory():
        return create_backend(backend_name, model_path=model_path, conf=conf, iou=iou)

    try:
        _factory()
    except FileNotFoundError as e:
        logger.error("%s", e)
        return 1

    from ivp.pipeline_queue import PipelineQueue

    pipeline = PipelineQueue(_factory, num_workers=workers, queue_size=queue_size)
    logger.info(
        "Simulating %d frames @ %.1f fps | backend=%s workers=%d queue=%d",
        len(images),
        args.fps,
        backend_name,
        workers,
        queue_size,
    )

    report = simulate_capture(pipeline, images, fps=args.fps)
    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "backend": backend_name,
        "workers": workers,
        "queue_size": queue_size,
        "simulated_fps": args.fps,
        **{k: v for k, v in report.items() if k != "results"},
        "sample_results": [
            {
                "image": Path(r.image_path).name,
                "verdict": r.verdict,
                "detections": len(r.detections),
                "latency_ms": r.latency_ms,
            }
            for r in report["results"][:5]
        ],
    }
    out = ROOT / "results" / "deploy" / "pipeline_queue.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    save_metrics("deploy", "pipeline_queue", summary)

    logger.info(
        "Done: %d/%d frames | throughput %.2f fps | mean infer %.1f ms | dropped %d",
        report["completed"],
        report["frames"],
        report["throughput_fps"],
        report["latency_mean_ms"],
        report["stats"]["dropped"],
    )
    logger.info("Metrics: %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
