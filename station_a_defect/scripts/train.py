#!/usr/bin/env python3
"""
Train YOLO defect detector.

Full training: run on AutoDL/Kaggle (see OPERATIONS_GUIDE.md).
Local smoke: --epochs 3
DDP: torchrun --nproc_per_node=2 scripts/train.py --config config.yaml --ddp
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.config_loader import env_override_data_root, load_yaml
from ivp.logging_utils import setup_logger
from ivp.metrics_io import save_metrics

logger = setup_logger("train_yolo")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT / "station_a_defect" / "config.yaml")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--name", type=str, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--ddp", action="store_true", help="Enable ultralytics multi-GPU DDP")
    p.add_argument("--resume", type=str, default=None, help="Resume from checkpoint path")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = env_override_data_root(load_yaml(args.config))

    try:
        from ultralytics import YOLO
    except ImportError:
        logger.error("ultralytics not installed")
        return 1

    data_yaml = cfg["data"]["data_yaml"]
    if not Path(data_yaml).exists():
        logger.error("Missing %s — run prepare_neu_det.py first", data_yaml)
        return 1

    model_name = cfg["model"]["architecture"]
    if cfg["model"].get("pretrained", True):
        model_name = f"{model_name}.pt"

    model = YOLO(model_name)

    train_cfg = cfg["training"]
    epochs = args.epochs or train_cfg["epochs"]
    batch = args.batch_size or train_cfg["batch_size"]
    name = args.name or train_cfg.get("name", "run")
    device = args.device or str(train_cfg.get("device", 0))

    if args.ddp:
        os.environ.setdefault("RANK", "-1")
        logger.info("DDP mode — use torchrun with nproc_per_node=N")

    train_kwargs = dict(
        data=data_yaml,
        epochs=epochs,
        batch=batch,
        imgsz=cfg["model"]["imgsz"],
        lr0=train_cfg["learning_rate"],
        patience=train_cfg.get("patience", 20),
        device=device,
        workers=train_cfg.get("workers", 4),
        seed=train_cfg.get("seed", 42),
        mosaic=train_cfg.get("mosaic", 1.0),
        mixup=train_cfg.get("mixup", 0.0),
        cos_lr=train_cfg.get("cos_lr", True),
        amp=train_cfg.get("amp", True),
        project=str(ROOT / train_cfg.get("project", "results/station_a")),
        name=name,
        exist_ok=True,
        verbose=True,
    )

    if args.resume:
        train_kwargs["resume"] = args.resume

    logger.info("Starting training: %s", train_kwargs)
    results = model.train(**train_kwargs)

    metrics_payload = {
        "model": cfg["model"]["architecture"],
        "epochs": epochs,
        "batch_size": batch,
        "data_yaml": data_yaml,
        "run_dir": str(getattr(results, "save_dir", train_kwargs["project"])),
    }

    # validation metrics
    val_metrics = model.val(data=data_yaml, conf=cfg["evaluation"]["conf_threshold"])
    if hasattr(val_metrics, "results_dict"):
        metrics_payload["val"] = dict(val_metrics.results_dict)
    elif hasattr(val_metrics, "box"):
        metrics_payload["val"] = {
            "map50": float(getattr(val_metrics.box, "map50", 0)),
            "map": float(getattr(val_metrics.box, "map", 0)),
        }

    best = Path(train_kwargs["project"]) / name / "weights" / "best.pt"
    if best.exists():
        ckpt_dir = ROOT / "checkpoints" / "station_a"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        import shutil

        shutil.copy2(best, ckpt_dir / "best.pt")
        metrics_payload["best_weights"] = str(ckpt_dir / "best.pt")

    out = save_metrics("station_a", "train_metrics", metrics_payload)
    logger.info("Metrics saved: %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
