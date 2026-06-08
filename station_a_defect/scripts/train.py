#!/usr/bin/env python3
"""训练 YOLO 缺陷检测器（工位 A）。

干什么：
  · 全量训练：AutoDL / Kaggle 上跑（见 docs/training/STATION_A_NEU_DET_KAGGLE.md）
  · L1.2 增量 fine-tune：在已有 best.pt 上续训；v2 用 config finetune.*（低 lr、关 mosaic、freeze backbone）
  · T1-2 yolo11n A/B：--finetune --from-pretrained 从 COCO 预训练 yolo11n.pt 起训（勿用 8n best.pt）
  · 本机 smoke：--epochs 3 验证脚本与数据无误

通俗类比：
  全量训练像从零教新人认六种缺陷；
  fine-tune 像老质检员加训——在已有经验上微调，专门减少「误报重复框」类错题。

大概逻辑：
  1. 读 config.yaml（数据路径、超参、architecture）
  2. --finetune / --weights 指定起点权重，否则从 yolov8n.pt 预训练
  3. model.train() → val → 复制 best.pt 到 checkpoints/station_a/
  4. 保存 train_metrics.json

产出：checkpoints/station_a/best.pt、results/station_a/train_metrics.json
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
    p.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Fine-tune from checkpoint (e.g. checkpoints/station_a/best.pt)",
    )
    p.add_argument(
        "--finetune",
        action="store_true",
        help="L1.2: fine-tune from checkpoints/station_a/best.pt with finetune.* hyperparams",
    )
    p.add_argument(
        "--from-pretrained",
        action="store_true",
        help="T1-2 A/B: fine-tune from config architecture COCO weights (e.g. yolo11n.pt), not best.pt",
    )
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

    train_cfg = cfg["training"]
    finetune_cfg = train_cfg.get("finetune", {})
    use_finetune = args.finetune or args.weights is not None

    if args.finetune and args.weights is None:
        if args.from_pretrained:
            arch = cfg["model"]["architecture"]
            pretrained = arch if str(arch).endswith(".pt") else f"{arch}.pt"
            args.weights = Path(pretrained)
            model = YOLO(pretrained)
            logger.info("Fine-tune from COCO pretrained %s (architecture=%s)", pretrained, arch)
        else:
            args.weights = ROOT / "checkpoints" / "station_a" / "best.pt"
            if not args.weights.exists():
                logger.error("Fine-tune weights not found: %s", args.weights)
                return 1
            model = YOLO(str(args.weights))
            logger.info("Fine-tune from %s", args.weights)
    elif use_finetune and args.weights is not None:
        if not args.weights.exists() and not str(args.weights).endswith(".pt"):
            logger.error("Fine-tune weights not found: %s", args.weights)
            return 1
        model = YOLO(str(args.weights))
        logger.info("Fine-tune from %s", args.weights)
    else:
        model_name = cfg["model"]["architecture"]
        if cfg["model"].get("pretrained", True):
            model_name = f"{model_name}.pt"
        model = YOLO(model_name)

    if use_finetune:
        epochs = args.epochs or finetune_cfg.get("epochs", 50)
        lr0 = finetune_cfg.get("learning_rate", 0.001)
        run_name = args.name or finetune_cfg.get("name", "neu_det_finetune")
        mosaic = finetune_cfg.get("mosaic", train_cfg.get("mosaic", 1.0))
        mixup = finetune_cfg.get("mixup", train_cfg.get("mixup", 0.0))
        patience = finetune_cfg.get("patience", train_cfg.get("patience", 20))
        cos_lr = finetune_cfg.get("cos_lr", train_cfg.get("cos_lr", True))
        freeze = finetune_cfg.get("freeze")
        close_mosaic = finetune_cfg.get("close_mosaic")
        amp = finetune_cfg.get("amp", False)
        workers = finetune_cfg.get("workers", train_cfg.get("workers", 4))
        cache = finetune_cfg.get("cache", False)
    else:
        epochs = args.epochs or train_cfg["epochs"]
        lr0 = train_cfg["learning_rate"]
        run_name = args.name or train_cfg.get("name", "run")
        mosaic = train_cfg.get("mosaic", 1.0)
        mixup = train_cfg.get("mixup", 0.0)
        patience = train_cfg.get("patience", 20)
        cos_lr = train_cfg.get("cos_lr", True)
        freeze = None
        close_mosaic = None
        amp = train_cfg.get("amp", True)
        workers = train_cfg.get("workers", 4)
        cache = train_cfg.get("cache", False)

    if use_finetune:
        batch = args.batch_size or finetune_cfg.get("batch_size") or train_cfg["batch_size"]
    else:
        batch = args.batch_size or train_cfg["batch_size"]
    device = args.device or str(train_cfg.get("device", 0))

    if args.ddp:
        os.environ.setdefault("RANK", "-1")
        logger.info("DDP mode — use torchrun with nproc_per_node=N")

    train_kwargs = dict(
        data=data_yaml,
        epochs=epochs,
        batch=batch,
        imgsz=cfg["model"]["imgsz"],
        lr0=lr0,
        patience=patience,
        device=device,
        workers=workers,
        seed=train_cfg.get("seed", 42),
        mosaic=mosaic,
        mixup=mixup,
        cos_lr=cos_lr,
        amp=amp,
        cache=cache,
        project=str(ROOT / train_cfg.get("project", "results/station_a")),
        name=run_name,
        exist_ok=True,
        verbose=True,
    )
    if freeze is not None:
        train_kwargs["freeze"] = freeze
    if close_mosaic is not None:
        train_kwargs["close_mosaic"] = close_mosaic

    if args.resume:
        train_kwargs["resume"] = args.resume

    logger.info("Starting training (amp=%s, workers=%s): %s", amp, workers, train_kwargs)
    results = model.train(**train_kwargs)

    metrics_payload = {
        "model": cfg["model"]["architecture"],
        "mode": "finetune" if use_finetune else "full",
        "weights": str(args.weights) if use_finetune and args.weights else None,
        "epochs": epochs,
        "batch_size": batch,
        "lr0": lr0,
        "mosaic": mosaic,
        "mixup": mixup,
        "freeze": freeze,
        "data_yaml": data_yaml,
        "run_dir": str(getattr(results, "save_dir", train_kwargs["project"])),
    }

    val_metrics = model.val(data=data_yaml, conf=cfg["evaluation"]["conf_threshold"])
    if hasattr(val_metrics, "results_dict"):
        metrics_payload["val"] = dict(val_metrics.results_dict)
    elif hasattr(val_metrics, "box"):
        metrics_payload["val"] = {
            "map50": float(getattr(val_metrics.box, "map50", 0)),
            "map": float(getattr(val_metrics.box, "map", 0)),
        }

    best = Path(train_kwargs["project"]) / run_name / "weights" / "best.pt"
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
