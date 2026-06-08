#!/usr/bin/env python3
"""工位 A 单图/目录 YOLO 推理（与产线后处理一致）。

干什么：
  对图片或目录跑 YOLO 推理，默认读 station_a config 的 conf/iou 与后处理；
  enabled 时走 T0-2：predict(min_conf) → 去重 → 按类阈值过滤，并保存可视化。

通俗类比：
  像质检员按 SOP 看图——
  不是「所有缺陷同一灵敏度」，而是划痕、麻点等各有一套门槛；
  保存的标注图是过滤后的最终报警，不是 YOLO 原始输出。

大概逻辑：
  1. 读 config evaluation（含 postprocess / per_class_conf）
  2. resolve_station_a_inference 解析 predict_conf 与按类阈值
  3. YOLO predict → postprocess_detections
  4. 绘制过滤后框并写入 results/station_a/predict/infer/

产出：results/station_a/predict/infer/ 下标注图
调用方：本机验收、与 analyze_hard_cases 对照
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.cave.postprocess import postprocess_detections
from ivp.config_loader import load_yaml
from ivp.inference_backend import boxes_from_ultralytics, resolve_station_a_inference
from ivp.logging_utils import setup_logger

logger = setup_logger("infer_yolo")


def _save_annotated(image_path: Path, orig_img, detections: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    img = orig_img.copy()
    for det in detections:
        x1, y1, x2, y2 = (int(v) for v in det["xyxy"])
        label = f"{det['class']} {det['conf']:.2f}"
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(
            img,
            label,
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1,
        )
    out_path = out_dir / image_path.name
    cv2.imwrite(str(out_path), img)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT / "station_a_defect" / "config.yaml")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--conf", type=float, default=None, help="Override global conf (per-class default)")
    p.add_argument("--iou", type=float, default=None)
    p.add_argument("--no-per-class", action="store_true", help="Disable per-class conf even if enabled in config")
    args = p.parse_args()

    load_yaml(args.config)
    infer = resolve_station_a_inference(conf=args.conf, iou=args.iou)
    if args.no_per_class:
        infer["per_class_thresholds"] = None
        infer["predict_conf"] = infer["conf"]
        infer["threshold_source"] = None

    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    out_dir = ROOT / "results" / "station_a" / "predict" / "infer"

    if infer["per_class_thresholds"]:
        logger.info(
            "Per-class conf: predict_conf=%.2f source=%s",
            infer["predict_conf"],
            infer["threshold_source"],
        )
    else:
        logger.info(
            "Global conf=%.2f iou=%.2f dedupe=%s (iou=%.2f)",
            infer["conf"],
            infer["iou"],
            infer["dedupe_enabled"],
            infer["dedupe_iou"],
        )

    results = model.predict(
        source=str(args.source),
        conf=infer["predict_conf"],
        iou=infer["iou"],
        save=False,
        verbose=False,
    )

    total_raw = total_kept = 0
    for result in results:
        raw = boxes_from_ultralytics(result)
        kept, removed = postprocess_detections(
            raw,
            dedupe_enabled=infer["dedupe_enabled"],
            dedupe_iou=infer["dedupe_iou"],
            per_class_thresholds=infer["per_class_thresholds"],
            default_conf=infer["conf"],
        )
        total_raw += len(raw)
        total_kept += len(kept)
        image_path = Path(result.path)
        _save_annotated(image_path, result.orig_img, kept, out_dir)
        logger.info(
            "%s: raw=%d kept=%d dedupe_removed=%d",
            image_path.name,
            len(raw),
            len(kept),
            removed,
        )

    logger.info(
        "Predictions: %d batch(es), raw=%d kept=%d -> %s",
        len(results),
        total_raw,
        total_kept,
        out_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
