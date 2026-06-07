#!/usr/bin/env python3
"""难例分析：在 test 集上统计漏检(FN)与过杀(FP)，并导出 Top-K 可视化。

干什么（L0 基线验收 + L1.1 去重）：
  用**固定**的产线阈值（config.yaml 默认 conf=0.25, iou=0.45）跑一遍模型，
  逐张对比「标准答案」(标注框) 与「模型答卷」(预测框)，数清漏检和误报；
  默认开启同类 IoU 去重，可用 --no-dedupe 对比 L0 基线。

通俗类比：
  像老师按统一评分标准批改期末试卷——
  · 漏检 FN：有缺陷但模型没框出来（该扣的分没扣到）
  · 过杀 FP：模型多框了（标了卷上没有的错，含重复框）
  最后按「错题最多」排出 Top 20 份卷子，画成图方便人工复盘。

大概逻辑：
  1. 读 test 集每张图 + YOLO 标注真值(GT)
  2. 模型推理得到预测框
  3. ivp.cave.postprocess 同类 IoU 去重（保留最高 conf）
  4. 同类且 IoU≥0.5 算「答对」；剩余 GT→漏检，剩余预测→过杀
  5. 汇总 total_fn / total_fp，难例排序，保存 JSON + 可视化

产出：results/station_a/hard_cases.json、hard_cases/*.jpg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.cave.postprocess import box_iou, maybe_dedupe_same_class, parse_postprocess_cfg
from ivp.config_loader import env_override_data_root, load_yaml
from ivp.logging_utils import setup_logger
from ivp.metrics_io import load_metrics, save_metrics

logger = setup_logger("hard_cases")


def yolo_label_to_xyxy(line: str, img_w: int, img_h: int) -> tuple[int, float, np.ndarray]:
    parts = line.strip().split()
    cls_id = int(parts[0])
    xc, yc, bw, bh = map(float, parts[1:5])
    x1 = (xc - bw / 2) * img_w
    y1 = (yc - bh / 2) * img_h
    x2 = (xc + bw / 2) * img_w
    y2 = (yc + bh / 2) * img_h
    return cls_id, float(parts[5]) if len(parts) > 5 else 1.0, np.array([x1, y1, x2, y2], dtype=np.float32)


def load_gt(label_path: Path, img_w: int, img_h: int) -> list[dict]:
    if not label_path.exists():
        return []
    gts = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        cls_id, _, box = yolo_label_to_xyxy(line, img_w, img_h)
        gts.append({"cls": cls_id, "box": box})
    return gts


def match_boxes(
    gts: list[dict],
    preds: list[dict],
    iou_thresh: float,
) -> tuple[list[int], list[int], list[int], list[int]]:
    """Return (matched_gt_idx, matched_pred_idx, fn_gt_idx, fp_pred_idx)."""
    matched_gt: list[int] = []
    matched_pred: list[int] = []
    used_pred: set[int] = set()

    for gi, gt in enumerate(gts):
        best_pi, best_iou = -1, 0.0
        for pi, pred in enumerate(preds):
            if pi in used_pred or pred["cls"] != gt["cls"]:
                continue
            iou = box_iou(gt["box"], pred["box"])
            if iou > best_iou:
                best_iou, best_pi = iou, pi
        if best_pi >= 0 and best_iou >= iou_thresh:
            matched_gt.append(gi)
            matched_pred.append(best_pi)
            used_pred.add(best_pi)

    fn_gt = [i for i in range(len(gts)) if i not in matched_gt]
    fp_pred = [i for i in range(len(preds)) if i not in used_pred]
    return matched_gt, matched_pred, fn_gt, fp_pred


def pick_best_thresholds(sweep_path: Path, fallback_conf: float, fallback_iou: float) -> tuple[float, float]:
    if not sweep_path.exists():
        return fallback_conf, fallback_iou
    data = load_metrics("station_a", "threshold_sweep")
    grid = data.get("grid", [])
    if not grid:
        return fallback_conf, fallback_iou
    best = max(grid, key=lambda r: r.get("map50", 0))
    return float(best["conf"]), float(best["iou"])


def draw_case(
    img: np.ndarray,
    gts: list[dict],
    preds: list[dict],
    fn_gt: list[int],
    fp_pred: list[int],
    class_names: list[str],
) -> np.ndarray:
    out = img.copy()
    for i, gt in enumerate(gts):
        x1, y1, x2, y2 = gt["box"].astype(int)
        color = (0, 140, 255) if i in fn_gt else (0, 200, 0)
        label = f"GT-{class_names[gt['cls']]}"
        if i in fn_gt:
            label += " MISS"
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, label, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    for i, pred in enumerate(preds):
        x1, y1, x2, y2 = pred["box"].astype(int)
        color = (0, 0, 255) if i in fp_pred else (255, 120, 0)
        label = f"P-{class_names[pred['cls']]} {pred['conf']:.2f}"
        if i in fp_pred:
            label += " FP"
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, label, (x1, min(out.shape[0] - 5, y2 + 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description="Analyze missed defects and false alarms on test set.")
    p.add_argument("--config", type=Path, default=ROOT / "station_a_defect" / "config.yaml")
    p.add_argument("--weights", type=Path, default=ROOT / "checkpoints" / "station_a" / "best.pt")
    p.add_argument("--split", choices=["test", "val"], default="test")
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--match-iou", type=float, default=0.5, help="IoU to count a detection as matched")
    p.add_argument("--conf", type=float, default=None)
    p.add_argument("--iou", type=float, default=None)
    p.add_argument(
        "--use-sweep-best",
        action="store_true",
        help="Use best mAP50 from threshold_sweep.json instead of config.yaml defaults",
    )
    p.add_argument(
        "--no-dedupe",
        action="store_true",
        help="Skip same-class IoU dedup (compare L0 baseline)",
    )
    p.add_argument(
        "--dedupe-iou",
        type=float,
        default=None,
        help="Same-class dedup IoU threshold (default: config evaluation.postprocess.dedupe_iou)",
    )
    args = p.parse_args()

    cfg = env_override_data_root(load_yaml(args.config))
    ev = cfg["evaluation"]
    conf = float(ev["conf_threshold"])
    iou_nms = float(ev["iou_threshold"])
    if args.use_sweep_best:
        conf, iou_nms = pick_best_thresholds(
            ROOT / "results" / "station_a" / "threshold_sweep.json",
            conf,
            iou_nms,
        )
    if args.conf is not None:
        conf = args.conf
    if args.iou is not None:
        iou_nms = args.iou

    dedupe_enabled, dedupe_iou = parse_postprocess_cfg(ev)
    dedupe_enabled = dedupe_enabled and not args.no_dedupe
    if args.dedupe_iou is not None:
        dedupe_iou = args.dedupe_iou

    data_yaml = Path(cfg["data"]["data_yaml"])
    with open(data_yaml, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)
    data_root = Path(data_cfg["path"])
    split_dir = data_root / data_cfg[args.split]
    label_dir = data_root / "labels" / args.split
    class_names = cfg["data"]["class_names"]

    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    images = sorted(split_dir.glob("*.jpg"))
    if not images:
        logger.error("No images in %s", split_dir)
        return 1

    logger.info(
        "Analyzing %d images (%s), conf=%.2f iou_nms=%.2f dedupe=%s (iou=%.2f)",
        len(images),
        args.split,
        conf,
        iou_nms,
        dedupe_enabled,
        dedupe_iou if dedupe_enabled else 0.0,
    )

    cases: list[dict] = []
    total_fn = total_fp = total_gt = total_pred = 0
    total_pred_raw = total_dedupe_removed = 0

    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        gts = load_gt(label_dir / f"{img_path.stem}.txt", w, h)

        result = model.predict(source=str(img_path), conf=conf, iou=iou_nms, verbose=False)[0]
        preds = []
        if result.boxes is not None:
            for box in result.boxes:
                xyxy = box.xyxy.cpu().numpy().reshape(4)
                preds.append(
                    {
                        "cls": int(box.cls.item()),
                        "conf": float(box.conf.item()),
                        "box": xyxy.astype(np.float32),
                    }
                )

        raw_pred_count = len(preds)
        total_pred_raw += raw_pred_count
        preds, removed = maybe_dedupe_same_class(
            preds, enabled=dedupe_enabled, dedupe_iou=dedupe_iou
        )
        total_dedupe_removed += removed

        _, _, fn_gt, fp_pred = match_boxes(gts, preds, args.match_iou)
        fn_count, fp_count = len(fn_gt), len(fp_pred)
        total_fn += fn_count
        total_fp += fp_count
        total_gt += len(gts)
        total_pred += len(preds)

        if fn_count == 0 and fp_count == 0:
            continue

        cases.append(
            {
                "image": img_path.name,
                "fn": fn_count,
                "fp": fp_count,
                "score": fn_count + fp_count,
                "gt_classes": [class_names[g["cls"]] for g in gts],
                "missed_classes": [class_names[gts[i]["cls"]] for i in fn_gt],
                "false_classes": [class_names[preds[i]["cls"]] for i in fp_pred],
                "_img": img,
                "_gts": gts,
                "_preds": preds,
                "_fn_gt": fn_gt,
                "_fp_pred": fp_pred,
            }
        )

    cases.sort(key=lambda c: (c["score"], c["fn"], c["fp"]), reverse=True)
    top_cases = cases[: args.top_k]

    out_dir = ROOT / "results" / "station_a" / "hard_cases"
    out_dir.mkdir(parents=True, exist_ok=True)

    export_cases = []
    for rank, case in enumerate(top_cases, start=1):
        vis = draw_case(
            case["_img"],
            case["_gts"],
            case["_preds"],
            case["_fn_gt"],
            case["_fp_pred"],
            class_names,
        )
        out_name = f"{rank:02d}_{case['image']}"
        cv2.imwrite(str(out_dir / out_name), vis)
        export_cases.append(
            {
                "rank": rank,
                "image": case["image"],
                "fn": case["fn"],
                "fp": case["fp"],
                "score": case["score"],
                "missed_classes": case["missed_classes"],
                "false_classes": case["false_classes"],
                "visualization": str((out_dir / out_name).relative_to(ROOT)).replace("\\", "/"),
            }
        )
        logger.info(
            "#%02d %s — 漏检=%d %s 过杀=%d %s",
            rank,
            case["image"],
            case["fn"],
            case["missed_classes"],
            case["fp"],
            case["false_classes"],
        )

    summary = {
        "split": args.split,
        "num_images": len(images),
        "images_with_errors": len(cases),
        "conf": conf,
        "iou_nms": iou_nms,
        "match_iou": args.match_iou,
        "postprocess": {
            "dedupe_enabled": dedupe_enabled,
            "dedupe_iou": dedupe_iou if dedupe_enabled else None,
            "total_pred_before_dedupe": total_pred_raw,
            "total_dedupe_removed": total_dedupe_removed,
        },
        "total_gt_boxes": total_gt,
        "total_pred_boxes": total_pred,
        "total_fn": total_fn,
        "total_fp": total_fp,
        "top_k": args.top_k,
        "cases": export_cases,
    }
    metrics_path = save_metrics("station_a", "hard_cases", summary)
    logger.info(
        "Summary: GT=%d Pred=%d (raw=%d dedupe_removed=%d) FN=%d FP=%d | saved %d visuals -> %s",
        total_gt,
        total_pred,
        total_pred_raw,
        total_dedupe_removed,
        total_fn,
        total_fp,
        len(export_cases),
        out_dir,
    )
    logger.info("Metrics: %s", metrics_path)
    return 0 if export_cases else 1


if __name__ == "__main__":
    raise SystemExit(main())
