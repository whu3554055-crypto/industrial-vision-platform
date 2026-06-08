#!/usr/bin/env python3
"""难例分析：在 test 集上统计漏检(FN)与过杀(FP)，并导出 Top-K 可视化。

干什么（L0 基线验收 + L1.1 去重 + T0-2 per-class conf）：
  用**固定**的产线阈值（config.yaml 默认 conf=0.25, iou=0.45）跑一遍模型，
  逐张对比「标准答案」(标注框) 与「模型答卷」(预测框)，数清漏检和误报；
  默认开启同类 IoU 去重，可用 --no-dedupe 对比 L0 基线；
  --use-per-class-conf 按类阈值过滤（config 优先，其次 per_class_conf.json）；
  --compare 一次跑基线 + per-class，分别写 hard_cases_baseline/per_class.json。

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

产出：
  · 单次：results/station_a/hard_cases_{baseline|per_class}.json + 同名目录下图
  · --compare：上述两份 + hard_cases_compare.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.cave.postprocess import (
    box_iou,
    filter_by_per_class_conf,
    load_per_class_thresholds,
    maybe_dedupe_same_class,
    parse_per_class_conf_cfg,
    parse_postprocess_cfg,
)
from ivp.config_loader import env_override_data_root, load_yaml
from ivp.logging_utils import setup_logger
from ivp.metrics_io import load_metrics, save_metrics

logger = setup_logger("hard_cases")

OUTPUT_BASELINE = "hard_cases_baseline"
OUTPUT_PER_CLASS = "hard_cases_per_class"
OUTPUT_COMPARE = "hard_cases_compare"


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


def resolve_per_class_thresholds(
    class_names: list[str],
    ev: dict[str, Any],
    global_conf: float,
) -> tuple[dict[int, float] | None, str | None]:
    """per-class 阈值：config（enabled+thresholds）优先，其次 per_class_conf.json。"""
    pcc = parse_per_class_conf_cfg(ev)

    if pcc["enabled"] and pcc["thresholds"]:
        by_id = load_per_class_thresholds(
            class_names, eval_cfg=ev, default_conf=global_conf
        )
        if by_id:
            return by_id, "config.yaml"

    try:
        metrics = load_metrics("station_a", "per_class_conf")
        by_id = load_per_class_thresholds(
            class_names, metrics=metrics, default_conf=global_conf
        )
        if by_id:
            return by_id, "per_class_conf.json"
    except FileNotFoundError:
        pass

    if pcc["thresholds"]:
        by_id = load_per_class_thresholds(
            class_names, eval_cfg=ev, default_conf=global_conf
        )
        if by_id:
            return by_id, "config.yaml (thresholds only)"

    return None, None


def resolve_output_stem(
    *,
    use_per_class_conf: bool,
    output_name: str | None,
    legacy_hard_cases: bool,
) -> str:
    if output_name:
        return output_name
    if legacy_hard_cases:
        return "hard_cases"
    return OUTPUT_PER_CLASS if use_per_class_conf else OUTPUT_BASELINE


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


def run_analysis(
    *,
    cfg: dict[str, Any],
    ev: dict[str, Any],
    model,
    images: list[Path],
    label_dir: Path,
    class_names: list[str],
    split: str,
    top_k: int,
    match_iou: float,
    conf: float,
    iou_nms: float,
    dedupe_enabled: bool,
    dedupe_iou: float,
    use_per_class_conf: bool,
    output_stem: str,
    mode_label: str,
) -> tuple[dict[str, Any], Path, int]:
    """跑一轮难例分析，写入 results/station_a/{output_stem}.json。"""
    pcc_cfg = parse_per_class_conf_cfg(ev)
    per_class_thresholds: dict[int, float] | None = None
    threshold_source: str | None = None
    predict_conf = conf

    if use_per_class_conf:
        per_class_thresholds, threshold_source = resolve_per_class_thresholds(
            class_names, ev, conf
        )
        if per_class_thresholds is None:
            raise RuntimeError(
                "No per-class thresholds: set evaluation.per_class_conf in config "
                "or run eval_per_class_conf.py"
            )
        predict_conf = pcc_cfg["min_conf"]

    if per_class_thresholds:
        thresh_str = ", ".join(
            f"{class_names[i]}={per_class_thresholds[i]:.2f}"
            for i in sorted(per_class_thresholds)
        )
        logger.info(
            "[%s] %d images (%s), predict_conf=%.2f per_class=[%s] source=%s",
            mode_label,
            len(images),
            split,
            predict_conf,
            thresh_str,
            threshold_source,
        )
    else:
        logger.info(
            "[%s] %d images (%s), conf=%.2f iou_nms=%.2f dedupe=%s (iou=%.2f)",
            mode_label,
            len(images),
            split,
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

        result = model.predict(source=str(img_path), conf=predict_conf, iou=iou_nms, verbose=False)[0]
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
        if per_class_thresholds:
            preds = filter_by_per_class_conf(
                preds, per_class_thresholds, default_conf=conf
            )

        _, _, fn_gt, fp_pred = match_boxes(gts, preds, match_iou)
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
    top_cases = cases[:top_k]

    out_dir = ROOT / "results" / "station_a" / output_stem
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
            "[%s] #%02d %s — 漏检=%d 过杀=%d",
            mode_label,
            rank,
            case["image"],
            case["fn"],
            case["fp"],
        )

    per_class_summary = None
    if per_class_thresholds:
        per_class_summary = {
            class_names[i]: per_class_thresholds[i]
            for i in sorted(per_class_thresholds)
        }

    summary: dict[str, Any] = {
        "mode": mode_label,
        "split": split,
        "num_images": len(images),
        "images_with_errors": len(cases),
        "conf": conf,
        "predict_conf": predict_conf,
        "per_class_conf": per_class_summary,
        "threshold_source": threshold_source,
        "iou_nms": iou_nms,
        "match_iou": match_iou,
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
        "top_k": top_k,
        "cases": export_cases,
        "metrics_stem": output_stem,
        "visualizations_dir": str(out_dir.relative_to(ROOT)).replace("\\", "/"),
    }
    metrics_path = save_metrics("station_a", output_stem, summary)
    logger.info(
        "[%s] Summary: GT=%d Pred=%d FN=%d FP=%d | metrics=%s | visuals=%s",
        mode_label,
        total_gt,
        total_pred,
        total_fn,
        total_fp,
        metrics_path,
        out_dir,
    )
    exit_code = 0 if (export_cases or total_fn + total_fp == 0) else 1
    return summary, metrics_path, exit_code


def build_compare_report(
    baseline: dict[str, Any],
    per_class: dict[str, Any],
    *,
    ev: dict[str, Any],
    baseline_path: Path,
    per_class_path: Path,
) -> dict[str, Any]:
    pcc = parse_per_class_conf_cfg(ev)
    fn_cap = baseline["total_fn"] + pcc["max_fn_increase"]
    fp_baseline = baseline["total_fp"]
    fp_per = per_class["total_fp"]
    fn_per = per_class["total_fn"]
    fp_reduction = 1.0 - fp_per / max(1, fp_baseline)
    fp_target = int(fp_baseline * 0.6)  # ↓40%

    return {
        "baseline": {
            "metrics_file": str(baseline_path.relative_to(ROOT)).replace("\\", "/"),
            "total_fn": baseline["total_fn"],
            "total_fp": baseline["total_fp"],
            "mode": baseline.get("mode"),
        },
        "per_class": {
            "metrics_file": str(per_class_path.relative_to(ROOT)).replace("\\", "/"),
            "total_fn": fn_per,
            "total_fp": fp_per,
            "threshold_source": per_class.get("threshold_source"),
            "per_class_conf": per_class.get("per_class_conf"),
            "mode": per_class.get("mode"),
        },
        "delta": {
            "fn": fn_per - baseline["total_fn"],
            "fp": fp_per - baseline["total_fp"],
            "fp_reduction_vs_baseline": round(fp_reduction, 4),
        },
        "acceptance": {
            "fn_cap": fn_cap,
            "max_fn_increase": pcc["max_fn_increase"],
            "passed_fn": fn_per <= fn_cap,
            "fp_baseline": fp_baseline,
            "fp_target_40pct": fp_target,
            "passed_fp_40pct": fp_per <= fp_target,
            "passed_fp_any_improvement": fp_per < fp_baseline,
        },
    }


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
    p.add_argument(
        "--use-per-class-conf",
        action="store_true",
        help="Apply per-class conf (config.yaml first, else per_class_conf.json)",
    )
    p.add_argument(
        "--compare",
        action="store_true",
        help="Run baseline + per-class in one pass; write hard_cases_baseline/per_class/compare.json",
    )
    p.add_argument(
        "--output-name",
        type=str,
        default=None,
        help="Override metrics JSON stem (default: hard_cases_baseline or hard_cases_per_class)",
    )
    p.add_argument(
        "--legacy-hard-cases",
        action="store_true",
        help="Write hard_cases.json (old single-file name) instead of hard_cases_baseline/per_class",
    )
    args = p.parse_args()

    if args.compare and args.use_per_class_conf:
        logger.error("--compare already includes per-class; do not pass --use-per-class-conf")
        return 1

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

    common = dict(
        cfg=cfg,
        ev=ev,
        model=model,
        images=images,
        label_dir=label_dir,
        class_names=class_names,
        split=args.split,
        top_k=args.top_k,
        match_iou=args.match_iou,
        conf=conf,
        iou_nms=iou_nms,
        dedupe_enabled=dedupe_enabled,
        dedupe_iou=dedupe_iou,
    )

    if args.compare:
        baseline_summary, baseline_path, code_a = run_analysis(
            **common,
            use_per_class_conf=False,
            output_stem=OUTPUT_BASELINE,
            mode_label="baseline",
        )
        try:
            per_class_summary, per_class_path, code_b = run_analysis(
                **common,
                use_per_class_conf=True,
                output_stem=OUTPUT_PER_CLASS,
                mode_label="per_class",
            )
        except RuntimeError as exc:
            logger.error("%s", exc)
            return 1

        compare_payload = build_compare_report(
            baseline_summary,
            per_class_summary,
            ev=ev,
            baseline_path=baseline_path,
            per_class_path=per_class_path,
        )
        compare_path = save_metrics("station_a", OUTPUT_COMPARE, compare_payload)
        acc = compare_payload["acceptance"]
        delta = compare_payload["delta"]
        logger.info(
            "COMPARE: baseline FN=%d FP=%d | per_class FN=%d FP=%d | "
            "delta FN%+d FP%+d (FP↓%.1f%%) | fn_cap=%d passed_fn=%s passed_fp_40pct=%s",
            baseline_summary["total_fn"],
            baseline_summary["total_fp"],
            per_class_summary["total_fn"],
            per_class_summary["total_fp"],
            delta["fn"],
            delta["fp"],
            delta["fp_reduction_vs_baseline"] * 100,
            acc["fn_cap"],
            acc["passed_fn"],
            acc["passed_fp_40pct"],
        )
        logger.info("Compare report: %s", compare_path)
        return 0 if (code_a == 0 or code_b == 0) else 1

    output_stem = resolve_output_stem(
        use_per_class_conf=args.use_per_class_conf,
        output_name=args.output_name,
        legacy_hard_cases=args.legacy_hard_cases,
    )
    mode_label = "per_class" if args.use_per_class_conf else "baseline"
    try:
        _, metrics_path, exit_code = run_analysis(
            **common,
            use_per_class_conf=args.use_per_class_conf,
            output_stem=output_stem,
            mode_label=mode_label,
        )
    except RuntimeError as exc:
        logger.error("%s", exc)
        return 1

    logger.info("Metrics: %s", metrics_path)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
