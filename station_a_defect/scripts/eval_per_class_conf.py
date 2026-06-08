#!/usr/bin/env python3
"""T0-2：val 上按类搜 conf，FN≤cap 内最小化 FP（V2-Lite L1 后处理标定）。

干什么：
  在验证集上用低 conf 推理并去重，缓存全部候选框；
  对每一类独立坐标下降搜索 conf 阈值，在「总 FN ≤ 基线+max_fn_increase」约束下最小化总 FP。

通俗类比：
  像给六种缺陷各配一把「灵敏度旋钮」——
  crazing 容易误报就拧高一点，inclusion 容易漏检就拧低一点；
  先在练习场(val)调好，期末(test)用 analyze_hard_cases 验收。

大概逻辑：
  1. val 集 YOLO predict(min_conf) + 同类 IoU 去重，缓存 preds
  2. 算全局 conf 基线 FN/FP
  3. 坐标下降：逐类在 conf_grid 上试阈值，FN≤cap 内取最小 FP
  4. 写出 per_class_conf.json（含每类网格明细与 selection）

产出：results/station_a/per_class_conf.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.cave.box_eval import count_fn_fp, load_gt
from ivp.cave.postprocess import (
    filter_by_per_class_conf,
    maybe_dedupe_same_class,
    parse_per_class_conf_cfg,
    parse_postprocess_cfg,
    thresholds_name_to_id,
)
from ivp.config_loader import env_override_data_root, load_yaml
from ivp.logging_utils import setup_logger
from ivp.metrics_io import save_metrics

logger = setup_logger("per_class_conf")


def resolve_split_dirs(data_cfg: dict[str, Any], split: str) -> tuple[Path, Path]:
    data_root = Path(data_cfg["path"])
    if split in data_cfg:
        img_dir = data_root / data_cfg[split]
    else:
        img_dir = data_root / "images" / split
    label_dir = data_root / "labels" / split
    return img_dir, label_dir


def collect_cached_preds(
    *,
    images: list[Path],
    label_dir: Path,
    model,
    min_conf: float,
    iou_nms: float,
    dedupe_enabled: bool,
    dedupe_iou: float,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for idx, img_path in enumerate(images, start=1):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        gts = load_gt(label_dir / f"{img_path.stem}.txt", w, h)

        result = model.predict(source=str(img_path), conf=min_conf, iou=iou_nms, verbose=False)[0]
        preds: list[dict] = []
        if result.boxes is not None:
            for box in result.boxes:
                xyxy = box.xyxy.cpu().numpy().reshape(4)
                preds.append(
                    {
                        "cls": int(box.cls.item()),
                        "conf": float(box.conf.item()),
                        "box": xyxy.astype("float32"),
                    }
                )

        raw_n = len(preds)
        preds, removed = maybe_dedupe_same_class(
            preds, enabled=dedupe_enabled, dedupe_iou=dedupe_iou
        )
        records.append(
            {
                "image": img_path.name,
                "gts": gts,
                "preds": preds,
                "raw_pred_count": raw_n,
                "dedupe_removed": removed,
            }
        )
        if idx % 20 == 0 or idx == len(images):
            logger.info("Cached %d / %d images", idx, len(images))
    return records


def evaluate_thresholds(
    records: list[dict[str, Any]],
    thresholds_by_id: dict[int, float],
    *,
    match_iou: float,
    default_conf: float,
) -> dict[str, int]:
    from ivp.cave.box_eval import match_boxes

    total_fn = total_fp = total_gt = total_pred = 0
    per_class_fn: dict[int, int] = {}
    per_class_fp: dict[int, int] = {}

    for rec in records:
        filtered = filter_by_per_class_conf(
            rec["preds"], thresholds_by_id, default_conf=default_conf
        )
        fn, fp = count_fn_fp(rec["gts"], filtered, match_iou=match_iou)
        total_fn += fn
        total_fp += fp
        total_gt += len(rec["gts"])
        total_pred += len(filtered)

        _, _, fn_gt, fp_pred = match_boxes(rec["gts"], filtered, match_iou)
        for gi in fn_gt:
            cls_id = int(rec["gts"][gi]["cls"])
            per_class_fn[cls_id] = per_class_fn.get(cls_id, 0) + 1
        for pi in fp_pred:
            cls_id = int(filtered[pi]["cls"])
            per_class_fp[cls_id] = per_class_fp.get(cls_id, 0) + 1

    return {
        "total_gt": total_gt,
        "total_pred": total_pred,
        "total_fn": total_fn,
        "total_fp": total_fp,
        "per_class_fn": per_class_fn,
        "per_class_fp": per_class_fp,
    }


def _metrics_sort_key(metrics: dict[str, int]) -> tuple[int, int]:
    return (metrics["total_fp"], metrics["total_fn"])


def _penalized_score(metrics: dict[str, int], fn_cap: int, fn_penalty: float) -> float:
    over = max(0, metrics["total_fn"] - fn_cap)
    return float(metrics["total_fp"]) + fn_penalty * over


def coordinate_descent_search(
    records: list[dict[str, Any]],
    *,
    class_names: list[str],
    conf_grid: list[float],
    global_conf: float,
    match_iou: float,
    baseline_fn: int,
    max_fn_increase: int,
    fn_penalty_weight: float,
    max_rounds: int,
) -> tuple[dict[int, float], dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """逐类坐标下降：FN≤cap 内最小 FP；无可行解时 FN 惩罚回退。"""
    fn_cap = baseline_fn + max_fn_increase
    thresholds: dict[int, float] = {i: global_conf for i in range(len(class_names))}
    grid_by_class: dict[str, list[dict[str, Any]]] = {name: [] for name in class_names}

    baseline_metrics = evaluate_thresholds(
        records, thresholds, match_iou=match_iou, default_conf=global_conf
    )

    for cls_id, cls_name in enumerate(class_names):
        for conf in sorted(set(conf_grid + [global_conf])):
            trial = dict(thresholds)
            trial[cls_id] = conf
            metrics = evaluate_thresholds(
                records, trial, match_iou=match_iou, default_conf=global_conf
            )
            grid_by_class[cls_name].append(
                {
                    "conf": conf,
                    "total_fn": metrics["total_fn"],
                    "total_fp": metrics["total_fp"],
                    "feasible": metrics["total_fn"] <= fn_cap,
                }
            )

    for round_idx in range(max_rounds):
        changed = False
        for cls_id, cls_name in enumerate(class_names):
            best_conf = thresholds[cls_id]
            best_metrics: dict[str, int] | None = None

            for conf in sorted(set(conf_grid + [global_conf])):
                trial = dict(thresholds)
                trial[cls_id] = conf
                metrics = evaluate_thresholds(
                    records, trial, match_iou=match_iou, default_conf=global_conf
                )
                if metrics["total_fn"] > fn_cap:
                    continue
                if best_metrics is None or _metrics_sort_key(metrics) < _metrics_sort_key(
                    best_metrics
                ):
                    best_conf = conf
                    best_metrics = metrics

            if best_metrics is None:
                # 该类无可行 conf：用惩罚分选最优
                best_score = float("inf")
                for conf in sorted(set(conf_grid + [global_conf])):
                    trial = dict(thresholds)
                    trial[cls_id] = conf
                    metrics = evaluate_thresholds(
                        records, trial, match_iou=match_iou, default_conf=global_conf
                    )
                    score = _penalized_score(metrics, fn_cap, fn_penalty_weight)
                    if score < best_score or (
                        score == best_score
                        and _metrics_sort_key(metrics) < _metrics_sort_key(
                            best_metrics or {"total_fp": 10**9, "total_fn": 10**9}
                        )
                    ):
                        best_conf = conf
                        best_metrics = metrics
                        best_score = score

            if best_conf != thresholds[cls_id]:
                thresholds[cls_id] = best_conf
                changed = True
                logger.info(
                    "Round %d class=%s -> conf=%.2f (FN=%d FP=%d)",
                    round_idx + 1,
                    cls_name,
                    best_conf,
                    best_metrics["total_fn"] if best_metrics else -1,
                    best_metrics["total_fp"] if best_metrics else -1,
                )

        if not changed:
            logger.info("Coordinate descent converged at round %d", round_idx + 1)
            break

    final_metrics = evaluate_thresholds(
        records, thresholds, match_iou=match_iou, default_conf=global_conf
    )
    feasible = final_metrics["total_fn"] <= fn_cap
    if feasible:
        selection_policy = "coordinate_descent_feasible_min_fp"
    else:
        # 全局惩罚回退：在坐标下降结果附近再试一轮「放宽 FN」选参
        best_score = _penalized_score(final_metrics, fn_cap, fn_penalty_weight)
        for cls_id in range(len(class_names)):
            for conf in sorted(set(conf_grid + [global_conf])):
                trial = dict(thresholds)
                trial[cls_id] = conf
                metrics = evaluate_thresholds(
                    records, trial, match_iou=match_iou, default_conf=global_conf
                )
                score = _penalized_score(metrics, fn_cap, fn_penalty_weight)
                if score < best_score or (
                    score == best_score and _metrics_sort_key(metrics) < _metrics_sort_key(final_metrics)
                ):
                    thresholds = trial
                    final_metrics = metrics
                    best_score = score
        selection_policy = "coordinate_descent_penalized_fallback"
        feasible = final_metrics["total_fn"] <= fn_cap

    thresholds_by_name = {class_names[i]: thresholds[i] for i in range(len(class_names))}
    meta = {
        "fn_cap": fn_cap,
        "baseline_fn": baseline_fn,
        "baseline_fp": baseline_metrics["total_fp"],
        "max_fn_increase": max_fn_increase,
        "fn_penalty_weight": fn_penalty_weight,
        "selection_policy": selection_policy,
        "feasible": feasible,
        "coordinate_descent_rounds": max_rounds,
        "thresholds": thresholds_by_name,
        "thresholds_by_id": {str(k): v for k, v in thresholds.items()},
        **{k: v for k, v in final_metrics.items() if k.startswith("total_")},
        "per_class_fn": {
            class_names[k]: v for k, v in final_metrics.get("per_class_fn", {}).items()
        },
        "per_class_fp": {
            class_names[k]: v for k, v in final_metrics.get("per_class_fp", {}).items()
        },
        "fp_reduction_vs_baseline": round(
            1.0 - final_metrics["total_fp"] / max(1, baseline_metrics["total_fp"]), 4
        ),
    }
    return thresholds, meta, grid_by_class


def main() -> int:
    p = argparse.ArgumentParser(description="Per-class conf calibration on val (T0-2).")
    p.add_argument("--config", type=Path, default=ROOT / "station_a_defect" / "config.yaml")
    p.add_argument("--weights", type=Path, default=ROOT / "checkpoints" / "station_a" / "best.pt")
    p.add_argument("--split", choices=["val", "test"], default=None, help="Override calibrate split")
    p.add_argument("--match-iou", type=float, default=0.5)
    p.add_argument("--fast", action="store_true", help="Smaller conf grid for quick smoke test")
    args = p.parse_args()

    cfg = env_override_data_root(load_yaml(args.config))
    ev = cfg["evaluation"]
    pcc = parse_per_class_conf_cfg(ev)
    global_conf = float(ev["conf_threshold"])
    iou_nms = float(ev["iou_threshold"])
    dedupe_enabled, dedupe_iou = parse_postprocess_cfg(ev)

    split = args.split or pcc["calibrate_split"]
    conf_grid = list(pcc["conf_grid"])
    if args.fast:
        conf_grid = [0.15, 0.25, 0.35]

    data_yaml = Path(cfg["data"]["data_yaml"])
    with open(data_yaml, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)
    img_dir, label_dir = resolve_split_dirs(data_cfg, split)
    class_names = cfg["data"]["class_names"]
    images = sorted(img_dir.glob("*.jpg"))
    if not images:
        logger.error("No images in %s", img_dir)
        return 1

    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    logger.info(
        "Calibrating on %s (%d images), min_conf=%.2f global_conf=%.2f dedupe=%s",
        split,
        len(images),
        pcc["min_conf"],
        global_conf,
        dedupe_enabled,
    )

    records = collect_cached_preds(
        images=images,
        label_dir=label_dir,
        model=model,
        min_conf=pcc["min_conf"],
        iou_nms=iou_nms,
        dedupe_enabled=dedupe_enabled,
        dedupe_iou=dedupe_iou,
    )

    uniform = thresholds_name_to_id({}, class_names, default_conf=global_conf)
    baseline = evaluate_thresholds(
        records, uniform, match_iou=args.match_iou, default_conf=global_conf
    )

    thresholds, selection, grid_by_class = coordinate_descent_search(
        records,
        class_names=class_names,
        conf_grid=conf_grid,
        global_conf=global_conf,
        match_iou=args.match_iou,
        baseline_fn=baseline["total_fn"],
        max_fn_increase=pcc["max_fn_increase"],
        fn_penalty_weight=pcc["fn_penalty_weight"],
        max_rounds=pcc["coordinate_descent_rounds"],
    )

    payload = {
        "calibrate_split": split,
        "match_iou": args.match_iou,
        "min_conf": pcc["min_conf"],
        "global_conf": global_conf,
        "iou_nms": iou_nms,
        "postprocess": {"dedupe_enabled": dedupe_enabled, "dedupe_iou": dedupe_iou},
        "conf_grid": conf_grid,
        "baseline": {
            "conf_global": global_conf,
            **{k: v for k, v in baseline.items() if k.startswith("total_")},
        },
        "selection": selection,
        "grid_by_class": grid_by_class,
    }

    path = save_metrics("station_a", "per_class_conf", payload)
    logger.info(
        "Baseline val: FN=%d FP=%d | Selected: FN=%d FP=%d (policy=%s, feasible=%s)",
        baseline["total_fn"],
        baseline["total_fp"],
        selection["total_fn"],
        selection["total_fp"],
        selection["selection_policy"],
        selection["feasible"],
    )
    logger.info("Per-class thresholds: %s", selection["thresholds"])
    logger.info("Saved: %s", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
