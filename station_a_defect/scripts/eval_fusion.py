#!/usr/bin/env python3
"""L3 融合评估：val 上网格搜 Policy，test 上验收 FP/FN（V2-Lite L3.4）。

干什么：
  1. YOLO 推理 + 去重 + PatchCore ROI 打分（缓存 S_yolo / S_ad）
  2. val 上网格搜索 ad_gate / product / weighted_sum（FN 约束内最小化 FP）
  3. test 复评 + 分数诊断；**优先 FN≤cap 内最小 FP**（非纯 min FP）
  4. 写出 fusion_metrics.json（顶部 summary 段）

通俗类比：
  先看清「真错题 vs 假错题」的纹理分数差，再在 val 上调闸机，期末 test 验收。

产出：results/station_a/fusion_metrics.json
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.cave.ad_roi import PatchCoreRoiScorer, load_calibration, parse_ad_cfg
from ivp.cave.box_eval import count_fn_fp, load_gt, match_boxes
from ivp.cave.fusion import FusionWeights
from ivp.cave.policy import (
    FusionPreset,
    apply_policy_to_detection,
    filter_active_detections,
    load_fusion_preset,
    preset_from_grid_row,
    preset_to_dict,
)
from ivp.cave.postprocess import maybe_dedupe_same_class, parse_postprocess_cfg
from ivp.config_loader import env_override_data_root, load_yaml
from ivp.logging_utils import setup_logger
from ivp.metrics_io import load_metrics, save_metrics

logger = setup_logger("eval_fusion")


def resolve_split_dirs(data_cfg: dict[str, Any], split: str) -> tuple[Path, Path]:
    data_root = Path(data_cfg["path"])
    if split in data_cfg:
        img_dir = data_root / data_cfg[split]
    else:
        img_dir = data_root / "images" / split
    label_dir = data_root / "labels" / split
    return img_dir, label_dir


def collect_scored_split(
    *,
    images: list[Path],
    label_dir: Path,
    model,
    scorer: PatchCoreRoiScorer,
    conf: float,
    iou_nms: float,
    dedupe_enabled: bool,
    dedupe_iou: float,
    padding_ratio: float,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for idx, img_path in enumerate(images, start=1):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        gts = load_gt(label_dir / f"{img_path.stem}.txt", w, h)

        result = model.predict(source=str(img_path), conf=conf, iou=iou_nms, verbose=False)[0]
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
        scored = scorer.score_detections(img, preds, padding_ratio=padding_ratio, normalize=True)

        records.append(
            {
                "image": img_path.name,
                "gts": gts,
                "detections": scored,
                "raw_pred_count": raw_n,
                "dedupe_removed": removed,
            }
        )
        if idx % 20 == 0 or idx == len(images):
            logger.info("AD scored %d / %d images", idx, len(images))

    return records


def _score_stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "mean": round(float(arr.mean()), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
    }


def score_diagnostics(records: list[dict[str, Any]], match_iou: float) -> dict[str, Any]:
    """按 GT 匹配分 TP/FP，统计 conf / ad_score / ad_raw 分布。"""
    tp_ad: list[float] = []
    fp_ad: list[float] = []
    tp_raw: list[float] = []
    fp_raw: list[float] = []
    tp_conf: list[float] = []
    fp_conf: list[float] = []

    for rec in records:
        dets = rec["detections"]
        _, matched_pred, _, fp_pred = match_boxes(rec["gts"], dets, match_iou)
        matched_set = set(matched_pred)
        fp_set = set(fp_pred)
        for i, det in enumerate(dets):
            ad = float(det.get("ad_score", 0.0))
            raw = float(det.get("ad_raw", ad))
            conf = float(det.get("conf", 0.0))
            if i in matched_set:
                tp_ad.append(ad)
                tp_raw.append(raw)
                tp_conf.append(conf)
            elif i in fp_set:
                fp_ad.append(ad)
                fp_raw.append(raw)
                fp_conf.append(conf)

    ad_sep = float(np.mean(tp_ad) - np.mean(fp_ad)) if tp_ad and fp_ad else None
    raw_sep = float(np.mean(tp_raw) - np.mean(fp_raw)) if tp_raw and fp_raw else None
    conf_sep = float(np.mean(tp_conf) - np.mean(fp_conf)) if tp_conf and fp_conf else None
    ad_saturated = bool(tp_ad and fp_ad and np.mean(tp_ad) >= 0.99 and np.mean(fp_ad) >= 0.99)

    note = "若 ad 无分离，优先看 conf 分离或改用 hybrid_gate / yolo_conf_gate"
    if ad_saturated:
        note = (
            "ad_score 在检测 ROI 上饱和为 1.0（归一化上界过低）；"
            "已改用 ad_raw / conf 门控。FP 多为重复框时 AD 本身难分"
        )

    return {
        "tp": {
            "ad_score": _score_stats(tp_ad),
            "ad_raw": _score_stats(tp_raw),
            "conf": _score_stats(tp_conf),
        },
        "fp": {
            "ad_score": _score_stats(fp_ad),
            "ad_raw": _score_stats(fp_raw),
            "conf": _score_stats(fp_conf),
        },
        "ad_mean_separation_tp_minus_fp": round(ad_sep, 4) if ad_sep is not None else None,
        "ad_raw_mean_separation_tp_minus_fp": round(raw_sep, 4) if raw_sep is not None else None,
        "conf_mean_separation_tp_minus_fp": round(conf_sep, 4) if conf_sep is not None else None,
        "ad_score_saturated": ad_saturated,
        "note": note,
    }


def evaluate_records(
    records: list[dict[str, Any]],
    preset: FusionPreset,
    match_iou: float,
) -> dict[str, int]:
    total_fn = total_fp = total_gt = total_pred_raw = total_pred_active = 0
    ok_suppressed = review_count = ng_count = 0

    for rec in records:
        judged = [apply_policy_to_detection(det, preset) for det in rec["detections"]]
        active = filter_active_detections(judged)

        for det in judged:
            v = det["verdict"]
            if v == "OK":
                ok_suppressed += 1
            elif v == "REVIEW":
                review_count += 1
            else:
                ng_count += 1

        fn, fp = count_fn_fp(rec["gts"], active, match_iou=match_iou)
        total_fn += fn
        total_fp += fp
        total_gt += len(rec["gts"])
        total_pred_raw += len(judged)
        total_pred_active += len(active)

    return {
        "total_gt": total_gt,
        "total_pred_raw": total_pred_raw,
        "total_pred_active": total_pred_active,
        "total_fn": total_fn,
        "total_fp": total_fp,
        "ok_suppressed": ok_suppressed,
        "review_count": review_count,
        "ng_count": ng_count,
    }


def baseline_keep_all_preset(template: FusionPreset) -> FusionPreset:
    """YOLO+去重、不做融合滤除（全 REVIEW）。"""
    return FusionPreset(
        name=template.name,
        description=template.description,
        mode="weighted_sum",
        weights=FusionWeights(w1=1.0, w2=0.0),
        t_ok=0.0,
        t_ng=1.01,
        t_ad_ok=0.0,
        t_ad_ng=1.01,
        min_yolo_ng=template.min_yolo_ng,
        yolo_conf=template.yolo_conf,
        yolo_iou=template.yolo_iou,
        dedupe_enabled=template.dedupe_enabled,
        dedupe_iou=template.dedupe_iou,
    )


def iter_grid_candidates(
    template: FusionPreset,
    grid_cfg: dict[str, Any],
    *,
    fast: bool,
) -> list[dict[str, Any]]:
    modes = grid_cfg.get(
        "modes",
        ["hybrid_gate", "yolo_conf_gate", "ad_raw_gate", "product"],
    )
    w1_values = [float(x) for x in grid_cfg.get("w1", [0.40, 0.50, 0.60])]
    t_ok_values = [float(x) for x in grid_cfg.get("t_ok", [0.38, 0.42, 0.46, 0.50, 0.54, 0.58])]
    t_ng_values = [float(x) for x in grid_cfg.get("t_ng", [0.58, 0.62, 0.66, 0.70])]
    t_ad_ok_values = [float(x) for x in grid_cfg.get("t_ad_ok", [0.45, 0.55, 0.65, 0.75])]
    t_ad_ng_values = [float(x) for x in grid_cfg.get("t_ad_ng", [0.65, 0.75, 0.85, 0.95])]

    if fast:
        modes = ["hybrid_gate", "yolo_conf_gate"]
        t_ok_values = [0.38, 0.42, 0.46, 0.50]
        t_ng_values = [0.58, 0.62, 0.66, 0.70]
        t_ad_ok_values = [0.45, 0.55, 0.65]
        t_ad_ng_values = [0.65, 0.75, 0.85]

    rows: list[dict[str, Any]] = []
    w_base = float(template.weights.w1)
    w2_base = float(template.weights.w2)

    for mode in modes:
        if mode == "yolo_conf_gate":
            for t_ok, t_ng in itertools.product(t_ok_values, t_ng_values):
                if t_ok >= t_ng:
                    continue
                rows.append(
                    {
                        "mode": "yolo_conf_gate",
                        "w1": w_base,
                        "w2": w2_base,
                        "t_ok": t_ok,
                        "t_ng": t_ng,
                        "t_ad_ok": template.t_ad_ok,
                        "t_ad_ng": template.t_ad_ng,
                        "min_yolo_ng": template.min_yolo_ng,
                    }
                )
        elif mode == "hybrid_gate":
            for t_ok, t_ng, t_ad_ok, t_ad_ng in itertools.product(
                t_ok_values, t_ng_values, t_ad_ok_values, t_ad_ng_values
            ):
                if t_ok >= t_ng or t_ad_ok >= t_ad_ng:
                    continue
                rows.append(
                    {
                        "mode": "hybrid_gate",
                        "w1": w_base,
                        "w2": w2_base,
                        "t_ok": t_ok,
                        "t_ng": t_ng,
                        "t_ad_ok": t_ad_ok,
                        "t_ad_ng": t_ad_ng,
                        "min_yolo_ng": template.min_yolo_ng,
                    }
                )
        elif mode == "ad_raw_gate":
            for t_ad_ok, t_ad_ng in itertools.product(t_ad_ok_values, t_ad_ng_values):
                if t_ad_ok >= t_ad_ng:
                    continue
                rows.append(
                    {
                        "mode": "ad_raw_gate",
                        "w1": w_base,
                        "w2": w2_base,
                        "t_ad_ok": t_ad_ok,
                        "t_ad_ng": t_ad_ng,
                        "t_ok": template.t_ok,
                        "t_ng": template.t_ng,
                        "min_yolo_ng": template.min_yolo_ng,
                    }
                )
        elif mode == "ad_gate":
            for t_ad_ok, t_ad_ng in itertools.product(t_ad_ok_values[:4], t_ad_ng_values[:4]):
                if t_ad_ok >= t_ad_ng:
                    continue
                rows.append(
                    {
                        "mode": "ad_gate",
                        "w1": w_base,
                        "w2": w2_base,
                        "t_ad_ok": t_ad_ok,
                        "t_ad_ng": t_ad_ng,
                        "t_ok": template.t_ok,
                        "t_ng": template.t_ng,
                        "min_yolo_ng": template.min_yolo_ng,
                    }
                )
        elif mode == "product":
            for t_ok, t_ng in itertools.product(t_ok_values, t_ng_values):
                if t_ok >= t_ng:
                    continue
                rows.append(
                    {
                        "mode": "product",
                        "w1": 1.0,
                        "w2": 1.0,
                        "t_ok": t_ok,
                        "t_ng": t_ng,
                        "t_ad_ok": template.t_ad_ok,
                        "t_ad_ng": template.t_ad_ng,
                        "min_yolo_ng": template.min_yolo_ng,
                    }
                )
        elif mode == "weighted_sum":
            for w1, t_ok, t_ng in itertools.product(w1_values, t_ok_values, t_ng_values):
                if t_ok >= t_ng:
                    continue
                rows.append(
                    {
                        "mode": "weighted_sum",
                        "w1": w1,
                        "w2": max(0.0, 1.0 - w1),
                        "t_ok": t_ok,
                        "t_ng": t_ng,
                        "t_ad_ok": template.t_ad_ok,
                        "t_ad_ng": template.t_ad_ng,
                        "min_yolo_ng": template.min_yolo_ng,
                    }
                )
    return rows


def _row_sort_key(row: dict[str, Any]) -> tuple:
    return (row["total_fp"], row["total_fn"], row["review_count"])


def _penalized_score(row: dict[str, Any], fn_cap: int, fn_penalty: float) -> float:
    over = max(0, int(row["total_fn"]) - fn_cap)
    return float(row["total_fp"]) + fn_penalty * over


def grid_search(
    records: list[dict[str, Any]],
    template: FusionPreset,
    candidates: list[dict[str, Any]],
    *,
    match_iou: float,
    baseline_fn: int,
    max_fn_increase: int,
    fn_penalty_weight: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """在 val 上搜参：优先 FN≤cap 内最小 FP；若无可行解则用 FN 惩罚回退。"""
    fn_cap = baseline_fn + max_fn_increase
    grid_rows: list[dict[str, Any]] = []

    for cand in candidates:
        preset = preset_from_grid_row(cand, template)
        metrics = evaluate_records(records, preset, match_iou)
        row = {
            **cand,
            **metrics,
            "feasible": metrics["total_fn"] <= fn_cap,
            "fn_cap": fn_cap,
        }
        grid_rows.append(row)

    if not grid_rows:
        raise RuntimeError("grid search produced no candidates")

    feasible = [r for r in grid_rows if r["feasible"]]
    best_min_fp = min(grid_rows, key=_row_sort_key)
    best_feasible = min(feasible, key=_row_sort_key) if feasible else None
    best_penalized = min(
        grid_rows,
        key=lambda r: (_penalized_score(r, fn_cap, fn_penalty_weight), r["total_fn"], r["total_fp"]),
    )

    if best_feasible is not None:
        selected = best_feasible
        selection_policy = "feasible_min_fp"
    else:
        selected = best_penalized
        selection_policy = "penalized_fallback"

    meta = {
        "fn_cap_calibrate": fn_cap,
        "baseline_fn_calibrate": baseline_fn,
        "max_fn_increase": max_fn_increase,
        "fn_penalty_weight": fn_penalty_weight,
        "feasible_count": len(feasible),
        "selection_policy": selection_policy,
        "best_unconstrained_min_fp": {
            "mode": best_min_fp.get("mode"),
            "t_ok": best_min_fp.get("t_ok"),
            "t_ng": best_min_fp.get("t_ng"),
            "total_fp": best_min_fp["total_fp"],
            "total_fn": best_min_fp["total_fn"],
            "feasible": best_min_fp["feasible"],
        },
        "best_feasible_min_fp": None
        if best_feasible is None
        else {
            "mode": best_feasible.get("mode"),
            "t_ok": best_feasible.get("t_ok"),
            "t_ng": best_feasible.get("t_ng"),
            "total_fp": best_feasible["total_fp"],
            "total_fn": best_feasible["total_fn"],
        },
    }
    selected = dict(selected)
    selected["source"] = "val_grid"
    return selected, grid_rows, meta


def build_summary(
    *,
    baseline_test: dict[str, int],
    fusion_test: dict[str, int],
    selection_meta: dict[str, Any],
    best_row: dict[str, Any],
    fp_target: int,
    phase1_fp: int,
    max_fn_increase: int,
    passed: bool,
) -> dict[str, Any]:
    """JSON 顶部摘要，避免翻整文件。"""
    fn_cap_test = baseline_test["total_fn"] + max_fn_increase
    return {
        "selection_policy": selection_meta.get("selection_policy", "preset_file"),
        "feasible_count_val": selection_meta.get("feasible_count"),
        "fn_cap_test": fn_cap_test,
        "test_fp": {
            "baseline_dedupe": baseline_test["total_fp"],
            "fusion": fusion_test["total_fp"],
            "delta": fusion_test["total_fp"] - baseline_test["total_fp"],
            "phase1_fp": phase1_fp,
            "fp_target_max": fp_target,
        },
        "test_fn": {
            "baseline_dedupe": baseline_test["total_fn"],
            "fusion": fusion_test["total_fn"],
            "delta": fusion_test["total_fn"] - baseline_test["total_fn"],
            "fn_cap_max": fn_cap_test,
        },
        "ok_suppressed": fusion_test["ok_suppressed"],
        "best_mode": best_row.get("mode"),
        "best_t_ok": best_row.get("t_ok"),
        "best_t_ng": best_row.get("t_ng"),
        "passed": passed,
        "hint": (
            "优先看 selection_policy=feasible_min_fp；"
            "若为 penalized_fallback 说明 val 上网格内无 FN≤cap 组合，需放宽 t_ok 或调 max_fn_increase"
        ),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="L3 fusion grid search on val, evaluate on test.")
    p.add_argument("--config", type=Path, default=ROOT / "station_a_defect" / "config.yaml")
    p.add_argument("--weights", type=Path, default=ROOT / "checkpoints" / "station_a" / "best.pt")
    p.add_argument("--ad-checkpoint", type=Path, default=None)
    p.add_argument("--preset", default=None)
    p.add_argument("--presets-path", type=Path, default=None)
    p.add_argument("--calibrate-split", default=None)
    p.add_argument("--eval-split", default=None)
    p.add_argument("--device", default="0")
    p.add_argument("--max-fn-increase", type=int, default=None)
    p.add_argument(
        "--no-grid",
        action="store_true",
        help="Skip val grid (NOT recommended — only evaluates preset file as-is)",
    )
    p.add_argument("--fast-grid", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.no_grid:
        logger.warning("--no-grid: skipping val calibration; FP reduction likely zero")

    cfg = env_override_data_root(load_yaml(args.config))
    fusion_cfg = cfg.get("fusion", {})
    eval_cfg = fusion_cfg.get("eval", {})
    grid_cfg = eval_cfg.get("grid", {})

    preset_name = args.preset or fusion_cfg.get("preset", "mass_complex_lite")
    presets_path = args.presets_path or Path(
        fusion_cfg.get("presets_path", ROOT / "config" / "cave_presets.yaml")
    )
    template = load_fusion_preset(preset_name, presets_path)

    calibrate_split = args.calibrate_split or eval_cfg.get("calibrate_split", "val")
    eval_split = args.eval_split or eval_cfg.get("report_split", "test")
    match_iou = float(eval_cfg.get("match_iou", 0.5))
    max_fn_increase = args.max_fn_increase
    if max_fn_increase is None:
        max_fn_increase = int(eval_cfg.get("max_fn_increase", 15))
    fn_penalty_weight = float(eval_cfg.get("fn_penalty_weight", 5.0))

    targets = eval_cfg.get("targets", {})
    phase1_fp = int(targets.get("phase1_fp", 197))
    fp_reduction_min = float(targets.get("fp_reduction_min", 0.40))

    ev = cfg["evaluation"]
    conf = float(template.yolo_conf or ev["conf_threshold"])
    iou_nms = float(template.yolo_iou or ev["iou_threshold"])
    dedupe_enabled, dedupe_iou = parse_postprocess_cfg(ev)
    if not template.dedupe_enabled:
        dedupe_enabled = False
    dedupe_iou = template.dedupe_iou

    data_yaml = Path(cfg["data"]["data_yaml"])
    with open(data_yaml, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    ad_cfg = parse_ad_cfg(cfg)
    cal_img_dir, cal_label_dir = resolve_split_dirs(data_cfg, calibrate_split)
    test_img_dir, test_label_dir = resolve_split_dirs(data_cfg, eval_split)

    cal_images = sorted(cal_img_dir.glob("*.jpg"))
    test_images = sorted(test_img_dir.glob("*.jpg"))
    if not cal_images or not test_images:
        logger.error("Missing images in calibrate or eval split")
        return 1

    from ultralytics import YOLO

    yolo = YOLO(str(args.weights))
    ad_ckpt = args.ad_checkpoint or (ad_cfg["checkpoint_dir"] / "model.pt")
    scorer = PatchCoreRoiScorer(
        checkpoint_path=ad_ckpt,
        calib=load_calibration(),
        device=str(ad_cfg["device"]),
        image_size=ad_cfg["image_size"],
    )

    logger.info(
        "Scoring: calibrate=%s (%d), eval=%s (%d)",
        calibrate_split,
        len(cal_images),
        eval_split,
        len(test_images),
    )

    cal_records = collect_scored_split(
        images=cal_images,
        label_dir=cal_label_dir,
        model=yolo,
        scorer=scorer,
        conf=conf,
        iou_nms=iou_nms,
        dedupe_enabled=dedupe_enabled,
        dedupe_iou=dedupe_iou,
        padding_ratio=ad_cfg["padding_ratio"],
    )
    test_records = collect_scored_split(
        images=test_images,
        label_dir=test_label_dir,
        model=yolo,
        scorer=scorer,
        conf=conf,
        iou_nms=iou_nms,
        dedupe_enabled=dedupe_enabled,
        dedupe_iou=dedupe_iou,
        padding_ratio=ad_cfg["padding_ratio"],
    )

    diag_test = score_diagnostics(test_records, match_iou)
    logger.info(
        "Score diag (test): conf_sep=%.3f ad_raw_sep=%s ad_sat=%s",
        diag_test.get("conf_mean_separation_tp_minus_fp") or 0,
        diag_test.get("ad_raw_mean_separation_tp_minus_fp"),
        diag_test.get("ad_score_saturated"),
    )

    baseline_preset = baseline_keep_all_preset(template)
    baseline_cal = evaluate_records(cal_records, baseline_preset, match_iou)
    baseline_test = evaluate_records(test_records, baseline_preset, match_iou)

    hard_baseline: dict[str, Any] = {}
    hard_cases_path = ROOT / "results" / "station_a" / "hard_cases.json"
    if hard_cases_path.exists():
        hc = load_metrics("station_a", "hard_cases")
        hard_baseline = {
            "split": hc.get("split"),
            "total_fp": hc.get("total_fp"),
            "total_fn": hc.get("total_fn"),
        }

    selection_meta: dict[str, Any] = {"selection_policy": "preset_file"}
    if args.no_grid:
        best_row = {
            "mode": template.mode,
            "w1": template.weights.w1,
            "w2": template.weights.w2,
            "t_ok": template.t_ok,
            "t_ng": template.t_ng,
            "t_ad_ok": template.t_ad_ok,
            "t_ad_ng": template.t_ad_ng,
            "min_yolo_ng": template.min_yolo_ng,
            "source": "preset_file",
        }
        grid_rows: list[dict[str, Any]] = []
    else:
        candidates = iter_grid_candidates(template, grid_cfg, fast=args.fast_grid)
        logger.info(
            "Grid search on %s: %d candidates (fn_cap=%d, fn_penalty=%.1f)",
            calibrate_split,
            len(candidates),
            baseline_cal["total_fn"] + max_fn_increase,
            fn_penalty_weight,
        )
        best_row, grid_rows, selection_meta = grid_search(
            cal_records,
            template,
            candidates,
            match_iou=match_iou,
            baseline_fn=baseline_cal["total_fn"],
            max_fn_increase=max_fn_increase,
            fn_penalty_weight=fn_penalty_weight,
        )
        logger.info(
            "Selected %s (feasible on val: %d/%d)",
            selection_meta["selection_policy"],
            selection_meta["feasible_count"],
            len(grid_rows),
        )

    tuned_preset = preset_from_grid_row(best_row, template)
    fusion_test = evaluate_records(test_records, tuned_preset, match_iou)

    fp_target = int(round(phase1_fp * (1.0 - fp_reduction_min)))
    fp_reduction_vs_phase1 = 1.0 - (fusion_test["total_fp"] / phase1_fp) if phase1_fp else 0.0
    fp_reduction_vs_dedupe = (
        1.0 - (fusion_test["total_fp"] / baseline_test["total_fp"])
        if baseline_test["total_fp"]
        else 0.0
    )

    fn_cap_test = baseline_test["total_fn"] + max_fn_increase
    passed = fusion_test["total_fp"] <= fp_target and fusion_test["total_fn"] <= fn_cap_test

    summary = build_summary(
        baseline_test=baseline_test,
        fusion_test=fusion_test,
        selection_meta=selection_meta,
        best_row=best_row,
        fp_target=fp_target,
        phase1_fp=phase1_fp,
        max_fn_increase=max_fn_increase,
        passed=passed,
    )

    payload: dict[str, Any] = {
        "summary": summary,
        "preset": preset_name,
        "calibrate_split": calibrate_split,
        "eval_split": eval_split,
        "match_iou": match_iou,
        "score_diagnostics": {"test": diag_test},
        "yolo": {"conf": conf, "iou_nms": iou_nms, "weights": str(args.weights)},
        "postprocess": {"dedupe_enabled": dedupe_enabled, "dedupe_iou": dedupe_iou},
        "baseline": {
            "yolo_dedupe_only": {"calibrate": baseline_cal, "test": baseline_test},
            "hard_cases_json": hard_baseline,
            "phase1_fp": phase1_fp,
        },
        "selection": selection_meta,
        "best_on_calibrate": best_row,
        "recommended_preset": preset_to_dict(tuned_preset),
        "fusion_eval": fusion_test,
        "targets": {
            "fp_max": fp_target,
            "fp_reduction_min": fp_reduction_min,
            "max_fn_increase": max_fn_increase,
        },
        "fp_reduction_vs_phase1": round(fp_reduction_vs_phase1, 4),
        "fp_reduction_vs_yolo_dedupe": round(fp_reduction_vs_dedupe, 4),
        "passed": passed,
        "grid_size": len(grid_rows),
    }
    if grid_rows and len(grid_rows) <= 300:
        payload["grid"] = grid_rows
    elif grid_rows:
        payload["grid_sample"] = sorted(grid_rows, key=lambda r: r["total_fp"])[:25]

    metrics_path = save_metrics("station_a", "fusion_metrics", payload)

    logger.info(
        "Test: FP %d -> %d (dedupe -%.1f%%, phase1 -%.1f%%) | FN %d -> %d | ok_supp=%d | passed=%s",
        baseline_test["total_fp"],
        fusion_test["total_fp"],
        fp_reduction_vs_dedupe * 100,
        fp_reduction_vs_phase1 * 100,
        baseline_test["total_fn"],
        fusion_test["total_fn"],
        fusion_test["ok_suppressed"],
        passed,
    )
    logger.info(
        "Best: mode=%s t_ad_ok=%.2f t_ad_ng=%.2f t_ok=%.2f t_ng=%.2f",
        best_row.get("mode"),
        best_row.get("t_ad_ok", tuned_preset.t_ad_ok),
        best_row.get("t_ad_ng", tuned_preset.t_ad_ng),
        best_row.get("t_ok", tuned_preset.t_ok),
        best_row.get("t_ng", tuned_preset.t_ng),
    )
    logger.info("Metrics: %s", metrics_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
