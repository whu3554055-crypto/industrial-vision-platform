#!/usr/bin/env python3
"""检测后处理：同类 IoU 去重（L1.1 / T0-1）。

干什么：
  YOLO 自带 NMS 仍可能留下「同一缺陷、多个框」的近重复预测；
  本模块在 NMS 之后再扫一遍，同类框重叠超过 τ 时只保留置信度最高的那个。

通俗类比：
  像质检员复核报警列表——
  · 两个框标的是同一处划痕（同类且高度重叠）→ 只记一次，留最确信的那条
  · 两个框标的是不同位置 → 都保留
  目的：压「重复框过杀」，而不是靠把 conf 拧很低来少报。

大概逻辑：
  1. 按缺陷类别分组
  2. 组内按 conf 从高到低排序
  3. 贪心：若与已保留框 IoU > τ，丢弃；否则保留
  4. 返回去重后的框列表 + 删除数量

调用方：analyze_hard_cases、eval_per_class_conf、inference_backend、production_runners
配置：station_a_defect/config.yaml → evaluation.postprocess / evaluation.per_class_conf
"""

from __future__ import annotations

from typing import Any

import numpy as np


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    """两 xyxy 框的 IoU。"""
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def parse_postprocess_cfg(eval_cfg: dict[str, Any]) -> tuple[bool, float]:
    """从 evaluation 段读取 postprocess 开关与 dedupe_iou。"""
    pp = eval_cfg.get("postprocess", {})
    enabled = bool(pp.get("dedupe_enabled", True))
    dedupe_iou = float(pp.get("dedupe_iou", 0.4))
    return enabled, dedupe_iou


def maybe_dedupe_same_class(
    detections: list[dict],
    *,
    enabled: bool,
    dedupe_iou: float,
    box_key: str | None = None,
) -> tuple[list[dict], int]:
    """若 enabled 则去重，否则原样返回 (detections, 0)。"""
    if not enabled:
        return list(detections), 0
    return dedupe_same_class(detections, dedupe_iou, box_key=box_key)


def _get_xyxy(det: dict, box_key: str | None) -> np.ndarray:
    if box_key is not None:
        return det[box_key]
    if "box" in det:
        return det["box"]
    return np.asarray(det["xyxy"], dtype=np.float32)


def dedupe_same_class(
    detections: list[dict],
    iou_thresh: float,
    *,
    box_key: str | None = None,
) -> tuple[list[dict], int]:
    """同类 IoU 去重：IoU > iou_thresh 时只保留 conf 最高的框。

    每个 dict 需含 cls、conf，以及 box(xyxy ndarray) 或 xyxy(list)。

    Returns:
        (保留的检测列表, 删除数量)
    """
    if iou_thresh <= 0 or len(detections) <= 1:
        return list(detections), 0

    by_cls: dict[int, list[dict]] = {}
    for det in detections:
        by_cls.setdefault(int(det["cls"]), []).append(det)

    kept: list[dict] = []
    removed = 0

    for cls_dets in by_cls.values():
        ranked = sorted(cls_dets, key=lambda d: float(d["conf"]), reverse=True)
        cls_kept: list[dict] = []
        for det in ranked:
            box = _get_xyxy(det, box_key)
            if any(
                box_iou(box, _get_xyxy(k, box_key)) > iou_thresh for k in cls_kept
            ):
                removed += 1
                continue
            cls_kept.append(det)
        kept.extend(cls_kept)

    return kept, removed


def parse_per_class_conf_cfg(eval_cfg: dict[str, Any]) -> dict[str, Any]:
    """从 evaluation 段读取 per_class_conf 标定/部署配置。"""
    pcc = eval_cfg.get("per_class_conf", {})
    return {
        "enabled": bool(pcc.get("enabled", False)),
        "min_conf": float(pcc.get("min_conf", 0.01)),
        "calibrate_split": str(pcc.get("calibrate_split", "val")),
        "max_fn_increase": int(pcc.get("max_fn_increase", 15)),
        "fn_penalty_weight": float(pcc.get("fn_penalty_weight", 5.0)),
        "conf_grid": [float(x) for x in pcc.get("conf_grid", [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45])],
        "coordinate_descent_rounds": int(pcc.get("coordinate_descent_rounds", 3)),
        "thresholds": dict(pcc.get("thresholds", {})),
    }


def thresholds_name_to_id(
    thresholds_by_name: dict[str, float],
    class_names: list[str],
    *,
    default_conf: float,
) -> dict[int, float]:
    """类名字典 → cls_id 字典；未列出的类用 default_conf。"""
    by_id: dict[int, float] = {i: default_conf for i in range(len(class_names))}
    for name, conf in thresholds_by_name.items():
        if name in class_names:
            by_id[class_names.index(name)] = float(conf)
    return by_id


def load_per_class_thresholds(
    class_names: list[str],
    *,
    eval_cfg: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    default_conf: float,
) -> dict[int, float] | None:
    """从 config 或 per_class_conf.json 载荷解析 per-class 阈值（cls_id → conf）。"""
    thresholds_by_name: dict[str, float] = {}
    if metrics is not None:
        sel = metrics.get("selection", metrics)
        thresholds_by_name = dict(sel.get("thresholds", {}))
    elif eval_cfg is not None:
        pcc = parse_per_class_conf_cfg(eval_cfg)
        if not pcc["enabled"] and not pcc["thresholds"]:
            return None
        thresholds_by_name = dict(pcc["thresholds"])
    if not thresholds_by_name:
        return None
    return thresholds_name_to_id(thresholds_by_name, class_names, default_conf=default_conf)


def filter_by_per_class_conf(
    detections: list[dict],
    thresholds_by_id: dict[int, float],
    *,
    default_conf: float | None = None,
) -> list[dict]:
    """按类阈值过滤：保留 conf >= thresholds[cls] 的框。"""
    if not thresholds_by_id:
        return list(detections)
    kept: list[dict] = []
    for det in detections:
        cls_id = int(det["cls"])
        thresh = thresholds_by_id.get(cls_id, default_conf)
        if thresh is None:
            kept.append(det)
            continue
        if float(det["conf"]) >= thresh:
            kept.append(det)
    return kept


def resolve_per_class_thresholds(
    class_names: list[str],
    ev: dict[str, Any],
    global_conf: float,
) -> tuple[dict[int, float] | None, str | None]:
    """产线/标定共用：config（enabled+thresholds）优先，其次 per_class_conf.json。"""
    pcc = parse_per_class_conf_cfg(ev)

    if pcc["enabled"] and pcc["thresholds"]:
        by_id = load_per_class_thresholds(
            class_names, eval_cfg=ev, default_conf=global_conf
        )
        if by_id:
            return by_id, "config.yaml"

    try:
        from ivp.metrics_io import load_metrics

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


def resolve_predict_conf(
    ev: dict[str, Any],
    global_conf: float,
    per_class_thresholds: dict[int, float] | None,
) -> float:
    """有 per-class 阈值时用 min_conf 做 YOLO predict 下限，否则用全局 conf。"""
    if per_class_thresholds:
        return float(parse_per_class_conf_cfg(ev)["min_conf"])
    return global_conf


def postprocess_detections(
    detections: list[dict],
    *,
    dedupe_enabled: bool,
    dedupe_iou: float,
    per_class_thresholds: dict[int, float] | None = None,
    default_conf: float | None = None,
    box_key: str | None = None,
) -> tuple[list[dict], int]:
    """L1.1 去重 → T0-2 按类 conf 过滤（与 analyze_hard_cases 顺序一致）。"""
    kept, removed = maybe_dedupe_same_class(
        detections,
        enabled=dedupe_enabled,
        dedupe_iou=dedupe_iou,
        box_key=box_key,
    )
    if per_class_thresholds:
        kept = filter_by_per_class_conf(
            kept, per_class_thresholds, default_conf=default_conf
        )
    return kept, removed
