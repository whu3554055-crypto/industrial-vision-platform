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

调用方：analyze_hard_cases、inference_backend、production_runners
配置：station_a_defect/config.yaml → evaluation.postprocess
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
