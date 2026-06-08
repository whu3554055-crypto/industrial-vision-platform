"""YOLO 框级评估工具：读 GT、预测与 GT 匹配（L3 eval_fusion / 难例分析共用）。

干什么：
  把标注文件和预测框列表对齐，按同类 + IoU 贪心匹配，分出 TP / FN / FP 索引。

通俗类比：
  对答案卡——每道 GT 题找最像的预测框；对上了算答对，剩下的 GT 是漏检、预测是过杀。

大概逻辑：
  1. load_gt：读 YOLO txt → cls + xyxy
  2. match_boxes：同类 IoU 贪心一对一匹配

调用方：eval_fusion.py、analyze_hard_cases.py（可选）
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ivp.cave.postprocess import box_iou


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
    gts: list[dict] = []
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


def count_fn_fp(
    gts: list[dict],
    preds: list[dict],
    *,
    match_iou: float,
) -> tuple[int, int]:
    _, _, fn_gt, fp_pred = match_boxes(gts, preds, match_iou)
    return len(fn_gt), len(fp_pred)
