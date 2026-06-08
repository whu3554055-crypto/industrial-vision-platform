"""CAVE 模块包：检测后处理、AD、融合（V2-Lite L1+）。

当前已有：postprocess（同类 IoU 去重）、ad_roi（PatchCore ROI 打分）
后续计划：fusion、policy
"""

from ivp.cave.ad_roi import PatchCoreRoiScorer, crop_roi, parse_ad_cfg
from ivp.cave.postprocess import box_iou, dedupe_same_class, maybe_dedupe_same_class, parse_postprocess_cfg

__all__ = [
    "PatchCoreRoiScorer",
    "box_iou",
    "crop_roi",
    "dedupe_same_class",
    "maybe_dedupe_same_class",
    "parse_ad_cfg",
    "parse_postprocess_cfg",
]
