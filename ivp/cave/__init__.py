"""CAVE 模块包：检测后处理、AD、融合（V2-Lite L1+）。

当前已有：postprocess（同类 IoU 去重）
后续计划：ad_roi、fusion、policy
"""

from ivp.cave.postprocess import box_iou, dedupe_same_class, maybe_dedupe_same_class, parse_postprocess_cfg

__all__ = [
    "box_iou",
    "dedupe_same_class",
    "maybe_dedupe_same_class",
    "parse_postprocess_cfg",
]
