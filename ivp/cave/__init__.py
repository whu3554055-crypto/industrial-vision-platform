"""CAVE 模块包：检测后处理、AD、融合 Policy（V2-Lite L1–L3）。"""

from ivp.cave.ad_roi import PatchCoreRoiScorer, crop_roi, parse_ad_cfg
from ivp.cave.box_eval import count_fn_fp, load_gt, match_boxes
from ivp.cave.fusion import FusionWeights, fuse_detection, fuse_detections, fuse_scores
from ivp.cave.fusion import fuse_scores_product
from ivp.cave.policy import (
    FusionPreset,
    apply_policy_to_detection,
    apply_policy_to_detections,
    filter_active_detections,
    load_fusion_preset,
    preset_from_grid_row,
    verdict_from_score,
)
from ivp.cave.postprocess import (
    box_iou,
    dedupe_same_class,
    filter_by_per_class_conf,
    load_per_class_thresholds,
    maybe_dedupe_same_class,
    parse_per_class_conf_cfg,
    parse_postprocess_cfg,
    postprocess_detections,
    resolve_per_class_thresholds,
    resolve_predict_conf,
)

__all__ = [
    "FusionPreset",
    "FusionWeights",
    "PatchCoreRoiScorer",
    "apply_policy_to_detection",
    "apply_policy_to_detections",
    "box_iou",
    "count_fn_fp",
    "crop_roi",
    "dedupe_same_class",
    "filter_by_per_class_conf",
    "filter_active_detections",
    "load_per_class_thresholds",
    "fuse_detection",
    "fuse_detections",
    "fuse_scores",
    "fuse_scores_product",
    "load_fusion_preset",
    "preset_from_grid_row",
    "load_gt",
    "match_boxes",
    "maybe_dedupe_same_class",
    "parse_ad_cfg",
    "parse_per_class_conf_cfg",
    "parse_postprocess_cfg",
    "postprocess_detections",
    "resolve_per_class_thresholds",
    "resolve_predict_conf",
    "verdict_from_score",
]
