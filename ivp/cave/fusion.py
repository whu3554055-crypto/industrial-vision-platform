"""YOLO + PatchCore 融合分（L3.1）。

干什么：
  把 YOLO 置信度 S_yolo 与 PatchCore 归一化异常分 S_ad 加权合成 S_final，
  供 Policy 做 OK / NG / REVIEW 三分决策。

通俗类比：
  报警器（YOLO）说「可疑」，老师傅（AD）摸纹理——
  两人加权投票，分数太低当误报扔掉，太高当真缺陷，中间进复核队列。

大概逻辑：
  1. fuse_scores：S_final = w1·S_yolo + w2·S_ad
  2. fuse_detection / fuse_detections：为每个检测框附加分数与 fusion_trace 字段

产出：库模块
调用方：policy.py、eval_fusion.py、production_runners（L5）
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from ivp.cave.ad_roi import PatchCoreRoiScorer


@dataclass(frozen=True)
class FusionWeights:
    w1: float  # YOLO conf
    w2: float  # AD normalized score

    def __post_init__(self) -> None:
        if self.w1 < 0 or self.w2 < 0:
            raise ValueError("fusion weights must be non-negative")


def fuse_scores(s_yolo: float, s_ad: float, weights: FusionWeights) -> float:
    """加权融合，输出裁剪到 [0, 1]。"""
    raw = weights.w1 * float(s_yolo) + weights.w2 * float(s_ad)
    return float(np.clip(raw, 0.0, 1.0))


def fuse_scores_product(s_yolo: float, s_ad: float) -> float:
    """乘积融合：仅当 YOLO 与 AD 同时偏高时 S_final 才高（利于滤单侧误报）。"""
    return float(np.clip(float(s_yolo) * float(s_ad), 0.0, 1.0))


def fuse_detection(
    det: dict,
    weights: FusionWeights,
    *,
    yolo_key: str = "conf",
    ad_key: str = "ad_score",
) -> dict:
    """单框融合：要求 det 已含 conf 与 ad_score（或仅 conf，ad 默认 0）。"""
    s_yolo = float(det.get(yolo_key, 0.0))
    s_ad = float(det.get(ad_key, 0.0))
    s_final = fuse_scores(s_yolo, s_ad, weights)
    out = dict(det)
    out["s_yolo"] = round(s_yolo, 6)
    out["s_ad"] = round(s_ad, 6)
    out["s_final"] = round(s_final, 6)
    return out


def build_fusion_trace(
    det: dict,
    weights: FusionWeights,
    *,
    verdict: str | None = None,
    t_ok: float | None = None,
    t_ng: float | None = None,
) -> dict[str, Any]:
    """可解释 JSON 片段，写入 fusion_trace / Copilot。"""
    trace: dict[str, Any] = {
        "s_yolo": det.get("s_yolo", det.get("conf")),
        "s_ad": det.get("s_ad", det.get("ad_score")),
        "s_final": det.get("s_final"),
        "weights": asdict(weights),
    }
    if verdict is not None:
        trace["verdict"] = verdict
    if t_ok is not None:
        trace["t_ok"] = t_ok
    if t_ng is not None:
        trace["t_ng"] = t_ng
    return trace


def fuse_detections(
    image: np.ndarray,
    detections: list[dict],
    scorer: PatchCoreRoiScorer,
    weights: FusionWeights,
    *,
    padding_ratio: float | None = None,
) -> list[dict]:
    """YOLO 检测列表 → AD 打分 → 融合分（不含 Policy verdict）。"""
    pad = padding_ratio if padding_ratio is not None else 0.05
    scored = scorer.score_detections(image, detections, padding_ratio=pad, normalize=True)
    return [fuse_detection(det, weights) for det in scored]
