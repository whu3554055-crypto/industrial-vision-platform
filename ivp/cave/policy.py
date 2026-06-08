"""融合 Policy：OK / NG / REVIEW 三分决策（L3.2）。

干什么：
  读 cave_presets.yaml，按 Preset 模式判 verdict：
  · hybrid_gate（NEU 默认）：低 conf 或低 ad_raw → 滤伪；双高 → NG
  · yolo_conf_gate：AD 饱和时主要靠 YOLO 置信度滤低分 FP
  · ad_raw_gate：用 ad_raw（非饱和 ad_score）门控
  · ad_gate / product / weighted_sum：保留兼容

通俗类比：
  hybrid 像「报警要够响且纹理够怪才拦」——单响一声、纹理正常就放行。

调用方：eval_fusion.py、production_runners（L5）
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml

from ivp.cave.fusion import FusionWeights, build_fusion_trace, fuse_detection, fuse_scores_product

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PRESETS_PATH = ROOT / "config" / "cave_presets.yaml"

FusionMode = Literal[
    "hybrid_gate",
    "yolo_conf_gate",
    "ad_raw_gate",
    "ad_gate",
    "product",
    "weighted_sum",
]


@dataclass(frozen=True)
class FusionPreset:
    name: str
    description: str
    mode: FusionMode
    weights: FusionWeights
    t_ok: float
    t_ng: float
    t_ad_ok: float
    t_ad_ng: float
    min_yolo_ng: float
    yolo_conf: float
    yolo_iou: float
    dedupe_enabled: bool
    dedupe_iou: float

    def __post_init__(self) -> None:
        if self.mode in ("weighted_sum", "product", "yolo_conf_gate") and self.t_ok >= self.t_ng:
            raise ValueError(f"preset {self.name}: {self.mode} requires t_ok < t_ng")
        if self.mode in ("ad_gate", "ad_raw_gate", "hybrid_gate") and self.t_ad_ok >= self.t_ad_ng:
            raise ValueError(f"preset {self.name}: {self.mode} requires t_ad_ok < t_ad_ng")


def verdict_from_score(s_final: float, t_ok: float, t_ng: float) -> str:
    if s_final >= t_ng:
        return "NG"
    if s_final <= t_ok:
        return "OK"
    return "REVIEW"


def verdict_yolo_conf_gate(s_yolo: float, t_ok: float, t_ng: float) -> str:
    """conf ≤ t_ok → 滤伪；conf ≥ t_ng → 保留 NG。"""
    if s_yolo <= t_ok:
        return "OK"
    if s_yolo >= t_ng:
        return "NG"
    return "REVIEW"


def verdict_ad_raw_gate(
    s_yolo: float,
    ad_raw: float,
    *,
    t_ad_ok: float,
    t_ad_ng: float,
    min_yolo_ng: float,
) -> str:
    if ad_raw <= t_ad_ok:
        return "OK"
    if ad_raw >= t_ad_ng:
        return "NG" if s_yolo >= min_yolo_ng else "REVIEW"
    return "REVIEW"


def verdict_hybrid_gate(
    s_yolo: float,
    ad_raw: float,
    *,
    t_conf_ok: float,
    t_conf_ng: float,
    t_ad_ok: float,
    t_ad_ng: float,
    min_yolo_ng: float,
) -> str:
    """低 conf 或低 ad_raw → OK；双高 → NG。"""
    if s_yolo <= t_conf_ok or ad_raw <= t_ad_ok:
        return "OK"
    if s_yolo >= t_conf_ng and ad_raw >= t_ad_ng:
        return "NG"
    if ad_raw >= t_ad_ng and s_yolo >= min_yolo_ng:
        return "NG"
    return "REVIEW"


def verdict_ad_gate(
    s_yolo: float,
    s_ad: float,
    *,
    t_ad_ok: float,
    t_ad_ng: float,
    min_yolo_ng: float,
    t_ok: float,
    t_ng: float,
    weights: FusionWeights,
) -> str:
    if s_ad <= t_ad_ok:
        return "OK"
    if s_ad >= t_ad_ng:
        return "NG" if s_yolo >= min_yolo_ng else "REVIEW"
    s_final = weights.w1 * s_yolo + weights.w2 * s_ad
    return verdict_from_score(s_final, t_ok, t_ng)


def compute_s_final(s_yolo: float, s_ad: float, preset: FusionPreset) -> float:
    if preset.mode == "product":
        return fuse_scores_product(s_yolo, s_ad)
    return preset.weights.w1 * s_yolo + preset.weights.w2 * s_ad


def resolve_verdict(
    s_yolo: float,
    s_ad: float,
    ad_raw: float,
    preset: FusionPreset,
) -> str:
    if preset.mode == "yolo_conf_gate":
        return verdict_yolo_conf_gate(s_yolo, preset.t_ok, preset.t_ng)
    if preset.mode == "ad_raw_gate":
        return verdict_ad_raw_gate(
            s_yolo,
            ad_raw,
            t_ad_ok=preset.t_ad_ok,
            t_ad_ng=preset.t_ad_ng,
            min_yolo_ng=preset.min_yolo_ng,
        )
    if preset.mode == "hybrid_gate":
        return verdict_hybrid_gate(
            s_yolo,
            ad_raw,
            t_conf_ok=preset.t_ok,
            t_conf_ng=preset.t_ng,
            t_ad_ok=preset.t_ad_ok,
            t_ad_ng=preset.t_ad_ng,
            min_yolo_ng=preset.min_yolo_ng,
        )
    if preset.mode == "ad_gate":
        return verdict_ad_gate(
            s_yolo,
            s_ad,
            t_ad_ok=preset.t_ad_ok,
            t_ad_ng=preset.t_ad_ng,
            min_yolo_ng=preset.min_yolo_ng,
            t_ok=preset.t_ok,
            t_ng=preset.t_ng,
            weights=preset.weights,
        )
    s_final = compute_s_final(s_yolo, s_ad, preset)
    return verdict_from_score(s_final, preset.t_ok, preset.t_ng)


def apply_policy_to_detection(det: dict, preset: FusionPreset) -> dict:
    merged = fuse_detection(det, preset.weights)
    s_yolo = float(merged["s_yolo"])
    s_ad = float(merged["s_ad"])
    ad_raw = float(merged.get("ad_raw", s_ad))
    if preset.mode in ("product", "weighted_sum"):
        merged["s_final"] = round(compute_s_final(s_yolo, s_ad, preset), 6)
    elif preset.mode == "yolo_conf_gate":
        merged["s_final"] = round(s_yolo, 6)
    elif preset.mode in ("ad_raw_gate", "hybrid_gate"):
        merged["s_final"] = round(ad_raw, 6)
    verdict = resolve_verdict(s_yolo, s_ad, ad_raw, preset)
    out = dict(merged)
    out["verdict"] = verdict
    out["policy_mode"] = preset.mode
    trace = build_fusion_trace(
        out,
        preset.weights,
        verdict=verdict,
        t_ok=preset.t_ok,
        t_ng=preset.t_ng,
    )
    trace["mode"] = preset.mode
    trace["ad_raw"] = ad_raw
    if preset.mode in ("ad_gate", "ad_raw_gate", "hybrid_gate"):
        trace["t_ad_ok"] = preset.t_ad_ok
        trace["t_ad_ng"] = preset.t_ad_ng
        trace["min_yolo_ng"] = preset.min_yolo_ng
    out["fusion_trace"] = trace
    return out


def apply_policy_to_detections(detections: list[dict], preset: FusionPreset) -> list[dict]:
    return [apply_policy_to_detection(det, preset) for det in detections]


def filter_active_detections(detections: list[dict]) -> list[dict]:
    return [d for d in detections if d.get("verdict") != "OK"]


def load_presets_yaml(path: Path | None = None) -> dict[str, Any]:
    preset_path = path or DEFAULT_PRESETS_PATH
    if not preset_path.exists():
        raise FileNotFoundError(f"Missing presets file: {preset_path}")
    with open(preset_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_fusion_preset(name: str, path: Path | None = None) -> FusionPreset:
    data = load_presets_yaml(path)
    presets = data.get("presets", {})
    if name not in presets:
        available = ", ".join(sorted(presets.keys())) or "(empty)"
        raise KeyError(f"Unknown preset '{name}' — available: {available}")

    block = presets[name]
    fusion = block.get("fusion", {})
    policy = block.get("policy", {})
    yolo = block.get("yolo", {})
    post = block.get("postprocess", {})

    w1 = float(fusion.get("w1", 0.5))
    w2 = float(fusion.get("w2", 0.5))
    mode = str(policy.get("mode", "hybrid_gate"))

    return FusionPreset(
        name=name,
        description=str(block.get("description", "")),
        mode=mode,  # type: ignore[arg-type]
        weights=FusionWeights(w1=w1, w2=w2),
        t_ok=float(policy.get("t_ok", 0.48)),
        t_ng=float(policy.get("t_ng", 0.62)),
        t_ad_ok=float(policy.get("t_ad_ok", 0.55)),
        t_ad_ng=float(policy.get("t_ad_ng", 0.72)),
        min_yolo_ng=float(policy.get("min_yolo_ng", 0.25)),
        yolo_conf=float(yolo.get("conf", 0.25)),
        yolo_iou=float(yolo.get("iou_nms", 0.45)),
        dedupe_enabled=bool(post.get("dedupe_enabled", True)),
        dedupe_iou=float(post.get("dedupe_iou", 0.4)),
    )


def preset_to_dict(preset: FusionPreset) -> dict[str, Any]:
    return {
        "name": preset.name,
        "description": preset.description,
        "fusion": {"w1": preset.weights.w1, "w2": preset.weights.w2},
        "policy": {
            "mode": preset.mode,
            "t_ok": preset.t_ok,
            "t_ng": preset.t_ng,
            "t_ad_ok": preset.t_ad_ok,
            "t_ad_ng": preset.t_ad_ng,
            "min_yolo_ng": preset.min_yolo_ng,
        },
        "yolo": {"conf": preset.yolo_conf, "iou_nms": preset.yolo_iou},
        "postprocess": {
            "dedupe_enabled": preset.dedupe_enabled,
            "dedupe_iou": preset.dedupe_iou,
        },
    }


def preset_from_grid_row(row: dict[str, Any], template: FusionPreset) -> FusionPreset:
    return FusionPreset(
        name=template.name,
        description=template.description,
        mode=str(row.get("mode", template.mode)),  # type: ignore[arg-type]
        weights=FusionWeights(w1=float(row["w1"]), w2=float(row["w2"])),
        t_ok=float(row.get("t_ok", template.t_ok)),
        t_ng=float(row.get("t_ng", template.t_ng)),
        t_ad_ok=float(row.get("t_ad_ok", template.t_ad_ok)),
        t_ad_ng=float(row.get("t_ad_ng", template.t_ad_ng)),
        min_yolo_ng=float(row.get("min_yolo_ng", template.min_yolo_ng)),
        yolo_conf=template.yolo_conf,
        yolo_iou=template.yolo_iou,
        dedupe_enabled=template.dedupe_enabled,
        dedupe_iou=template.dedupe_iou,
    )
