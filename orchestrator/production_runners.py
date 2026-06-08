#!/usr/bin/env python3
"""五工位产线顺序跑线：A→B→C→D→E 单件流转与 OK/NG 汇总。

干什么：
  为 orchestrator 提供各工位的「单步跑法」——读图/权重/标定，返回统一 StationOutput；
  工位 A 在 YOLO 推理后接入 ivp.cave.postprocess 同类 IoU 去重（L1.1）与 T0-2 按类 conf。

通俗类比：
  像汽车总装线上的五个质检岗位——
  · A：表面缺陷（YOLO 看图 + 去重复框）
  · B：宽度尺寸（边缘 + 标定换算 mm）
  · C：模板定位（旋转金字塔匹配）
  · D：批次号 OCR（正则校验）
  · E：3D 段差（深度图 ROI 高度差）
  每岗独立判 OK/NG/SKIP，最后汇总整件结论。

大概逻辑：
  1. run_station_a … run_station_e：单工位推理/测量，封装为 StationOutput
  2. run_production_line：读 line YAML，按序调用各 runner，跳过 disabled 工位
  3. 汇总 ng_stations、skip_stations、overall_verdict

调用方：orchestrator/run_production_line.py
"""
from __future__ import annotations

import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.config_loader import env_override_data_root, load_yaml
from station_c_locate.locate_utils import match_template_pyramid
from station_d_ocr.ocr_engine import create_ocr, run_ocr


@dataclass
class StationOutput:
    station: str
    ok: bool
    verdict: str  # OK | NG | SKIP
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_station_a(
    image: Path,
    weights: Path,
    conf: float,
    iou: float,
    *,
    predict_conf: float | None = None,
    dedupe_enabled: bool = True,
    dedupe_iou: float = 0.4,
    per_class_thresholds: dict[int, float] | None = None,
    threshold_source: str | None = None,
) -> StationOutput:
    from ultralytics import YOLO

    from ivp.cave.postprocess import postprocess_detections

    if not image.exists():
        return StationOutput("station_a_defect", False, "SKIP", f"image missing: {image}")
    if not weights.exists():
        return StationOutput("station_a_defect", False, "SKIP", f"weights missing: {weights}")

    yolo_conf = predict_conf if predict_conf is not None else conf
    model = YOLO(str(weights))
    result = model.predict(source=str(image), conf=yolo_conf, iou=iou, verbose=False)[0]
    raw: list[dict] = []
    if result.boxes is not None:
        names = result.names
        for box in result.boxes:
            cls_id = int(box.cls.item())
            raw.append(
                {
                    "class": names[cls_id],
                    "cls": cls_id,
                    "conf": round(float(box.conf.item()), 4),
                    "xyxy": [round(float(v), 2) for v in box.xyxy[0].tolist()],
                }
            )
    kept, removed = postprocess_detections(
        raw,
        dedupe_enabled=dedupe_enabled,
        dedupe_iou=dedupe_iou,
        per_class_thresholds=per_class_thresholds,
        default_conf=conf,
    )
    defects = [{"class": d["class"], "conf": d["conf"]} for d in kept]
    verdict = "NG" if defects else "OK"
    details: dict[str, Any] = {
        "image": str(image),
        "defects": defects,
        "conf": conf,
        "predict_conf": yolo_conf,
        "iou": iou,
        "dedupe_removed": removed,
    }
    if per_class_thresholds:
        details["per_class_conf"] = True
        details["threshold_source"] = threshold_source
    return StationOutput(
        "station_a_defect",
        True,
        verdict,
        f"{len(defects)} defect(s) detected",
        details,
    )


def run_station_b(image: Path, calib: Path) -> StationOutput:
    if not image.exists():
        return StationOutput("station_b_measure", False, "SKIP", f"image missing: {image}")

    img = cv2.imread(str(image))
    if img is None:
        return StationOutput("station_b_measure", False, "NG", "cannot read image")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    ys, xs = np.where(edges > 0)
    width_px = float(np.max(xs) - np.min(xs)) if len(xs) >= 2 else 0.0

    mm_per_px = None
    if calib.exists():
        with open(calib, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        mm_per_px = data.get("mm_per_pixel")

    width_mm = width_px * mm_per_px if mm_per_px else None
    return StationOutput(
        "station_b_measure",
        True,
        "OK",
        f"width={width_mm:.3f} mm" if width_mm else f"width={width_px:.1f} px",
        {"width_px": round(width_px, 2), "width_mm": round(width_mm, 4) if width_mm else None, "mm_per_pixel": mm_per_px},
    )


def run_station_c(scene: Path, template: Path) -> StationOutput:
    cfg = load_yaml(ROOT / "station_c_locate" / "config.yaml")
    tpl_cfg = cfg["template"]
    if not scene.exists() or not template.exists():
        return StationOutput("station_c_locate", False, "SKIP", "scene or template missing")

    scene_img = cv2.imread(str(scene))
    template_img = cv2.imread(str(template))
    if scene_img is None or template_img is None:
        return StationOutput("station_c_locate", False, "NG", "cannot read images")

    hits = match_template_pyramid(
        scene_img,
        template_img,
        tpl_cfg.get("rotation_angles", [-15, -10, -5, 0, 5, 10, 15]),
        tpl_cfg["threshold"],
        tpl_cfg["nms_distance_px"],
    )
    if not hits:
        return StationOutput("station_c_locate", False, "NG", "no template match")

    best = hits[0]
    return StationOutput(
        "station_c_locate",
        True,
        "OK",
        f"match score={best['score']:.3f} angle={best['angle_deg']:.1f}",
        {"x": best["x"], "y": best["y"], "score": round(best["score"], 4), "angle_deg": best["angle_deg"]},
    )


def run_station_d(image: Path) -> StationOutput:
    cfg = load_yaml(ROOT / "station_d_ocr" / "config.yaml")
    if not image.exists():
        return StationOutput("station_d_ocr", False, "SKIP", f"image missing: {image}")

    batch_re = re.compile(cfg["rules"]["batch_pattern"])
    try:
        ocr = create_ocr(cfg)
        texts = run_ocr(ocr, str(image))
        engine = "paddleocr"
    except Exception as e:
        return StationOutput("station_d_ocr", False, "NG", f"OCR failed: {e}")

    joined = "".join(texts).replace(" ", "")
    valid = bool(batch_re.match(joined))
    return StationOutput(
        "station_d_ocr",
        True,
        "OK" if valid else "NG",
        f"text='{joined}' valid={valid}",
        {"text": joined, "valid": valid, "engine": engine},
    )


def run_station_e(depth_path: Path) -> StationOutput:
    cfg = load_yaml(ROOT / "station_e_3d" / "config.yaml")
    if not depth_path.exists():
        return StationOutput("station_e_3d", False, "SKIP", f"depth missing: {depth_path}")

    depth = np.load(depth_path)
    base_roi = depth[20:120, 20:180]
    bump_roi = depth[150:330, 200:400]
    base_mean = float(np.mean(base_roi))
    bump_mean = float(np.mean(bump_roi))
    step_mm = abs(base_mean - bump_mean)
    thresh = cfg["depth"]["plane_distance_threshold_mm"]
    passed = step_mm >= thresh
    return StationOutput(
        "station_e_3d",
        True,
        "OK" if passed else "NG",
        f"step={step_mm:.3f} mm (threshold {thresh})",
        {"base_mean_mm": round(base_mean, 3), "bump_mean_mm": round(bump_mean, 3), "step_mm": round(step_mm, 3)},
    )


def run_production_line(line_cfg: dict) -> dict[str, Any]:
    from ivp.inference_backend import resolve_station_a_inference

    infer = resolve_station_a_inference()

    part_id = line_cfg.get("part_id", "UNKNOWN")
    stations_cfg = line_cfg.get("stations", {})
    sequence = [
        ("station_a_defect", lambda s: run_station_a(
            ROOT / s["image"],
            ROOT / s["weights"],
            infer["conf"],
            infer["iou"],
            predict_conf=infer["predict_conf"],
            dedupe_enabled=infer["dedupe_enabled"],
            dedupe_iou=infer["dedupe_iou"],
            per_class_thresholds=infer["per_class_thresholds"],
            threshold_source=infer["threshold_source"],
        )),
        ("station_b_measure", lambda s: run_station_b(ROOT / s["image"], ROOT / s["calib"])),
        ("station_c_locate", lambda s: run_station_c(ROOT / s["scene"], ROOT / s["template"])),
        ("station_d_ocr", lambda s: run_station_d(ROOT / s["image"])),
        ("station_e_3d", lambda s: run_station_e(ROOT / s["depth"])),
    ]

    outputs: list[StationOutput] = []
    for station_id, runner in sequence:
        sc = stations_cfg.get(station_id, {})
        if not sc.get("enabled", True):
            outputs.append(StationOutput(station_id, True, "SKIP", "disabled"))
            continue
        outputs.append(runner(sc))

    ng_stations = [o.station for o in outputs if o.verdict == "NG"]
    skip_stations = [o.station for o in outputs if o.verdict == "SKIP"]
    overall = "NG" if ng_stations else ("SKIP" if len(skip_stations) == len(outputs) else "OK")

    return {
        "part_id": part_id,
        "description": line_cfg.get("description", ""),
        "overall_verdict": overall,
        "ng_stations": ng_stations,
        "skip_stations": skip_stations,
        "stations": [o.to_dict() for o in outputs],
    }
