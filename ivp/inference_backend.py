"""统一缺陷检测推理后端：PyTorch / ONNX / OpenVINO（Ultralytics 封装）。

干什么：
  产线/队列/demo/推理服务共用「读图 → YOLO 推理 → 后处理去重 → 返回框列表」；
  封装 pt / onnx / openvino 三种权重格式，避免各脚本重复加载模型。
  T0-2：enabled 时 predict(min_conf) + 按类阈值过滤 + L1.1 去重。

通俗类比：
  像产线统一的「金属探测器接口」——
  不管背后接的是 PyTorch 还是 ONNX 引擎，对外都是「进一张图、出一组缺陷框」；
  探测器内部还会自动合并同一处的重复报警，并按缺陷类型套用不同灵敏度。

大概逻辑：
  1. create_backend 按 backend 解析 checkpoints 路径，读 station_a evaluation 配置
  2. YoloBackend.predict_file 调用 Ultralytics predict（per-class 时用 min_conf）
  3. postprocess_detections：同类 IoU 去重 → 按类 conf 过滤
  4. 返回 [{class, cls, conf, xyxy}, ...]

调用方：deploy/demo_pipeline_queue.py、orchestrator/run_queued_line.py、deploy/inference_server.py
"""

from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.cave.postprocess import (
    parse_postprocess_cfg,
    postprocess_detections,
    resolve_per_class_thresholds,
    resolve_predict_conf,
)


def _load_station_a_cfg() -> dict[str, Any]:
    """Lazy-load station_a_defect/config.yaml。"""
    from ivp.config_loader import load_yaml

    return load_yaml(ROOT / "station_a_defect" / "config.yaml")


def _default_evaluation_cfg() -> dict[str, Any]:
    """station_a evaluation 段；读失败时返回保守默认。"""
    try:
        return _load_station_a_cfg().get("evaluation", {})
    except Exception:
        return {"conf_threshold": 0.25, "iou_threshold": 0.45}


def resolve_station_a_inference(
    *,
    conf: float | None = None,
    iou: float | None = None,
    dedupe_enabled: bool | None = None,
    dedupe_iou: float | None = None,
) -> dict[str, Any]:
    """从 station_a config 解析产线推理参数（含 per-class conf）。"""
    cfg = _load_station_a_cfg()
    ev = cfg.get("evaluation", {})
    class_names = list(cfg.get("data", {}).get("class_names", []))

    global_conf = float(conf if conf is not None else ev.get("conf_threshold", 0.25))
    iou_val = float(iou if iou is not None else ev.get("iou_threshold", 0.45))
    pp_en, pp_iou = parse_postprocess_cfg(ev)
    dedupe_en = pp_en if dedupe_enabled is None else dedupe_enabled
    dedupe_iou_val = pp_iou if dedupe_iou is None else dedupe_iou

    per_class_thresholds: dict[int, float] | None = None
    threshold_source: str | None = None
    pcc = ev.get("per_class_conf", {})
    if pcc.get("enabled") and class_names:
        per_class_thresholds, threshold_source = resolve_per_class_thresholds(
            class_names, ev, global_conf
        )

    predict_conf = resolve_predict_conf(ev, global_conf, per_class_thresholds)

    return {
        "conf": global_conf,
        "iou": iou_val,
        "predict_conf": predict_conf,
        "dedupe_enabled": dedupe_en,
        "dedupe_iou": dedupe_iou_val,
        "per_class_thresholds": per_class_thresholds,
        "threshold_source": threshold_source,
    }


def resolve_model_path(backend: str, model_path: Path | None = None) -> Path:
    if model_path:
        return model_path
    base = ROOT / "checkpoints" / "station_a"
    mapping = {
        "pt": base / "best.pt",
        "onnx": base / "best.onnx",
        "openvino": base / "openvino" / "best.xml",
    }
    return mapping[backend]


class DefectBackend(ABC):
    @abstractmethod
    def predict_file(self, image_path: Path) -> list[dict]:
        pass


class YoloBackend(DefectBackend):
    """Single loader: Ultralytics accepts .pt / .onnx / OpenVINO .xml."""

    def __init__(
        self,
        model_path: Path,
        conf: float,
        iou: float,
        *,
        predict_conf: float | None = None,
        dedupe_enabled: bool | None = None,
        dedupe_iou: float | None = None,
        per_class_thresholds: dict[int, float] | None = None,
        threshold_source: str | None = None,
    ) -> None:
        from ultralytics import YOLO

        self.model = YOLO(str(model_path))
        self.conf = conf
        self.iou = iou
        self.predict_conf = predict_conf if predict_conf is not None else conf
        self.per_class_thresholds = per_class_thresholds
        self.threshold_source = threshold_source

        ev = _default_evaluation_cfg()
        pp_en, pp_iou = parse_postprocess_cfg(ev)
        self.dedupe_enabled = pp_en if dedupe_enabled is None else dedupe_enabled
        self.dedupe_iou = pp_iou if dedupe_iou is None else dedupe_iou

    def predict_file(self, image_path: Path) -> list[dict]:
        result = self.model.predict(
            source=str(image_path),
            conf=self.predict_conf,
            iou=self.iou,
            verbose=False,
        )[0]
        detections = boxes_from_ultralytics(result)
        detections, _ = postprocess_detections(
            detections,
            dedupe_enabled=self.dedupe_enabled,
            dedupe_iou=self.dedupe_iou,
            per_class_thresholds=self.per_class_thresholds,
            default_conf=self.conf,
        )
        return detections


def boxes_from_ultralytics(result) -> list[dict]:
    detections = []
    if result.boxes is None:
        return detections
    names = result.names
    for box in result.boxes:
        cls_id = int(box.cls.item())
        detections.append(
            {
                "class": names.get(cls_id, str(cls_id)),
                "cls": cls_id,
                "conf": round(float(box.conf.item()), 4),
                "xyxy": [round(float(v), 2) for v in box.xyxy[0].tolist()],
            }
        )
    return detections


def create_backend(
    backend: str = "onnx",
    *,
    model_path: Path | None = None,
    conf: float | None = None,
    iou: float | None = None,
    dedupe_enabled: bool | None = None,
    dedupe_iou: float | None = None,
) -> DefectBackend:
    if backend not in ("pt", "onnx", "openvino"):
        raise ValueError(f"Unknown backend: {backend} (pt|onnx|openvino)")
    path = resolve_model_path(backend, model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model not found for backend={backend}: {path}")

    infer = resolve_station_a_inference(
        conf=conf,
        iou=iou,
        dedupe_enabled=dedupe_enabled,
        dedupe_iou=dedupe_iou,
    )
    return YoloBackend(
        path,
        infer["conf"],
        infer["iou"],
        predict_conf=infer["predict_conf"],
        dedupe_enabled=infer["dedupe_enabled"],
        dedupe_iou=infer["dedupe_iou"],
        per_class_thresholds=infer["per_class_thresholds"],
        threshold_source=infer["threshold_source"],
    )
