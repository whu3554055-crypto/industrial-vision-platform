"""统一缺陷检测推理后端：PyTorch / ONNX / OpenVINO（Ultralytics 封装）。

干什么：
  产线/队列/demo/推理服务共用「读图 → YOLO 推理 → 后处理去重 → 返回框列表」；
  封装 pt / onnx / openvino 三种权重格式，避免各脚本重复加载模型。

通俗类比：
  像产线统一的「金属探测器接口」——
  不管背后接的是 PyTorch 还是 ONNX 引擎，对外都是「进一张图、出一组缺陷框」；
  探测器内部还会自动合并同一处的重复报警（L1.1 去重）。

大概逻辑：
  1. create_backend 按 backend 解析 checkpoints 路径
  2. YoloBackend.predict_file 调用 Ultralytics predict
  3. 默认读 station_a config 的 postprocess，做同类 IoU 去重
  4. 返回 [{class, cls, conf, xyxy}, ...]

调用方：deploy/demo_pipeline_queue.py、orchestrator/run_queued_line.py、deploy/inference_server.py
"""

from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.cave.postprocess import maybe_dedupe_same_class, parse_postprocess_cfg


def _default_postprocess_cfg() -> tuple[bool, float]:
    """Lazy-load station_a_defect/config.yaml postprocess defaults."""
    try:
        from ivp.config_loader import load_yaml

        cfg = load_yaml(ROOT / "station_a_defect" / "config.yaml")
        return parse_postprocess_cfg(cfg.get("evaluation", {}))
    except Exception:
        return True, 0.4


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
        dedupe_enabled: bool | None = None,
        dedupe_iou: float | None = None,
    ) -> None:
        from ultralytics import YOLO

        self.model = YOLO(str(model_path))
        self.conf = conf
        self.iou = iou
        default_en, default_iou = _default_postprocess_cfg()
        self.dedupe_enabled = default_en if dedupe_enabled is None else dedupe_enabled
        self.dedupe_iou = default_iou if dedupe_iou is None else dedupe_iou

    def predict_file(self, image_path: Path) -> list[dict]:
        result = self.model.predict(
            source=str(image_path), conf=self.conf, iou=self.iou, verbose=False
        )[0]
        detections = _boxes_from_ultralytics(result)
        detections, _ = maybe_dedupe_same_class(
            detections,
            enabled=self.dedupe_enabled,
            dedupe_iou=self.dedupe_iou,
        )
        return detections


def _boxes_from_ultralytics(result) -> list[dict]:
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
    conf: float = 0.25,
    iou: float = 0.45,
    dedupe_enabled: bool | None = None,
    dedupe_iou: float | None = None,
) -> DefectBackend:
    if backend not in ("pt", "onnx", "openvino"):
        raise ValueError(f"Unknown backend: {backend} (pt|onnx|openvino)")
    path = resolve_model_path(backend, model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model not found for backend={backend}: {path}")
    return YoloBackend(
        path,
        conf,
        iou,
        dedupe_enabled=dedupe_enabled,
        dedupe_iou=dedupe_iou,
    )
