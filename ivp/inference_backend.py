"""Unified defect inference backends: PyTorch / ONNX / OpenVINO via Ultralytics."""

from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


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

    def __init__(self, model_path: Path, conf: float, iou: float) -> None:
        from ultralytics import YOLO

        self.model = YOLO(str(model_path))
        self.conf = conf
        self.iou = iou

    def predict_file(self, image_path: Path) -> list[dict]:
        result = self.model.predict(
            source=str(image_path), conf=self.conf, iou=self.iou, verbose=False
        )[0]
        return _boxes_from_ultralytics(result)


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
) -> DefectBackend:
    if backend not in ("pt", "onnx", "openvino"):
        raise ValueError(f"Unknown backend: {backend} (pt|onnx|openvino)")
    path = resolve_model_path(backend, model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model not found for backend={backend}: {path}")
    return YoloBackend(path, conf, iou)
