#!/usr/bin/env python3
"""ROI 异常检测：YOLO 框裁剪 → PatchCore 异常分（L2.2）。

干什么：
  加载 L2.1 训练的 PatchCore 权重，对 YOLO 检测框裁剪出的 ROI 打异常分；
  分数越高越像「真缺陷」，越低越像「伪缺陷/正常纹理」，供 L3 融合 Policy 使用。

通俗类比：
  YOLO 像报警器——「这里可能有问题」；
  PatchCore 像老师傅摸一眼补丁——「这纹理确实不对」还是「只是粉尘反光」。

大概逻辑：
  1. 读 config ad.* + ad_train_metrics.json 标定分位（ok_p50/p95）
  2. TorchInferencer 或 Engine.predict 加载 checkpoints/station_a/patchcore/model.pt
  3. crop_roi：按 xyxy + padding 裁 ROI，灰度图扩成 3 通道
  4. score_patch / score_detections：原始分 + 归一化 S_ad∈[0,1]

调用方：train_ad.py（验收）、eval_fusion.py（L3）、production_runners（L5）
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_CKPT = ROOT / "checkpoints" / "station_a" / "patchcore" / "model.pt"
DEFAULT_CALIB = ROOT / "results" / "station_a" / "ad_train_metrics.json"


@dataclass
class AdCalibration:
    """ok_bank 上标定的分位数，用于把原始异常分映射到 [0, 1]。"""

    ok_p50: float
    ok_p95: float
    ok_p99: float
    raw_threshold: float

    @classmethod
    def from_metrics(cls, metrics: dict[str, Any]) -> AdCalibration:
        calib = metrics.get("calibration", {})
        ok_p95 = float(calib.get("ok_p95", 1.0))
        return cls(
            ok_p50=float(calib.get("ok_p50", 0.0)),
            ok_p95=ok_p95,
            ok_p99=float(calib.get("ok_p99", ok_p95)),
            raw_threshold=float(calib.get("raw_threshold", ok_p95)),
        )

    def normalize(self, raw: float) -> float:
        """[ok_p50, ok_p99] → [0, 1]；用 p99 作上界，避免检测 ROI 在 p95 处全部饱和为 1。"""
        span = self.ok_p99 - self.ok_p50
        if span <= 1e-9:
            return float(np.clip(raw, 0.0, 1.0))
        return float(np.clip((raw - self.ok_p50) / span, 0.0, 1.0))


def parse_ad_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    """合并 station_a config.yaml 的 ad 段默认值。"""
    ad = cfg.get("ad", {})
    model = ad.get("model", {})
    train = ad.get("train", {})
    infer = ad.get("inference", {})
    image_size = train.get("image_size", [128, 128])
    if isinstance(image_size, int):
        image_size = [image_size, image_size]
    return {
        "ok_bank_dir": Path(ad.get("ok_bank_dir", ROOT / "data/processed/ad/ok_bank")),
        "pseudo_defect_dir": Path(ad.get("pseudo_defect_dir", ROOT / "data/processed/ad/pseudo_defect")),
        "checkpoint_dir": Path(ad.get("checkpoint_dir", ROOT / "checkpoints/station_a/patchcore")),
        "backbone": model.get("backbone", "wide_resnet50_2"),
        "layers": tuple(model.get("layers", ["layer2", "layer3"])),
        "coreset_sampling_ratio": float(model.get("coreset_sampling_ratio", 0.1)),
        "num_neighbors": int(model.get("num_neighbors", 9)),
        "weights_path": Path(
            model.get(
                "weights_path",
                ROOT / "checkpoints" / "station_a" / "backbones" / "wide_resnet50_racm-8234f177.pth",
            )
        ),
        "image_size": (int(image_size[0]), int(image_size[1])),
        "batch_size": int(train.get("batch_size", 32)),
        "device": str(train.get("device", "0")),
        "padding_ratio": float(infer.get("padding_ratio", 0.05)),
        "score_percentile": float(infer.get("score_threshold_percentile", 95)),
    }


def load_calibration(path: Path | None = None) -> AdCalibration:
    calib_path = path or DEFAULT_CALIB
    if not calib_path.exists():
        return AdCalibration(ok_p50=0.0, ok_p95=1.0, ok_p99=1.0, raw_threshold=1.0)
    data = json.loads(calib_path.read_text(encoding="utf-8"))
    return AdCalibration.from_metrics(data)


def ensure_rgb(image: np.ndarray) -> np.ndarray:
    """灰度或 BGR → RGB 三通道（与 anomalib 训练/推理一致，勿用 BGR）。"""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 1:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[2] >= 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image


def crop_roi(
    image: np.ndarray,
    xyxy: list[float] | np.ndarray,
    *,
    padding_ratio: float = 0.05,
) -> np.ndarray:
    """按 YOLO xyxy 裁 ROI，加比例 padding 并 clamp 到图像边界。"""
    img = ensure_rgb(image)
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    pad_x, pad_y = bw * padding_ratio, bh * padding_ratio
    x1 = int(max(0, np.floor(x1 - pad_x)))
    y1 = int(max(0, np.floor(y1 - pad_y)))
    x2 = int(min(w, np.ceil(x2 + pad_x)))
    y2 = int(min(h, np.ceil(y2 + pad_y)))
    if x2 <= x1 or y2 <= y1:
        return img
    return img[y1:y2, x1:x2].copy()


def _resolve_checkpoint(checkpoint_dir: Path) -> Path:
    """优先 exported model.pt，否则找最新 .ckpt。"""
    pt = checkpoint_dir / "model.pt"
    if pt.exists():
        return pt
    ckpts = sorted(checkpoint_dir.rglob("*.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True)
    if ckpts:
        return ckpts[0]
    raise FileNotFoundError(
        f"PatchCore checkpoint not found under {checkpoint_dir} — run train_ad.py first"
    )


def resolve_inferencer_device(device: str | int | None) -> str:
    """Ultralytics/YOLO 风格 device（0、1）→ anomalib TorchInferencer（cuda、cpu）。"""
    if device is None:
        return "auto"
    s = str(device).strip().lower()
    if s in ("auto", "cpu", "cuda", "xpu"):
        return s
    if s in ("gpu", "-1") or s.isdigit():
        return "cuda" if s not in ("-1",) else "cpu"
    return "auto"


def _extract_pred_score(prediction: Any) -> float:
    """兼容 anomalib ImageBatch / dict / tensor 返回值。"""
    if prediction is None:
        return 0.0
    for attr in ("pred_score", "anomaly_score", "score"):
        if hasattr(prediction, attr):
            val = getattr(prediction, attr)
            if hasattr(val, "item"):
                return float(val.item())
            return float(val)
    if isinstance(prediction, dict):
        for key in ("pred_score", "anomaly_score", "score"):
            if key in prediction:
                return float(prediction[key])
    if isinstance(prediction, (list, tuple)) and prediction:
        return _extract_pred_score(prediction[0])
    return 0.0


class PatchCoreRoiScorer:
    """PatchCore ROI 打分器：单补丁或 YOLO 检测列表。"""

    def __init__(
        self,
        checkpoint_path: Path | None = None,
        *,
        calib: AdCalibration | None = None,
        device: str | None = None,
        image_size: tuple[int, int] | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else _resolve_checkpoint(
            ROOT / "checkpoints" / "station_a" / "patchcore"
        )
        self.calib = calib or load_calibration()
        self.image_size = image_size
        self.device = resolve_inferencer_device(device if device is not None else "auto")
        self._inferencer = None

    def _lazy_inferencer(self):
        if self._inferencer is not None:
            return self._inferencer
        os.environ.setdefault("TRUST_REMOTE_CODE", "1")
        try:
            from anomalib.deploy import TorchInferencer
        except ImportError as exc:
            raise ImportError(
                "anomalib is required for PatchCore ROI scoring — pip install anomalib"
            ) from exc
        self._inferencer = TorchInferencer(path=str(self.checkpoint_path), device=self.device)
        return self._inferencer

    def score_patch(self, patch: np.ndarray, *, normalize: bool = True) -> dict[str, float]:
        """对 ROI numpy 补丁打分；预处理交给 TorchInferencer（与训练 export 一致）。"""
        inferencer = self._lazy_inferencer()
        rgb = ensure_rgb(patch)
        pred = inferencer.predict(rgb)
        return self._scores_from_pred(pred, normalize=normalize)

    def score_image_path(self, path: Path | str, *, normalize: bool = True) -> dict[str, float]:
        """从文件打分；直接传路径给 inferencer，避免 cv2 读图 BGR 与训练不一致。"""
        inferencer = self._lazy_inferencer()
        pred = inferencer.predict(str(path))
        return self._scores_from_pred(pred, normalize=normalize)

    def _scores_from_pred(self, pred: Any, *, normalize: bool) -> dict[str, float]:
        raw = _extract_pred_score(pred)
        out: dict[str, float] = {"ad_raw": round(raw, 6)}
        if normalize:
            out["ad_score"] = round(self.calib.normalize(raw), 6)
        return out

    def score_detections(
        self,
        image: np.ndarray,
        detections: list[dict],
        *,
        padding_ratio: float | None = None,
        normalize: bool = True,
        box_key: str = "xyxy",
    ) -> list[dict]:
        """为每个 YOLO 检测框附加 ad_raw / ad_score。"""
        pad = padding_ratio if padding_ratio is not None else 0.05
        scored: list[dict] = []
        for det in detections:
            box = det.get(box_key) or det.get("box")
            if box is None:
                scored.append(dict(det))
                continue
            roi = crop_roi(image, box, padding_ratio=pad)
            ad = self.score_patch(roi, normalize=normalize)
            merged = dict(det)
            merged.update(ad)
            scored.append(merged)
        return scored


def score_folder(
    scorer: PatchCoreRoiScorer,
    folder: Path,
    *,
    glob: str = "*.jpg",
) -> list[dict[str, Any]]:
    """批量目录打分（ok_bank / pseudo_defect 验收用）。"""
    rows: list[dict[str, Any]] = []
    for path in sorted(folder.glob(glob)):
        scores = scorer.score_image_path(path)
        rows.append({"file": path.name, **scores})
    return rows
