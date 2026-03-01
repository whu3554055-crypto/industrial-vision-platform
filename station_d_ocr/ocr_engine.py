"""PaddleOCR engine wrapper — stable 2.x API, optional 3.x fallback."""

from __future__ import annotations

import os
from typing import Any


def configure_paddle_env() -> None:
    """Set env vars before importing paddle (Windows oneDNN workaround)."""
    os.environ.setdefault("FLAGS_use_mkldnn", "0")
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")


def create_ocr(cfg: dict) -> Any:
    configure_paddle_env()
    from paddleocr import PaddleOCR

    lang = cfg["ocr"]["lang"]
    use_cls = cfg["ocr"].get("use_angle_cls", False)
    kwargs: dict[str, Any] = {"lang": lang, "use_angle_cls": use_cls}

    try:
        return PaddleOCR(**kwargs, show_log=False)
    except (TypeError, ValueError):
        # PaddleOCR 3.x — no show_log / use_angle_cls
        kwargs_v3 = {"lang": lang, "use_textline_orientation": use_cls}
        return PaddleOCR(
            **kwargs_v3,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
        )


def _texts_from_legacy(result) -> list[str]:
    texts: list[str] = []
    if not result:
        return texts
    page = result[0] if result else None
    if not page:
        return texts
    for line in page:
        if isinstance(line, (list, tuple)) and len(line) >= 2:
            payload = line[1]
            if isinstance(payload, (list, tuple)) and payload:
                texts.append(str(payload[0]))
            elif isinstance(payload, str):
                texts.append(payload)
    return texts


def _texts_from_paddlex(result) -> list[str]:
    texts: list[str] = []
    if not result:
        return texts
    first = result[0]
    if isinstance(first, dict):
        for key in ("rec_texts", "texts", "text"):
            val = first.get(key)
            if isinstance(val, list):
                texts.extend(str(t) for t in val)
            elif isinstance(val, str):
                texts.append(val)
    return texts


def run_ocr(ocr, img_path: str) -> list[str]:
    """Run OCR and return recognized text lines."""
    if hasattr(ocr, "ocr"):
        try:
            result = ocr.ocr(img_path, cls=False)
        except TypeError:
            result = ocr.ocr(img_path)
        return _texts_from_legacy(result)
    if hasattr(ocr, "predict"):
        return _texts_from_paddlex(ocr.predict(img_path))
    raise RuntimeError("Unsupported PaddleOCR instance")
