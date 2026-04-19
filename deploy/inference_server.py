#!/usr/bin/env python3
"""FastAPI inference server (station A) with pt/onnx/openvino backends."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.config_loader import load_yaml
from ivp.inference_backend import create_backend

_backend = None


def _get_backend():
    global _backend
    if _backend is None:
        cfg = load_yaml(ROOT / "config.yaml")
        deploy = cfg.get("deploy", {})
        _backend = create_backend(
            deploy.get("backend", "onnx"),
            model_path=Path(deploy["model_path"]) if deploy.get("model_path") else None,
            conf=deploy.get("conf", 0.25),
            iou=deploy.get("iou", 0.45),
        )
    return _backend


def create_app():
    from fastapi import FastAPI, File, UploadFile

    cfg = load_yaml(ROOT / "config.yaml")
    deploy = cfg.get("deploy", {})
    app = FastAPI(title="Industrial Vision Platform")

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "backend": deploy.get("backend", "onnx"),
            "station": deploy.get("default_station", "station_a_defect"),
        }

    @app.post("/inspect/defect")
    async def inspect_defect(file: UploadFile = File(...)):
        try:
            backend = _get_backend()
        except FileNotFoundError as e:
            return {"error": str(e)}

        suffix = Path(file.filename or "upload.jpg").suffix or ".jpg"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(await file.read())
            tmp_path = Path(tmp.name)

        detections = backend.predict_file(tmp_path)
        tmp_path.unlink(missing_ok=True)
        return {
            "detections": detections,
            "count": len(detections),
            "verdict": "NG" if detections else "OK",
        }

    return app


def main():
    import uvicorn

    cfg = load_yaml(ROOT / "config.yaml")
    deploy = cfg["deploy"]
    uvicorn.run(create_app(), host=deploy["host"], port=deploy["port"])


if __name__ == "__main__":
    main()
