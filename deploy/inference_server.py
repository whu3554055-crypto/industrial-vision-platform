#!/usr/bin/env python3
"""FastAPI inference server (station A default)."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.config_loader import load_yaml


def create_app():
    from fastapi import FastAPI, File, UploadFile

    cfg = load_yaml(ROOT / "config.yaml")
    deploy = cfg["deploy"]
    app = FastAPI(title="Industrial Vision Platform")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/inspect/defect")
    async def inspect_defect(file: UploadFile = File(...)):
        from ultralytics import YOLO

        weights = ROOT / "checkpoints" / "station_a" / "best.pt"
        if not weights.exists():
            return {"error": "train station A first", "weights": str(weights)}

        suffix = Path(file.filename or "upload.jpg").suffix or ".jpg"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        model = YOLO(str(weights))
        results = model.predict(tmp_path, conf=0.25, verbose=False)
        detections = []
        for r in results:
            for box in r.boxes:
                detections.append(
                    {
                        "cls": int(box.cls[0]),
                        "conf": float(box.conf[0]),
                        "xyxy": box.xyxy[0].tolist(),
                    }
                )
        return {"detections": detections, "count": len(detections)}

    return app


def main():
    import uvicorn

    cfg = load_yaml(ROOT / "config.yaml")
    deploy = cfg["deploy"]
    uvicorn.run(create_app(), host=deploy["host"], port=deploy["port"])


if __name__ == "__main__":
    main()
