#!/usr/bin/env python3
"""Verify local environment and optional GPU."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REQUIRED = [
    "numpy",
    "cv2",
    "yaml",
    "torch",
    "ultralytics",
    "langchain",
    "faiss",
    "sentence_transformers",
]

OPTIONAL = [
    ("paddleocr", "Station D OCR"),
    ("open3d", "Station E 3D"),
    ("onnxruntime", "Deploy ONNX"),
]


def check(name: str) -> tuple[bool, str]:
    try:
        importlib.import_module(name)
        return True, "ok"
    except ImportError as e:
        return False, str(e)


def main() -> int:
    print(f"Project root: {ROOT}")
    print(f"Python: {sys.version.split()[0]}")
    failed = 0

    for mod in REQUIRED:
        ok, msg = check(mod if mod != "faiss" else "faiss")
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {mod}: {msg}")
        if not ok:
            failed += 1

    for mod, desc in OPTIONAL:
        ok, msg = check(mod)
        status = "PASS" if ok else "SKIP"
        print(f"  [{status}] {mod} ({desc}): {msg}")

    try:
        import torch

        print(f"  [INFO] torch.cuda.is_available() = {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  [INFO] GPU: {torch.cuda.get_device_name(0)}")
    except Exception as e:
        print(f"  [WARN] torch check: {e}")

    if failed:
        print(f"\n{failed} required module(s) missing. Run setup_venv.ps1")
        return 1

    print("\nEnvironment OK for local development.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
