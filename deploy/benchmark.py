#!/usr/bin/env python3
"""Benchmark PyTorch / ONNX inference latency."""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.logging_utils import setup_logger

logger = setup_logger("benchmark")


def _init_ort_cuda(ort) -> None:
    """Load CUDA/cuDNN DLLs from pip packages before CUDA EP init (required on Windows)."""
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls(cuda=True, cudnn=True, msvc=True)


def bench_openvino(model_path: Path, runs: int = 50) -> None:
    import openvino as ov

    core = ov.Core()
    model = core.read_model(str(model_path))
    compiled = core.compile_model(model, "CPU")
    input_layer = compiled.input(0)
    shape = list(input_layer.shape)
    h = shape[2] if isinstance(shape[2], int) else 640
    w = shape[3] if isinstance(shape[3], int) else 640
    dummy = np.random.rand(1, 3, h, w).astype(np.float32)

    for _ in range(10):
        compiled(dummy)

    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        compiled(dummy)
        times.append((time.perf_counter() - t0) * 1000)

    logger.info(
        "OpenVINO %s [CPU] — mean %.2f ms, p50 %.2f ms, p95 %.2f ms",
        model_path.name,
        statistics.mean(times),
        statistics.median(times),
        sorted(times)[int(len(times) * 0.95)],
    )


def bench_onnx(model_path: Path, runs: int = 50) -> None:
    import onnxruntime as ort

    _init_ort_cuda(ort)
    sess = ort.InferenceSession(str(model_path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    providers = sess.get_providers()
    logger.info("ONNX providers: %s", providers)
    input_name = sess.get_inputs()[0].name
    shape = sess.get_inputs()[0].shape
    h = shape[2] if isinstance(shape[2], int) else 640
    w = shape[3] if isinstance(shape[3], int) else 640
    dummy = np.random.rand(1, 3, h, w).astype(np.float32)

    for _ in range(10):
        sess.run(None, {input_name: dummy})

    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {input_name: dummy})
        times.append((time.perf_counter() - t0) * 1000)

    backend = providers[0] if providers else "unknown"
    logger.info(
        "ONNX %s [%s] — mean %.2f ms, p50 %.2f ms, p95 %.2f ms",
        model_path.name,
        backend,
        statistics.mean(times),
        statistics.median(times),
        sorted(times)[int(len(times) * 0.95)],
    )


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--runs", type=int, default=50)
    args = p.parse_args()

    if args.model.suffix == ".onnx":
        bench_onnx(args.model, args.runs)
    elif args.model.suffix == ".xml":
        bench_openvino(args.model, args.runs)
    else:
        logger.error("Supported: .onnx or OpenVINO .xml — export first")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
