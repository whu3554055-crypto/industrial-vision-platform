"""Multi-thread capture + inference queue (simulates line camera feed)."""

from __future__ import annotations

import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ivp.inference_backend import DefectBackend

BackendFactory = Callable[[], DefectBackend]


@dataclass
class FrameJob:
    job_id: str
    image_path: Path
    part_id: str = ""
    enqueued_at: float = field(default_factory=time.perf_counter)


@dataclass
class FrameResult:
    job_id: str
    image_path: str
    part_id: str
    detections: list[dict]
    latency_ms: float
    verdict: str  # OK | NG
    error: str | None = None


class PipelineQueue:
    """Producer-consumer queue: capture threads submit, inference workers consume."""

    def __init__(
        self,
        backend: DefectBackend | BackendFactory,
        *,
        num_workers: int = 2,
        queue_size: int = 32,
    ) -> None:
        self._backend_factory: BackendFactory = (
            backend if callable(backend) else (lambda: backend)
        )
        self.num_workers = num_workers
        self._queue: queue.Queue[FrameJob | None] = queue.Queue(maxsize=queue_size)
        self._results: dict[str, FrameResult] = {}
        self._lock = threading.Lock()
        self._workers: list[threading.Thread] = []
        self._running = False
        self.stats = {"submitted": 0, "completed": 0, "dropped": 0, "errors": 0}

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        for i in range(self.num_workers):
            t = threading.Thread(target=self._worker_loop, name=f"infer-{i}", daemon=True)
            t.start()
            self._workers.append(t)

    def stop(self, timeout: float = 10.0) -> None:
        self._running = False
        for _ in self._workers:
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                self._queue.put(None, timeout=timeout)
        for t in self._workers:
            t.join(timeout=timeout)
        self._workers.clear()

    def submit(self, image_path: Path, part_id: str = "") -> str | None:
        """Enqueue frame; returns job_id or None if queue full (backpressure)."""
        job = FrameJob(
            job_id=uuid.uuid4().hex[:12],
            image_path=image_path,
            part_id=part_id or image_path.stem,
        )
        try:
            self._queue.put(job, block=False)
        except queue.Full:
            self.stats["dropped"] += 1
            return None
        self.stats["submitted"] += 1
        return job.job_id

    def get_result(self, job_id: str, timeout: float = 30.0) -> FrameResult | None:
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            with self._lock:
                if job_id in self._results:
                    return self._results.pop(job_id)
            time.sleep(0.005)
        return None

    def drain_results(self) -> list[FrameResult]:
        with self._lock:
            out = list(self._results.values())
            self._results.clear()
            return out

    def _worker_loop(self) -> None:
        backend = self._backend_factory()
        while self._running:
            try:
                job = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if job is None:
                break
            t0 = time.perf_counter()
            try:
                dets = backend.predict_file(job.image_path)
                latency = (time.perf_counter() - t0) * 1000
                result = FrameResult(
                    job_id=job.job_id,
                    image_path=str(job.image_path),
                    part_id=job.part_id,
                    detections=dets,
                    latency_ms=round(latency, 2),
                    verdict="NG" if dets else "OK",
                )
                self.stats["completed"] += 1
            except Exception as e:
                result = FrameResult(
                    job_id=job.job_id,
                    image_path=str(job.image_path),
                    part_id=job.part_id,
                    detections=[],
                    latency_ms=0,
                    verdict="ERROR",
                    error=str(e),
                )
                self.stats["errors"] += 1
            with self._lock:
                self._results[job.job_id] = result


def simulate_capture(
    pipeline: PipelineQueue,
    image_paths: list[Path],
    *,
    fps: float = 5.0,
    loops: int = 1,
    parts: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Simulate camera pushing frames at fixed rate."""
    pipeline.start()
    interval = 1.0 / max(fps, 0.1)
    pending: list[str] = []
    t_start = time.perf_counter()

    items = parts or [{"image": str(p), "part_id": p.stem} for p in image_paths]

    for _ in range(loops):
        for item in items:
            img = Path(item["image"])
            job_id = pipeline.submit(img, part_id=item.get("part_id", img.stem))
            if job_id:
                pending.append(job_id)
            time.sleep(interval)

    results: list[FrameResult] = []
    for jid in pending:
        r = pipeline.get_result(jid, timeout=60.0)
        if r:
            results.append(r)

    pipeline.stop()
    elapsed = time.perf_counter() - t_start
    latencies = [r.latency_ms for r in results if r.latency_ms > 0]
    return {
        "frames": len(pending),
        "completed": len(results),
        "elapsed_s": round(elapsed, 2),
        "throughput_fps": round(len(results) / elapsed, 2) if elapsed > 0 else 0,
        "latency_mean_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0,
        "stats": dict(pipeline.stats),
        "results": results,
    }
