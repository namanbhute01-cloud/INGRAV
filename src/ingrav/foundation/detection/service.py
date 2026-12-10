"""One detection service shared by all cameras.

The backend owns one loaded model and processes requests serially, which keeps
GPU/CPU pressure bounded and avoids duplicating weights per camera.  Requests
are handed over through a small bounded queue; a full queue raises instead of
silently dropping a result the caller is waiting for.
"""

from __future__ import annotations

import logging
import queue
import threading
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any

from ingrav.foundation.detection.backends.base import DetectionBackend
from ingrav.foundation.detection.engine import DetectionPipeline, PipelineConfig
from ingrav.foundation.detection.types import DetectionResult, FrameImage

LOGGER = logging.getLogger(__name__)


class DetectionServiceError(RuntimeError):
    """The service is stopped or otherwise cannot accept work."""


class DetectionServiceBusy(DetectionServiceError):
    """The bounded request queue is full."""


@dataclass(frozen=True, slots=True)
class ServiceStats:
    """Counters exposed to the health endpoint."""

    submitted: int
    completed: int
    failed: int
    rejected: int
    queued: int
    running: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "submitted": self.submitted,
            "completed": self.completed,
            "failed": self.failed,
            "rejected": self.rejected,
            "queued": self.queued,
            "running": self.running,
        }


class DetectionService:
    """Serial, bounded inference service around one backend."""

    def __init__(
        self,
        backend: DetectionBackend,
        *,
        config: PipelineConfig | None = None,
        max_queue: int = 2,
        name: str | None = None,
    ) -> None:
        if max_queue <= 0:
            raise ValueError("max_queue must be > 0")
        self._pipeline = DetectionPipeline(backend, config)
        self._max_queue = max_queue
        self._queue: queue.Queue[tuple[FrameImage, Future[DetectionResult]]] = queue.Queue(
            maxsize=max_queue
        )
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._submitted = 0
        self._completed = 0
        self._failed = 0
        self._rejected = 0
        self.name = name or backend.name

    @property
    def backend(self) -> DetectionBackend:
        return self._pipeline.backend

    @property
    def pipeline(self) -> DetectionPipeline:
        return self._pipeline

    @property
    def running(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive() and not self._stop.is_set()

    def start(self, *, warmup: bool = False) -> None:
        """Start the worker thread, optionally loading the model first."""
        if self.running:
            return
        if warmup and not self.backend.loaded:
            self.backend.load()
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run,
            name=f"ingrav-detection-{self.name}",
            daemon=True,
        )
        self._thread.start()

    def submit(self, image: FrameImage) -> Future[DetectionResult]:
        """Queue one frame and return a future for its detection result."""
        if not self.running:
            raise DetectionServiceError("detection service is not running")
        future: Future[DetectionResult] = Future()
        try:
            self._queue.put_nowait((image, future))
        except queue.Full as exc:
            with self._lock:
                self._rejected += 1
            raise DetectionServiceBusy("detection request queue is full") from exc
        with self._lock:
            self._submitted += 1
        return future

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                image, future = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if future.set_running_or_notify_cancel() is False:
                self._queue.task_done()
                continue
            try:
                result = self._pipeline.detect_frame(image)
            except Exception as exc:
                future.set_exception(exc)
                with self._lock:
                    self._failed += 1
                LOGGER.warning("detection request failed: %s", exc)
            else:
                future.set_result(result)
                with self._lock:
                    self._completed += 1
            finally:
                self._queue.task_done()

    def stop(self, *, timeout_s: float = 5.0) -> None:
        """Stop accepting work, fail queued requests and join the worker."""
        if self._thread is None:
            return
        self._stop.set()
        while True:
            try:
                _image, future = self._queue.get_nowait()
            except queue.Empty:
                break
            if not future.done():
                future.set_exception(DetectionServiceError("detection service stopped"))
                with self._lock:
                    self._failed += 1
            self._queue.task_done()
        self._thread.join(timeout=timeout_s)
        self._thread = None

    def stats(self) -> ServiceStats:
        with self._lock:
            return ServiceStats(
                submitted=self._submitted,
                completed=self._completed,
                failed=self._failed,
                rejected=self._rejected,
                queued=self._queue.qsize(),
                running=self.running,
            )

    def __enter__(self) -> DetectionService:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()


__all__ = [
    "DetectionService",
    "DetectionServiceBusy",
    "DetectionServiceError",
    "ServiceStats",
]
