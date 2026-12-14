"""Persist closed live tracklets without writing SQLite on the inference thread.

The live worker already computes camera-local track ids.  This recorder turns
those ids into bounded tracklet segments and hands *closed* segments to a
dedicated storage thread, which writes them through
:class:`~ingrav.capabilities.tracking.journal.TrackletJournal`.

Rules kept from Module 03:

* the inference thread only updates in-memory state and enqueues a small job;
* one worker owns the SQLite write;
* the queue is bounded; overflow is counted and dropped, never raised into
  detection;
* a database failure is logged and counted, and the camera keeps running;
* a tracker reset closes the camera's open tracklets so a reused local id can
  never merge two visits.

The recorder is not a global identity service: it persists camera-local
segments only.  Cross-camera association consumes them separately.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone

from ingrav.capabilities.tracking.association import VehicleTracklet
from ingrav.capabilities.tracking.health import ClockMonitor
from ingrav.capabilities.tracking.iou import TrackedDetection
from ingrav.capabilities.tracking.journal import TrackletJournal
from ingrav.capabilities.tracking.tracklets import TrackletBuilder, TrackletBuilderSettings
from ingrav.foundation.video_source.manager import FramePacket

LOGGER = logging.getLogger(__name__)

_DEFAULT_QUEUE_SIZE = 64
_DEFAULT_CLOSE_AFTER_S = 4.0
_DEFAULT_MAX_OPEN = 200
_DEFAULT_MAX_HISTORY = 500
_ERROR_LIMIT = 300


@dataclass(frozen=True, slots=True)
class _TrackletJob:
    camera_id: str
    tracklets: tuple[VehicleTracklet, ...]


class TrackletRecorder:
    """Feed tracked detections in, persist closed tracklets asynchronously."""

    def __init__(
        self,
        journal: TrackletJournal,
        *,
        queue_size: int = _DEFAULT_QUEUE_SIZE,
        on_closed: Callable[[tuple[VehicleTracklet, ...]], None] | None = None,
    ) -> None:
        if queue_size < 1:
            raise ValueError("queue_size must be >= 1")
        self._journal = journal
        self._on_closed = on_closed
        self._clock = ClockMonitor()
        self._lock = threading.Lock()
        self._builders: dict[str, TrackletBuilder] = {}
        self._queue: queue.Queue[_TrackletJob | None] = queue.Queue(maxsize=queue_size)
        self._stopping = threading.Event()
        self._finished = threading.Event()
        self._done = threading.Event()
        self._pending = 0
        self._closed = 0
        self._written = 0
        self._failed = 0
        self._dropped = 0
        self._last_error: str | None = None
        self._worker = threading.Thread(
            target=self._run,
            name="tracklet-storage",
            daemon=True,
        )
        self._worker.start()

    # -- camera lifecycle ---------------------------------------------
    def register_camera(
        self,
        camera_id: str,
        *,
        close_after_s: float = _DEFAULT_CLOSE_AFTER_S,
        max_open: int = _DEFAULT_MAX_OPEN,
        max_history: int = _DEFAULT_MAX_HISTORY,
    ) -> None:
        """Create the bounded builder for one camera before workers start."""
        if not camera_id.strip():
            raise ValueError("camera_id must not be blank")
        builder = TrackletBuilder(
            TrackletBuilderSettings(
                close_after_s=close_after_s,
                max_open=max_open,
                max_history=max_history,
            )
        )
        with self._lock:
            self._builders[camera_id] = builder

    def reset_camera(self, camera_id: str) -> None:
        """Close one camera's open tracklets after its tracker reset."""
        builder = self._builder(camera_id)
        self._submit(builder.flush_camera(camera_id))

    # -- inference-thread entry point ---------------------------------
    def accept(
        self,
        camera_id: str,
        packet: FramePacket,
        tracked: tuple[TrackedDetection, ...] | list[TrackedDetection],
    ) -> None:
        """Add one sampled frame; enqueue any tracklets closed by it."""
        if self._finished.is_set():
            return
        with self._lock:
            self._clock.observe(camera_id, packet.captured_wall, now=datetime.now(timezone.utc))
        builder = self._builder(camera_id)
        closed = builder.observe(camera_id, tracked, packet.captured_wall)
        self._submit(closed)

    # -- shutdown and health ------------------------------------------
    def flush(self) -> None:
        """Close every open tracklet across cameras and enqueue them."""
        builders = self._snapshot_builders()
        for builder in builders:
            self._submit(builder.flush())

    def finish(self, timeout: float = 5.0) -> None:
        """Flush open tracklets, drain the queue and stop the worker."""
        if self._finished.is_set():
            return
        self.flush()
        self._finished.set()
        self._stopping.set()
        while True:
            try:
                self._queue.put(None, timeout=0.5)
                break
            except queue.Full:  # pragma: no cover - drain is fast
                continue
        if self._worker.is_alive():
            self._done.wait(timeout=timeout)

    def wait_idle(self, timeout: float = 5.0) -> bool:
        """Block until queued tracklet jobs are processed; for tests/shutdown."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                pending = self._pending
            if pending == 0 and self._queue.empty():
                return True
            time.sleep(0.01)
        return False

    def health(self) -> dict[str, object]:
        """Counts for the health endpoint; no identity or plate values."""
        with self._lock:
            open_tracks = sum(builder.open_count for builder in self._builders.values())
            clocks = self._clock.all_health()
            result: dict[str, object] = {
                "enabled": True,
                "queue_depth": self._queue.qsize(),
                "queue_dropped": self._dropped,
                "closed": self._closed,
                "written": self._written,
                "failed": self._failed,
                "open_tracks": open_tracks,
                "last_error": self._last_error,
                "clock": {
                    # Host capture time is not proof of camera clock sync.
                    "synchronised": "UNKNOWN",
                    "anomalies": sum(item.anomalies for item in clocks),
                    "cameras": {
                        item.camera_id: {
                            "observations": item.observations,
                            "anomalies": item.anomalies,
                            "backwards": item.backwards,
                            "future": item.future,
                        }
                        for item in clocks
                    },
                },
            }
        if not self._finished.is_set():
            try:
                result["stored"] = self._journal.count()
            except Exception as exc:
                result.update({"ok": False, "error": type(exc).__name__})
        return result

    # -- worker -------------------------------------------------------
    def _run(self) -> None:
        try:
            while True:
                job = self._queue.get()
                try:
                    if job is None:
                        return
                    self._write(job)
                finally:
                    self._queue.task_done()
                    if job is not None:
                        with self._lock:
                            self._pending -= 1
        finally:
            self._done.set()

    def _write(self, job: _TrackletJob) -> None:
        if not job.tracklets:
            return
        try:
            written = self._journal.record(job.tracklets)
        except Exception as exc:
            with self._lock:
                self._failed += 1
                self._last_error = f"{type(exc).__name__}: {exc}"[:_ERROR_LIMIT]
            LOGGER.error(
                "Tracklet persistence failed: camera=%s count=%d error=%s",
                job.camera_id,
                len(job.tracklets),
                exc,
            )
            return
        with self._lock:
            self._written += written
        if self._on_closed is not None:
            try:
                self._on_closed(job.tracklets)
            except Exception as exc:  # fail soft: association is a suggestion
                with self._lock:
                    self._last_error = f"{type(exc).__name__}: {exc}"[:_ERROR_LIMIT]
                LOGGER.error(
                    "Tracklet consumer failed: camera=%s count=%d error=%s",
                    job.camera_id,
                    len(job.tracklets),
                    exc,
                )

    # -- helpers ------------------------------------------------------
    def _builder(self, camera_id: str) -> TrackletBuilder:
        with self._lock:
            builder = self._builders.get(camera_id)
            if builder is None:
                # The engine registers every camera before workers start; this
                # fallback keeps a standalone worker or test honest.
                builder = TrackletBuilder(TrackletBuilderSettings())
                self._builders[camera_id] = builder
            return builder

    def _snapshot_builders(self) -> tuple[TrackletBuilder, ...]:
        with self._lock:
            return tuple(self._builders.values())

    def _submit(self, closed: tuple[VehicleTracklet, ...]) -> None:
        if not closed:
            return
        with self._lock:
            self._closed += len(closed)
            if self._finished.is_set():
                self._dropped += len(closed)
                return
            self._pending += 1
        try:
            self._queue.put_nowait(_TrackletJob(camera_id=closed[0].camera_id, tracklets=closed))
        except queue.Full:
            with self._lock:
                self._pending -= 1
                self._dropped += len(closed)
            LOGGER.warning(
                "Tracklet queue full; closed tracklets were dropped: camera=%s count=%d",
                closed[0].camera_id,
                len(closed),
            )


__all__ = ["TrackletRecorder"]
