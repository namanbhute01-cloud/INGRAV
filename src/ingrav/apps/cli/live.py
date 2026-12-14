"""Asynchronous live detection on the padded ROI.

The preview stream must stay responsive even when the detector is slow.  This
worker keeps one latest-result slot, consumes the newest camera frame, runs the
backend only on the ROI crop, filters the result against the operator's
monitoring policy, and tracks boxes across updates.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, cast

from ingrav.capabilities.tracking.base import LocalTracker
from ingrav.capabilities.tracking.iou import IouTracker, TrackedDetection
from ingrav.contracts.types import PRect
from ingrav.foundation.detection.backends import DetectionBackend, canonical_class
from ingrav.foundation.detection.engine import DetectionPipeline, PipelineConfig
from ingrav.foundation.detection.settings import MonitorConfig
from ingrav.foundation.detection.types import Detection
from ingrav.foundation.detection.types import ROIConfig as CoreROIConfig
from ingrav.foundation.storage.roi_store import ROIState
from ingrav.foundation.video_source.manager import FramePacket, FrameReader

LOGGER = logging.getLogger(__name__)

_ERROR_LIMIT = 300


@dataclass(frozen=True, slots=True)
class LiveDetectionState:
    """Immutable snapshot published by the detection worker."""

    camera_id: str
    status: str
    backend: str
    detections: tuple[TrackedDetection, ...] = ()
    latency_ms: float | None = None
    imgsz: int | None = None
    crop_box: PRect | None = None
    frame_seq: int | None = None
    error: str | None = None
    updated_monotonic: float | None = None

    @property
    def age_s(self) -> float | None:
        """Seconds since this snapshot was published."""
        if self.updated_monotonic is None:
            return None
        return max(0.0, time.monotonic() - self.updated_monotonic)

    def to_dict(self) -> dict[str, object]:
        """JSON-serialisable snapshot for the camera API."""
        age = self.age_s
        return {
            "status": self.status,
            "backend": self.backend,
            "age_s": round(age, 2) if age is not None else None,
            "latency_ms": round(self.latency_ms, 1) if self.latency_ms is not None else None,
            "imgsz": self.imgsz,
            "frame_seq": self.frame_seq,
            "crop_box": (
                [self.crop_box.x0, self.crop_box.y0, self.crop_box.x1, self.crop_box.y1]
                if self.crop_box is not None
                else None
            ),
            "error": self.error,
            "detections": [
                {
                    "track_id": item.track_id,
                    "class_name": item.detection.class_name,
                    "raw_name": item.detection.raw_name,
                    "conf": round(item.detection.conf, 4),
                    "box": [
                        item.detection.box.x0,
                        item.detection.box.y0,
                        item.detection.box.x1,
                        item.detection.box.y1,
                    ],
                }
                for item in self.detections
            ],
        }


def filter_detections(
    detections: tuple[Detection, ...] | list[Detection],
    monitor: MonitorConfig,
) -> list[Detection]:
    """Apply the operator's class and confidence policy to raw detections."""
    kept: list[Detection] = []
    for detection in detections:
        if detection.conf < monitor.conf:
            continue
        raw_name = detection.raw_name or detection.class_name
        canonical = canonical_class(raw_name, tuple(monitor.classes))
        if canonical is None:
            continue
        if canonical != detection.class_name or raw_name != detection.raw_name:
            detection = replace(
                detection,
                class_name=canonical,
                raw_name=raw_name,
            )
        kept.append(detection)
    return kept


class LiveDetectionWorker:
    """Run one backend asynchronously over the newest ROI crop."""

    def __init__(
        self,
        camera_id: str,
        backend: DetectionBackend,
        reader: FrameReader,
        roi_state: Callable[[], ROIState],
        monitor_config: Callable[[], MonitorConfig],
        *,
        sample_fps: float = 5.0,
        imgsz_min: int = 320,
        imgsz_max: int = 960,
        tracker: LocalTracker | None = None,
        result_callback: Callable[[str, FramePacket, tuple[TrackedDetection, ...]], None]
        | None = None,
        reset_callback: Callable[[str], None] | None = None,
    ) -> None:
        if sample_fps <= 0.0:
            raise ValueError("sample_fps must be > 0")
        self._camera_id = camera_id
        self._backend = backend
        self._reader = reader
        self._roi_state = roi_state
        self._monitor_config = monitor_config
        self._sample_fps = sample_fps
        self._imgsz_min = imgsz_min
        self._imgsz_max = imgsz_max
        self._tracker = tracker or IouTracker()
        self._result_callback = result_callback
        self._reset_callback = reset_callback
        self._state_lock = threading.Lock()
        self._state = LiveDetectionState(
            camera_id=camera_id,
            status="starting",
            backend=backend.name,
            updated_monotonic=time.monotonic(),
        )
        self._stop_event = threading.Event()
        self._reset_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_error: str | None = None

    @property
    def backend(self) -> DetectionBackend:
        """The owned detection backend."""
        return self._backend

    @property
    def camera_id(self) -> str:
        """Camera id this worker serves."""
        return self._camera_id

    def latest(self) -> LiveDetectionState:
        """Return the most recent immutable result snapshot."""
        with self._state_lock:
            return self._state

    def reset(self) -> None:
        """Clear the tracker and any displayed result before the next update."""
        self._reset_event.set()
        self._publish(
            status="starting",
            detections=(),
            latency_ms=None,
            imgsz=None,
            crop_box=None,
            frame_seq=None,
            error=None,
        )

    def start(self) -> None:
        """Start the worker thread.  Calling twice is harmless."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name=f"detect-{self._camera_id}",
            daemon=True,
        )
        self._thread.start()
        LOGGER.info(
            "Detection worker started: camera=%s backend=%s", self._camera_id, self._backend.name
        )

    def stop(self, timeout_s: float = 2.0) -> bool:
        """Signal the worker to stop and unload when the thread has exited."""
        self._stop_event.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout_s)
            if thread.is_alive():
                LOGGER.warning(
                    "Detection worker did not stop within %.1fs: camera=%s",
                    timeout_s,
                    self._camera_id,
                )
                return False
        self._thread = None
        try:
            self._backend.unload()
        except Exception:
            LOGGER.exception("Detection backend unload failed: camera=%s", self._camera_id)
        self._publish(
            status="stopped",
            detections=(),
            latency_ms=None,
            imgsz=None,
            crop_box=None,
            frame_seq=None,
            error=None,
        )
        LOGGER.info("Detection worker stopped: camera=%s", self._camera_id)
        return True

    # -- worker loop ---------------------------------------------------
    def _run(self) -> None:
        period = 1.0 / self._sample_fps
        last_seq: int | None = None
        roi_version: int | None = None
        monitor_key: tuple[tuple[str, ...], float] | None = None

        while not self._stop_event.is_set():
            if self._reset_event.is_set():
                self._reset_event.clear()
                self._reset_tracker()
                roi_version = None
                monitor_key = None
                self._publish(status="starting", detections=(), error=None)

            state = self._roi_state()
            if not state.roi.enabled:
                if self.latest().status != "disarmed":
                    self._reset_tracker()
                    self._publish(
                        status="disarmed",
                        detections=(),
                        latency_ms=None,
                        imgsz=None,
                        crop_box=None,
                        frame_seq=None,
                        error=None,
                    )
                self._stop_event.wait(0.25)
                continue

            monitor = self._monitor_config()
            key = (tuple(monitor.classes), monitor.conf)
            if monitor_key is not None and key != monitor_key:
                self._reset_tracker()
            monitor_key = key

            if roi_version is not None and state.version != roi_version:
                self._reset_tracker()
            roi_version = state.version

            packet = self._reader.latest_frame(timeout_s=0.5, after_seq=last_seq)
            if packet is None:
                continue
            last_seq = packet.seq

            if not self._backend.loaded:
                self._publish(
                    status="loading",
                    detections=(),
                    latency_ms=None,
                    imgsz=None,
                    crop_box=None,
                    frame_seq=None,
                    error=None,
                )
                try:
                    self._backend.load()
                except Exception as exc:
                    if self._stop_event.is_set():
                        return
                    self._record_error("load", exc)
                    self._stop_event.wait(5.0)
                    continue
                if self._stop_event.is_set():
                    return

            pipeline = DetectionPipeline(
                self._backend,
                PipelineConfig(
                    roi=CoreROIConfig(
                        x=state.roi.x,
                        y=state.roi.y,
                        w=state.roi.w,
                        h=state.roi.h,
                        pad_pct=state.roi.pad_pct,
                    ),
                    imgsz_min=self._imgsz_min,
                    imgsz_max=self._imgsz_max,
                ),
            )
            started = time.monotonic()
            try:
                result = pipeline.detect_frame(packet.frame)
            except Exception as exc:
                if self._stop_event.is_set():
                    return
                self._record_error("detect", exc)
                self._stop_event.wait(2.0)
                continue

            if self._stop_event.is_set():
                return
            if self._reset_event.is_set():
                self._reset_event.clear()
                self._reset_tracker()
                roi_version = None
                monitor_key = None
                self._publish(status="starting", detections=(), error=None)
                continue

            current_state = self._roi_state()
            if current_state.version != roi_version or not current_state.roi.enabled:
                self._reset_tracker()
                roi_version = current_state.version
                if not current_state.roi.enabled:
                    self._publish(
                        status="disarmed",
                        detections=(),
                        latency_ms=None,
                        imgsz=None,
                        crop_box=None,
                        frame_seq=None,
                        error=None,
                    )
                else:
                    self._publish(
                        status="starting",
                        detections=(),
                        latency_ms=None,
                        imgsz=None,
                        crop_box=None,
                        frame_seq=None,
                        error=None,
                    )
                continue

            current_monitor = self._monitor_config()
            filtered = filter_detections(result.detections, current_monitor)
            tracked = self._tracker.update(filtered, now_s=time.monotonic())
            self._last_error = None
            self._publish(
                status="running",
                detections=tracked,
                latency_ms=result.latency_ms,
                imgsz=result.imgsz,
                crop_box=result.crop_box,
                frame_seq=packet.seq,
                error=None,
            )
            if self._result_callback is not None:
                self._result_callback(self._camera_id, packet, tracked)

            elapsed = time.monotonic() - started
            wait_s = period - elapsed
            if wait_s > 0.0:
                self._stop_event.wait(wait_s)

    # -- helpers -------------------------------------------------------
    def _reset_tracker(self) -> None:
        """Reset local tracks and close their tracklets via the callback."""
        self._tracker.reset()
        if self._reset_callback is not None:
            try:
                self._reset_callback(self._camera_id)
            except Exception:  # fail soft: storage must not stop detection
                LOGGER.exception("Tracker reset callback failed: camera=%s", self._camera_id)

    def _publish(self, **changes: object) -> None:
        with self._state_lock:
            updated = replace(
                self._state,
                updated_monotonic=time.monotonic(),
                **cast(Any, changes),
            )
            self._state = updated

    def _record_error(self, phase: str, exc: BaseException) -> None:
        message = f"{phase}: {exc}"[:_ERROR_LIMIT]
        if message != self._last_error:
            LOGGER.error(
                "Detection %s failed: camera=%s backend=%s error=%s",
                phase,
                self._camera_id,
                self._backend.name,
                message,
            )
            self._last_error = message
        self._publish(
            status="error",
            detections=(),
            latency_ms=None,
            imgsz=None,
            crop_box=None,
            frame_seq=None,
            error=message,
        )
