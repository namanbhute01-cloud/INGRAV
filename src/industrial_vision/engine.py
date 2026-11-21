"""Application engine: camera lifecycle, ROI ownership and preview rendering.

The engine owns one :class:`FrameReader` per configured camera and one active
ROI snapshot per camera.  ROI saves are versioned in SQLite and swapped as an
immutable object, so preview and inference readers always see a consistent
configuration.  Detection, tracking and events arrive in later stages.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import timezone
from functools import partial
from pathlib import Path
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from detection_core.detection import DetectionBackend, create_backend
from industrial_vision import __version__
from industrial_vision.camera.frame_reader import (
    FramePacket,
    FrameReader,
    ReaderHealth,
    ReaderState,
)
from industrial_vision.camera.stream import FrameImage, FrameSource, create_source
from industrial_vision.config import AppConfig, CameraConfig, CamerasConfig
from industrial_vision.core.geometry import choose_imgsz, padded_crop
from industrial_vision.detection.evidence import EvidenceStore
from industrial_vision.detection.live import LiveDetectionState, LiveDetectionWorker
from industrial_vision.detection.settings import MonitorConfig
from industrial_vision.detection.tracker import TrackedDetection
from industrial_vision.roi.roi_config import ROIConfig
from industrial_vision.roi.roi_store import ROIState, ROIStore, ROIStoreError

LOGGER = logging.getLogger(__name__)

STAGE = "S3"
JPEG_QUALITY = 70
RAW_JPEG_QUALITY = 85
_PLACEHOLDER_SIZE = (960, 540)
_PLACEHOLDER_QUALITY = 70
_FRAME_BOUNDARY = b"--frame\r\n"


@dataclass(frozen=True, slots=True)
class JpegFrame:
    """An encoded frame plus the metadata exposed as response headers."""

    data: bytes
    seq: int
    age_s: float
    width: int
    height: int


class VisionEngine:
    """Own camera readers and render preview frames for the web layer."""

    def __init__(
        self,
        app_config: AppConfig,
        cameras_config: CamerasConfig,
        *,
        source_factory: Callable[[CameraConfig], FrameSource] | None = None,
        roi_store: ROIStore | None = None,
        backend_factory: Callable[[CameraConfig], DetectionBackend] | None = None,
        evidence_directory: Path | None = None,
    ) -> None:
        self._app_config = app_config
        self._cameras = {camera.id: camera for camera in cameras_config.cameras}
        self._source_factory = source_factory or create_source
        self._backend_factory = backend_factory or _build_backend
        self._roi_store = roi_store
        self._roi_lock = threading.Lock()
        self._evidence_store = EvidenceStore(
            evidence_directory or app_config.data_dir / "detectedstuff"
        )
        self._roi_states: dict[str, ROIState] = {
            camera.id: ROIState(camera_id=camera.id, version=1, roi=camera.default_roi)
            for camera in cameras_config.cameras
        }
        self._monitors: dict[str, MonitorConfig] = {
            camera.id: MonitorConfig(
                classes=camera.detector.classes,
                conf=camera.detector.conf,
            )
            for camera in cameras_config.cameras
        }
        self._readers: dict[str, FrameReader] = {}
        self._workers: dict[str, LiveDetectionWorker] = {}
        self._placeholders: dict[str, bytes] = {}
        self._stop_event = threading.Event()
        self._started_monotonic: float | None = None

    # -- lifecycle -----------------------------------------------------
    def start(self) -> None:
        """Create and start one reader per camera, restoring saved ROIs."""
        if self._started_monotonic is not None:
            return
        self._stop_event.clear()
        self._restore_rois()
        for camera in self._cameras.values():
            self._readers[camera.id] = self._build_reader(camera)
        for reader in self._readers.values():
            reader.start()
        for camera in self._cameras.values():
            if camera.detector.backend != "none":
                self._workers[camera.id] = self._build_worker(camera)
        for worker in self._workers.values():
            worker.start()
        self._started_monotonic = time.monotonic()
        LOGGER.info(
            "Engine started: stage=%s cameras=%s preview=%dx%d@%dfps",
            STAGE,
            ", ".join(self._cameras),
            self._app_config.web.preview_width,
            int(self._app_config.web.preview_width * 9 / 16),
            self._app_config.web.preview_fps,
        )

    def stop(self) -> None:
        """Stop detection workers and camera readers, releasing sources."""
        if self._started_monotonic is None:
            return
        self._stop_event.set()
        for worker in self._workers.values():
            worker.stop()
        self._workers.clear()
        for reader in self._readers.values():
            reader.stop()
        self._readers.clear()
        self._started_monotonic = None
        LOGGER.info("Engine stopped")

    def _build_reader(self, camera: CameraConfig) -> FrameReader:
        source = camera.source
        return FrameReader(
            lambda: self._source_factory(camera),
            source_name=source.masked_source,
            stall_timeout_s=source.stall_timeout_s,
            loop=source.loop,
            pace=source.pace,
        )

    def _build_worker(self, camera: CameraConfig) -> LiveDetectionWorker:
        detector = camera.detector
        return LiveDetectionWorker(
            camera.id,
            self._backend_factory(camera),
            self._readers[camera.id],
            partial(self.roi_state, camera.id),
            partial(self.monitor, camera.id),
            sample_fps=camera.sampling.sample_fps,
            imgsz_min=detector.imgsz_min,
            imgsz_max=detector.imgsz_max,
            evidence_store=self._evidence_store,
        )

    # -- camera API ----------------------------------------------------
    @property
    def stage(self) -> str:
        """Current build stage label."""
        return STAGE

    @property
    def version(self) -> str:
        """Application version."""
        return __version__

    def camera_ids(self) -> list[str]:
        """Configured camera ids in configuration order."""
        return list(self._cameras)

    def camera_config(self, camera_id: str) -> CameraConfig:
        """Return a camera configuration or raise ``KeyError``."""
        return self._cameras[camera_id]

    def reader(self, camera_id: str) -> FrameReader:
        """Return a camera reader or raise ``KeyError``."""
        return self._readers[camera_id]

    def roi(self, camera_id: str) -> ROIConfig:
        """Return the immutable active ROI for a camera."""
        return self.roi_state(camera_id).roi

    def roi_state(self, camera_id: str) -> ROIState:
        """Return the active ROI snapshot (config plus version)."""
        self.camera_config(camera_id)
        with self._roi_lock:
            return self._roi_states[camera_id]

    def apply_roi(self, camera_id: str, roi: ROIConfig) -> ROIState:
        """Persist ``roi`` as a new version and hot-swap the active snapshot."""
        self.camera_config(camera_id)
        frame_w, frame_h = self._frame_size(camera_id)
        if self._roi_store is not None:
            state = self._roi_store.save_new_version(
                camera_id, roi, frame_w=frame_w, frame_h=frame_h
            )
        else:
            with self._roi_lock:
                version = self._roi_states[camera_id].version + 1
            state = ROIState(
                camera_id=camera_id,
                version=version,
                roi=roi,
                frame_w=frame_w,
                frame_h=frame_h,
            )
        with self._roi_lock:
            self._roi_states[camera_id] = state
        LOGGER.info(
            "ROI applied: camera=%s version=%d enabled=%s zone=(%.3f,%.3f,%.3f,%.3f)",
            camera_id,
            state.version,
            state.roi.enabled,
            state.roi.x,
            state.roi.y,
            state.roi.w,
            state.roi.h,
        )
        return state

    def reset_roi(self, camera_id: str) -> ROIState:
        """Restore and persist the default ROI from ``cameras.yaml``."""
        camera = self.camera_config(camera_id)
        return self.apply_roi(camera_id, camera.default_roi)

    def set_armed(self, camera_id: str, enabled: bool) -> ROIState:
        """Arm or disarm detection, persisting the state when it changes."""
        camera = self.camera_config(camera_id)
        current = self.roi_state(camera_id)
        if current.roi.enabled == enabled:
            return current
        if self._roi_store is not None:
            frame_w, frame_h = self._frame_size(camera_id)
            state = self._roi_store.set_enabled(
                camera_id,
                enabled,
                fallback=camera.default_roi,
                frame_w=frame_w,
                frame_h=frame_h,
            )
        else:
            state = ROIState(
                camera_id=camera_id,
                version=current.version + 1,
                roi=current.roi.model_copy(update={"enabled": enabled}),
                frame_w=current.frame_w,
                frame_h=current.frame_h,
            )
        with self._roi_lock:
            self._roi_states[camera_id] = state
        LOGGER.info(
            "Detection %s: camera=%s version=%d",
            "armed" if enabled else "disarmed",
            camera_id,
            state.version,
        )
        return state

    # -- monitoring policy --------------------------------------------
    def monitor(self, camera_id: str) -> MonitorConfig:
        """Return the operator's current monitored classes and score floor."""
        self.camera_config(camera_id)
        with self._roi_lock:
            return self._monitors[camera_id]

    def set_monitor(self, camera_id: str, monitor: MonitorConfig) -> MonitorConfig:
        """Persist a monitoring policy and hot-apply it to the live worker."""
        self.camera_config(camera_id)
        if self._roi_store is not None:
            self._roi_store.save_monitor(camera_id, monitor)
        with self._roi_lock:
            self._monitors[camera_id] = monitor
        LOGGER.info(
            "Monitoring policy applied: camera=%s classes=%s conf=%.2f",
            camera_id,
            ",".join(monitor.classes) if monitor.classes else "<all>",
            monitor.conf,
        )
        return monitor

    # -- live detection -----------------------------------------------
    def detection_state(self, camera_id: str) -> LiveDetectionState:
        """Return the newest detection snapshot for a camera."""
        self.camera_config(camera_id)
        worker = self._workers.get(camera_id)
        if worker is None:
            return LiveDetectionState(
                camera_id=camera_id,
                status="disabled",
                backend=self._cameras[camera_id].detector.backend,
            )
        return worker.latest()

    def _restore_rois(self) -> None:
        """Load saved ROIs and monitoring policies, seeding defaults."""
        if self._roi_store is None:
            return
        for camera in self._cameras.values():
            try:
                self._roi_store.register_camera(camera.id, camera.name, camera.source.masked_source)
                state = self._roi_store.get_active(camera.id)
                if state is None:
                    state = self._roi_store.save_new_version(camera.id, camera.default_roi)
                monitor = self._roi_store.get_monitor(camera.id)
            except ROIStoreError as exc:
                LOGGER.error(
                    "ROI store unavailable for camera=%s; using config default: %s",
                    camera.id,
                    exc,
                )
                continue
            with self._roi_lock:
                self._roi_states[camera.id] = state
                if monitor is not None:
                    self._monitors[camera.id] = monitor

    def _frame_size(self, camera_id: str) -> tuple[int | None, int | None]:
        health = self._reader_health(camera_id)
        width = health["width"]
        height = health["height"]
        return (
            width if isinstance(width, int) else None,
            height if isinstance(height, int) else None,
        )

    def camera_list(self) -> list[dict[str, object]]:
        """Describe cameras, connection state and live detection status."""
        result: list[dict[str, object]] = []
        for camera_id, camera in self._cameras.items():
            health = self._reader_health(camera_id)
            state = self.roi_state(camera_id)
            roi = state.roi
            imgsz: int | None = None
            width = health["width"]
            height = health["height"]
            if isinstance(width, int) and isinstance(height, int):
                crop = padded_crop(roi.to_pixels(width, height), width, height, roi.pad_pct)
                imgsz = choose_imgsz(crop, camera.detector.imgsz_min, camera.detector.imgsz_max)
            detection = self.detection_state(camera_id)
            result.append(
                {
                    "id": camera_id,
                    "name": camera.name,
                    "state": health["state"],
                    "connected": health["connected"],
                    "source": health["source"],
                    "fps": health["fps"],
                    "width": health["width"],
                    "height": health["height"],
                    "stream_url": f"/stream/{camera_id}.mjpg",
                    "frame_url": f"/api/frame/{camera_id}.jpg",
                    "detection": detection.status,
                    "detection_note": _detection_note(camera, detection),
                    "detections": detection.to_dict(),
                    "monitor": self.monitor(camera_id).model_dump(mode="json"),
                    "roi": roi.model_dump(mode="json"),
                    "roi_version": state.version,
                    "roi_imgsz": imgsz,
                }
            )
        return result

    def health(self) -> dict[str, object]:
        """Return engine, detector and per-camera health."""
        cameras = {camera_id: self._reader_health(camera_id) for camera_id in self._cameras}
        connected = all(bool(item["connected"]) for item in cameras.values())
        errors = [item["last_error"] for item in cameras.values() if item["last_error"] is not None]
        detection = {
            camera_id: self.detection_state(camera_id).to_dict() for camera_id in self._cameras
        }
        backends = sorted({worker.backend.name for worker in self._workers.values()})
        detector_errors = [
            f"{camera_id}: {state['error']}"
            for camera_id, state in detection.items()
            if state["error"] is not None
        ]
        return {
            "status": "ok" if connected else "degraded",
            "version": self.version,
            "stage": self.stage,
            "uptime_s": (
                round(time.monotonic() - self._started_monotonic, 1)
                if self._started_monotonic is not None
                else 0.0
            ),
            "detector": {
                "available": bool(self._workers),
                "backends": backends,
                "note": _health_note(self._cameras, self._workers),
            },
            "detection": detection,
            "cameras": cameras,
            "errors": errors + detector_errors,
        }

    def _reader_health(self, camera_id: str) -> dict[str, object]:
        reader = self._readers.get(camera_id)
        if reader is None:
            return ReaderHealth(
                state=ReaderState.STOPPED,
                connected=False,
                source=self._cameras[camera_id].source.masked_source,
                fps=0.0,
                width=None,
                height=None,
                frames_captured=0,
                frames_decoded=0,
                frames_dropped=0,
                reconnect_attempts=0,
                last_error="engine not started",
                last_frame_age_s=None,
                uptime_s=0.0,
            ).to_dict()
        return reader.health().to_dict()

    # -- frames --------------------------------------------------------
    def latest_packet(self, camera_id: str, *, timeout_s: float = 0.0) -> FramePacket | None:
        """Return the newest captured frame for a camera."""
        reader = self.reader(camera_id)
        return reader.latest_frame(timeout_s=timeout_s)

    def frame_jpeg(self, camera_id: str) -> JpegFrame | None:
        """Encode the latest raw frame at full resolution."""
        packet = self.latest_packet(camera_id)
        if packet is None:
            return None
        data = _encode_jpeg(packet.frame, RAW_JPEG_QUALITY)
        height, width = packet.frame.shape[:2]
        return JpegFrame(data=data, seq=packet.seq, age_s=packet.age_s, width=width, height=height)

    def preview_jpeg(self, camera_id: str, packet: FramePacket, *, overlay: bool = True) -> bytes:
        """Downscale one packet, annotating ROI, crop and live detections."""
        if overlay:
            roi = self.roi(camera_id)
            detection = self.detection_state(camera_id)
            tracked: tuple[TrackedDetection, ...] = ()
            if roi.enabled and detection.status == "running":
                tracked = detection.detections
            frame = packet.frame.copy()
            _draw_overlay(frame, self._cameras[camera_id], roi, packet, tracked, detection)
        else:
            frame = packet.frame
        return _encode_jpeg(frame, JPEG_QUALITY, self._app_config.web.preview_width)

    def placeholder_jpeg(self, camera_id: str, message: str = "Waiting for video...") -> bytes:
        """Return a dark placeholder frame used before the first capture."""
        is_default = message == "Waiting for video..."
        cached = self._placeholders.get(camera_id)
        if cached is not None and is_default:
            return cached
        width, height = _PLACEHOLDER_SIZE
        image = np.full((height, width, 3), (18, 22, 30), dtype=np.uint8)
        cv2.putText(
            image,
            self._cameras[camera_id].name,
            (48, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (235, 235, 235),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            message,
            (48, 215),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (150, 180, 220),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            f"{camera_id}  |  {self._cameras[camera_id].source.type}",
            (48, height - 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (130, 140, 155),
            1,
            cv2.LINE_AA,
        )
        data = _encode_jpeg(image, _PLACEHOLDER_QUALITY)
        if is_default:
            self._placeholders[camera_id] = data
        return data

    def mjpeg_stream(self, camera_id: str, *, overlay: bool = True) -> Iterator[bytes]:
        """Yield a paced multipart MJPEG stream for the preview UI.

        ``overlay=False`` is used while the operator edits the ROI so the
        server-drawn zone does not double up with the canvas editor.
        """
        reader = self.reader(camera_id)
        period = 1.0 / self._app_config.web.preview_fps
        last_seq = -1
        last_jpeg: bytes | None = None
        next_tick = time.monotonic()

        while not self._stop_event.is_set():
            now = time.monotonic()
            wait_s = max(0.0, next_tick - now)
            packet = reader.latest_frame(
                timeout_s=wait_s if wait_s > 0 else 0.0,
                after_seq=last_seq if last_seq >= 0 else None,
            )
            if packet is not None:
                last_seq = packet.seq
                last_jpeg = self.preview_jpeg(camera_id, packet, overlay=overlay)

            if last_jpeg is None:
                last_jpeg = self.placeholder_jpeg(camera_id)

            yield (
                _FRAME_BOUNDARY
                + b"Content-Type: image/jpeg\r\nContent-Length: "
                + str(len(last_jpeg)).encode("ascii")
                + b"\r\n\r\n"
                + last_jpeg
                + b"\r\n"
            )

            next_tick += period
            now = time.monotonic()
            if next_tick > now and self._stop_event.wait(next_tick - now):
                return


def _build_backend(camera: CameraConfig) -> DetectionBackend:
    """Create the configured backend for one camera.

    Mirage is open-vocabulary, so the live backend keeps every label it sees
    and the worker applies the operator's current monitoring policy.  YOLO is
    closed-vocabulary and receives the configured classes directly.
    """
    detector = camera.detector
    backend = detector.backend
    if backend == "none":
        raise ValueError("cannot build a backend when detector.backend is 'none'")
    if backend == "mirage":
        return create_backend(
            "mirage",
            classes=(),
            conf=detector.conf,
            imgsz=detector.imgsz_max,
        )
    return create_backend(
        backend,
        model=detector.model,
        classes=tuple(detector.classes),
        conf=detector.conf,
        imgsz=detector.imgsz_max,
        device=detector.device,
    )


def _detection_note(camera: CameraConfig, state: LiveDetectionState) -> str:
    if camera.detector.backend == "none":
        return "Detection is disabled for this camera."
    if state.status == "running":
        return f"{state.backend} is running on the padded ROI crop."
    if state.error:
        return f"{state.backend} {state.status}: {state.error}"
    return f"{state.backend} {state.status}."


def _health_note(
    cameras: dict[str, CameraConfig],
    workers: dict[str, LiveDetectionWorker],
) -> str:
    if not workers:
        return "No detection backend is enabled."
    names = sorted({worker.backend.name for worker in workers.values()})
    disabled = sum(1 for camera in cameras.values() if camera.detector.backend == "none")
    note = f"Live detection: {', '.join(names)} on the padded ROI crop."
    if disabled:
        note += f" {disabled} camera(s) disabled."
    return note


def _draw_overlay(
    frame: FrameImage,
    camera: CameraConfig,
    roi: ROIConfig,
    packet: FramePacket,
    detections: tuple[TrackedDetection, ...] = (),
    detection: LiveDetectionState | None = None,
) -> None:
    height, width = frame.shape[:2]
    if width <= 0 or height <= 0:
        return
    zone = roi.to_pixels(width, height)
    crop = padded_crop(zone, width, height, roi.pad_pct)
    imgsz = choose_imgsz(crop, camera.detector.imgsz_min, camera.detector.imgsz_max)

    thickness = max(1, round(width / 640))
    font_scale = max(0.45, min(1.5, width / 1280))
    cv2.rectangle(frame, (crop.x0, crop.y0), (crop.x1, crop.y1), (0, 170, 255), thickness)
    cv2.rectangle(frame, (zone.x0, zone.y0), (zone.x1, zone.y1), (60, 220, 60), thickness)

    label = f"{camera.id} | seq {packet.seq} | ROI {zone.w}x{zone.h} | imgsz {imgsz}"
    text_y = max(crop.y0 - 10, 24)
    _draw_label(frame, label, (max(crop.x0, 8), text_y), font_scale, (255, 255, 255))

    if detection is not None:
        _draw_detection_summary(frame, detection, width, font_scale)
    for tracked in detections:
        _draw_detection(frame, tracked, width, height, font_scale)

    state = f"{packet.captured_wall.astimezone(timezone.utc).isoformat(timespec='seconds')}"
    _draw_label(frame, state, (8, height - 12), font_scale * 0.8, (210, 220, 230))


_DETECTION_COLORS: dict[str, tuple[int, int, int]] = {
    "truck": (255, 0, 0),
    "bus": (0, 255, 0),
    "car": (0, 0, 255),
    "motorcycle": (0, 255, 255),
}


def _draw_detection(
    frame: FrameImage,
    tracked: TrackedDetection,
    width: int,
    height: int,
    font_scale: float,
) -> None:
    detection = tracked.detection
    box = detection.box
    x0 = min(max(box.x0, 0), width - 1)
    y0 = min(max(box.y0, 0), height - 1)
    x1 = min(max(box.x1, 0), width - 1)
    y1 = min(max(box.y1, 0), height - 1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    color = _DETECTION_COLORS.get(detection.class_name, (0, 200, 255))
    thickness = max(2, round(width / 480))
    cv2.rectangle(frame, (x0, y0), (x1, y1), color, thickness)
    text = f"#{tracked.track_id} {detection.class_name} {detection.conf:.2f}"
    _draw_label(frame, text, (x0, max(y0 - 4, 18)), font_scale * 0.85, color)


def _draw_detection_summary(
    frame: FrameImage,
    detection: LiveDetectionState,
    width: int,
    font_scale: float,
) -> None:
    age = detection.age_s
    parts = [detection.backend.upper(), detection.status]
    if detection.status == "running":
        parts.append(f"{len(detection.detections)} tracked")
    if detection.latency_ms is not None:
        parts.append(f"{detection.latency_ms / 1000.0:.1f}s inference")
    if age is not None:
        parts.append(f"{age:.0f}s ago")
    text = " | ".join(parts)
    (text_w, _text_h), _baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.85, 1
    )
    x = max(8, width - text_w - 16)
    _draw_label(frame, text, (x, 24), font_scale * 0.85, (235, 235, 235))


def _draw_label(
    frame: FrameImage,
    text: str,
    origin: tuple[int, int],
    scale: float,
    color: tuple[int, int, int],
) -> None:
    (text_w, text_h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = origin
    top = max(0, y - text_h - baseline - 4)
    right = min(frame.shape[1], x + text_w + 8)
    cv2.rectangle(frame, (max(0, x - 4), top), (right, y + baseline), (12, 16, 22), -1)
    cv2.putText(
        frame,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        1,
        cv2.LINE_AA,
    )


def _encode_jpeg(frame: FrameImage, quality: int, max_width: int | None = None) -> bytes:
    image: NDArray[np.uint8] = frame
    if max_width is not None and image.shape[1] > max_width:
        ratio = max_width / image.shape[1]
        new_size = (max_width, max(1, round(image.shape[0] * ratio)))
        image = cast(FrameImage, cv2.resize(image, new_size, interpolation=cv2.INTER_AREA))
    ok, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buffer.tobytes()
