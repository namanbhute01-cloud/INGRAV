"""Bounded live ANPR worker fed by the application detection layer."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, replace
from datetime import datetime, timezone, tzinfo
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from ingrav.capabilities.anpr.aggregate.aggregator import ConsensusPolicy
from ingrav.capabilities.anpr.association import AssociationPolicy
from ingrav.capabilities.anpr.detect.base import PlateDetector
from ingrav.capabilities.anpr.ocr.base import PlateOcr
from ingrav.capabilities.anpr.pipeline import AnprPipeline, PipelineStats
from ingrav.capabilities.anpr.preprocess.plate import PreprocessConfig
from ingrav.capabilities.anpr.quality.gate import QualityThresholds
from ingrav.capabilities.anpr.scheduler import SchedulePolicy
from ingrav.capabilities.anpr.search.region import SearchPolicy
from ingrav.capabilities.anpr.service import AnprService
from ingrav.capabilities.anpr.store import PlateStore
from ingrav.capabilities.anpr.text.state_codes import load_state_codes
from ingrav.contracts.types import (
    FrameRef,
    PlateReading,
    PlateRecord,
    PlateStatus,
    PRect,
    TrackedVehicle,
)
from ingrav.runtime.bus import EventBus

LOGGER = logging.getLogger(__name__)

_JPEG_QUALITY = 90


def _iso(value: datetime) -> str:
    """Timezone-aware UTC ISO-8601 with milliseconds for API payloads."""
    return value.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


@dataclass(frozen=True, slots=True)
class AnprJob:
    """One frame plus the live tracked vehicles it produced."""

    camera_id: str
    frame_seq: int
    ts: datetime
    image_bgr: NDArray[np.uint8]
    detections: tuple[TrackedVehicle, ...]


class _DropOldestQueue:
    """Bounded job queue with drop-oldest behaviour."""

    def __init__(self, size: int) -> None:
        if size < 1:
            raise ValueError("anpr queue size must be >= 1")
        self._size = size
        self._queue: deque[AnprJob] = deque(maxlen=size)
        self._condition = threading.Condition()

    @property
    def size(self) -> int:
        with self._condition:
            return len(self._queue)

    def submit(self, job: AnprJob) -> bool:
        """Enqueue one job; drop the oldest when full.

        Returns ``False`` when an older job had to be discarded.
        """
        with self._condition:
            dropped = len(self._queue) >= self._size
            if dropped:
                self._queue.popleft()
            self._queue.append(job)
            self._condition.notify()
            return not dropped

    def get(self, timeout_s: float) -> AnprJob | None:
        with self._condition:
            deadline = time.monotonic() + timeout_s
            while not self._queue:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._condition.wait(min(remaining, 0.25))
            return self._queue.popleft()


class AnprWorker:
    """Run the plate pipeline on queued frames, persist readings, publish."""

    def __init__(
        self,
        camera_id: str,
        *,
        detector: PlateDetector,
        ocr: PlateOcr,
        padded_roi: PRect,
        quality: QualityThresholds | None = None,
        search: SearchPolicy | None = None,
        preprocess: PreprocessConfig | None = None,
        schedule: SchedulePolicy | None = None,
        association: AssociationPolicy | None = None,
        consensus: ConsensusPolicy | None = None,
        state_codes: frozenset[str] | None = None,
        store: PlateStore,
        event_bus: EventBus,
        evidence_directory: Path,
        lost_timeout_s: float = 3.0,
        queue_size: int = 8,
        stop_event: threading.Event | None = None,
        folder_timezone: tzinfo | None = None,
    ) -> None:
        self._camera_id = camera_id
        self._stop_event = stop_event or threading.Event()
        self._queue = _DropOldestQueue(queue_size)
        self._store = store
        self._event_bus = event_bus
        self._evidence_directory = evidence_directory
        self._folder_timezone = folder_timezone or timezone.utc
        self._lost_timeout_s = lost_timeout_s
        self._finalised: set[int] = set()
        self._last_seen: dict[int, float] = {}
        self._last_ts: dict[int, datetime] = {}
        self._last_vehicles: tuple[TrackedVehicle, ...] = ()
        self._health_lock = threading.Lock()
        self._health: dict[str, Any] = {
            "status": "idle",
            "frames_received": 0,
            "frames_processed": 0,
            "ocr_calls": 0,
            "detector_errors": 0,
            "ocr_errors": 0,
            "quality_rejected": {},
            "dropped": 0,
            "latency_ms": None,
            "backend": None,
            "error": None,
        }
        self._pipeline = AnprPipeline(
            detector,
            ocr,
            padded_roi=padded_roi,
            state_codes=frozenset(state_codes if state_codes is not None else load_state_codes()),
            quality=quality,
            search=search,
            preprocess=preprocess,
            schedule=schedule,
            association=association,
        )
        self._service = AnprService(
            self._pipeline,
            state_codes=frozenset(state_codes if state_codes is not None else load_state_codes()),
            consensus=consensus or ConsensusPolicy(),
        )
        self._thread: threading.Thread | None = None
        self._pipeline_loaded = False

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        """Start the worker thread; calling twice is harmless."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name=f"anpr-{self._camera_id}",
            daemon=True,
        )
        self._thread.start()
        LOGGER.info("ANPR worker started: camera=%s", self._camera_id)

    def stop(self, timeout_s: float = 3.0) -> bool:
        """Signal stop, join the worker thread and record open passes."""
        self._stop_event.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=timeout_s)
        stopped = not thread.is_alive() if thread is not None else True
        if stopped and self._pipeline_loaded:
            try:
                self._finalise_all(fallback_ts=datetime.now(timezone.utc))
            except Exception as exc:  # fail soft: shutdown must still complete
                LOGGER.error(
                    "ANPR shutdown finalise failed: camera=%s error=%s", self._camera_id, exc
                )
        return stopped

    def reset(self) -> None:
        """Clear the aggregator state before the next frame."""
        self._service.reset()
        self._finalised.clear()
        self._last_seen.clear()
        self._last_ts.clear()
        self._last_vehicles = ()

    def set_padded_roi(self, padded_roi: PRect) -> None:
        """Update the plate-search cap after an operator ROI edit."""
        self._pipeline.set_padded_roi(padded_roi)

    def health(self) -> dict[str, Any]:
        """Return a JSON-safe snapshot without plate text."""
        with self._health_lock:
            snapshot: dict[str, Any] = dict(self._health)
        snapshot["queue_depth"] = self._queue.size
        return snapshot

    # ------------------------------------------------------------------ worker
    def submit(self, job: AnprJob) -> bool:
        """Enqueue one frame; the bounded queue drops the oldest on overflow."""
        if not self._queue.submit(job):
            with self._health_lock:
                self._health["dropped"] = int(self._health["dropped"]) + 1
            return False
        return True

    def _run(self) -> None:
        while not self._stop_event.is_set():
            job = self._queue.get(timeout_s=0.25)
            if job is None:
                # Idle poll: keep the worker alive while detection is slow.
                continue
            if self._stop_event.is_set():
                break
            try:
                self._process(job)
            except Exception as exc:  # fail soft, keep the feed alive
                LOGGER.error("ANPR worker frame failed: camera=%s error=%s", self._camera_id, exc)
                with self._health_lock:
                    self._health["error"] = type(exc).__name__
                    self._health["status"] = "error"

    def _process(self, job: AnprJob) -> None:
        frame = FrameRef(
            camera_id=job.camera_id,
            frame_seq=job.frame_seq,
            ts=job.ts,
            image_bgr=job.image_bgr,
        )
        vehicles = [
            TrackedVehicle(
                camera_id=vehicle.camera_id,
                frame_seq=vehicle.frame_seq,
                ts=vehicle.ts,
                track_id=vehicle.track_id,
                class_name=vehicle.class_name,
                confidence=vehicle.confidence,
                box=vehicle.box,
            )
            for vehicle in job.detections
        ]
        with self._health_lock:
            self._health["frames_received"] = int(self._health["frames_received"]) + 1
            self._health["status"] = "running"
            self._health["error"] = None
        if not self._pipeline_loaded:
            self._pipeline.load()
            self._pipeline_loaded = True
        started = time.monotonic()
        observations = self._service.process(frame, vehicles)
        latency_ms = (time.monotonic() - started) * 1000.0
        stats: PipelineStats = self._pipeline.stats
        with self._health_lock:
            self._health["frames_processed"] = int(self._health["frames_processed"]) + 1
            self._health["latency_ms"] = round(latency_ms, 1)
            self._health["ocr_calls"] = int(self._health["ocr_calls"]) + int(stats.ocr_calls)
            self._health["detector_errors"] = int(self._health["detector_errors"]) + int(
                stats.detector_errors
            )
            self._health["ocr_errors"] = int(self._health["ocr_errors"]) + int(stats.ocr_errors)
            self._health["quality_rejected"] = dict(stats.quality_rejected)
            self._health["backend"] = self._pipeline.detector_info.get("name")
        self._last_vehicles = tuple(vehicles)

        for vehicle in vehicles:
            self._last_seen[vehicle.track_id] = time.monotonic()
            self._last_ts[vehicle.track_id] = vehicle.ts

        for reading in observations:
            self._last_seen[reading.track_id] = time.monotonic()
            fallback_ts = reading.last_seen or reading.first_seen
            if fallback_ts is not None:
                self._last_ts[reading.track_id] = fallback_ts
            self._persist(frame, reading, vehicles)

        self._finalise_stale(vehicles)

    def _persist(
        self,
        frame: FrameRef,
        reading: PlateReading,
        vehicles: list[TrackedVehicle],
    ) -> None:
        """Capture evidence, persist the reading and publish the event."""
        camera_id = frame.camera_id
        plate_path, vehicle_path, sha256_plate = self._capture(frame, reading, vehicles)
        reading = replace(reading, best_plate_crop=plate_path, best_vehicle_crop=vehicle_path)
        vehicle_class = next(
            (vehicle.class_name for vehicle in vehicles if vehicle.track_id == reading.track_id),
            None,
        )
        self._write_and_publish(
            camera_id,
            reading,
            vehicle_class=vehicle_class,
            plate_crop_path=plate_path,
            vehicle_crop_path=vehicle_path,
            sha256_plate=sha256_plate,
        )

    def _persist_final(self, reading: PlateReading, *, camera_id: str) -> PlateRecord:
        """Persist a finalised reading (no live frame available for crops)."""
        final_record = self._write_and_publish(
            camera_id,
            reading,
            vehicle_class=None,
            plate_crop_path=reading.best_plate_crop,
            vehicle_crop_path=reading.best_vehicle_crop,
            sha256_plate=None,
        )
        self._service.forget(reading.track_id)
        return final_record

    def _write_and_publish(
        self,
        camera_id: str,
        reading: PlateReading,
        *,
        vehicle_class: str | None,
        plate_crop_path: str | None,
        vehicle_crop_path: str | None,
        sha256_plate: str | None,
    ) -> PlateRecord:
        final_record = self._store.write_reading(
            camera_id,
            reading,
            vehicle_class=vehicle_class,
            plate_crop_path=plate_crop_path,
            vehicle_crop_path=vehicle_crop_path,
            sha256_plate=sha256_plate,
            model_info_json=json.dumps(
                {
                    "detector": self._pipeline.detector_info.get("name"),
                    "ocr": self._pipeline.ocr_info.get("name"),
                },
                sort_keys=True,
            ),
        )
        status = final_record.status
        event_type = (
            "confirmed"
            if status is PlateStatus.CONFIRMED or status is PlateStatus.MANUAL
            else "updated"
        )
        try:
            self._event_bus.publish(
                event_type,
                plate_id=final_record.plate_id,
                payload={
                    "plate_id": final_record.plate_id,
                    "camera_id": final_record.camera_id,
                    "status": final_record.status.value,
                    "confidence": final_record.confidence,
                    "track_id": reading.track_id,
                    "sightings": final_record.sightings,
                    "first_seen": _iso(final_record.first_seen),
                    "last_seen": _iso(final_record.last_seen),
                    "vehicle_class": final_record.vehicle_class,
                    "text_final": final_record.text_final,
                },
            )
        except Exception as exc:  # fail soft, the store is the source of truth
            LOGGER.error("ANPR event publish failed: camera=%s error=%s", camera_id, exc)
        return final_record

    def _finalise_stale(self, vehicles: list[TrackedVehicle]) -> None:
        active = {vehicle.track_id for vehicle in vehicles}
        now = time.monotonic()
        for track_id in list(self._service.aggregator.track_ids()):
            if track_id in active or track_id in self._finalised:
                continue
            if now - self._last_seen.get(track_id, 0.0) < self._lost_timeout_s:
                continue
            fallback_ts = self._last_ts.get(track_id) or datetime.now(timezone.utc)
            reading = self._service.finalise(track_id, fallback_ts=fallback_ts)
            self._finalised.add(track_id)
            final_record = self._persist_final(reading, camera_id=self._camera_id)
            if final_record is None:  # pragma: no cover - defensive
                continue
            self._service.forget(track_id)

    def _finalise_all(self, *, fallback_ts: datetime | None = None) -> list[PlateReading]:
        readings = self._service.finalise_all(fallback_ts=fallback_ts or datetime.now(timezone.utc))
        for reading in readings:
            self._persist_final(reading, camera_id=self._camera_id)
        return list(readings)

    # ------------------------------------------------------------------ capture
    def _capture(
        self,
        frame: FrameRef,
        reading: PlateReading,
        vehicles: list[TrackedVehicle],
    ) -> tuple[str | None, str | None, str | None]:
        """Write the best plate/vehicle crop under the evidence directory."""
        observations = self._service.aggregator.observations(reading.track_id)
        best = max(observations, key=lambda item: item.quality.sharpness) if observations else None
        if best is None:
            return None, None, None
        crop = frame.image_bgr[
            best.plate_box.y0 : best.plate_box.y1, best.plate_box.x0 : best.plate_box.x1
        ]
        if crop.size == 0:
            return None, None, None
        target_dir = (
            self._evidence_directory
            / datetime.now(self._folder_timezone).strftime("%Y-%m-%d")
            / frame.camera_id
        )
        target_dir.mkdir(parents=True, exist_ok=True)
        plate_path = target_dir / f"{reading.track_id}_{frame.camera_id}_{best.frame_seq}_plate.jpg"
        ok, buffer = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), _JPEG_QUALITY])
        if not ok:
            return None, None, None
        plate_path.write_bytes(buffer.tobytes())
        sha256_plate = hashlib.sha256(plate_path.read_bytes()).hexdigest()
        vehicle_path: Path | None = None
        vehicle = next(
            (item for item in vehicles if item.track_id == reading.track_id),
            vehicles[-1] if vehicles else None,
        )
        if vehicle is not None:
            vehicle_crop = frame.image_bgr[
                vehicle.box.y0 : vehicle.box.y1, vehicle.box.x0 : vehicle.box.x1
            ]
            vehicle_path = (
                target_dir / f"{reading.track_id}_{frame.camera_id}_{vehicle.frame_seq}_vehicle.jpg"
            )
            ok, buffer = cv2.imencode(
                ".jpg", vehicle_crop, [int(cv2.IMWRITE_JPEG_QUALITY), _JPEG_QUALITY]
            )
            if ok:
                vehicle_path.write_bytes(buffer.tobytes())
        return (
            str(plate_path),
            str(vehicle_path) if vehicle_path is not None else None,
            sha256_plate,
        )
