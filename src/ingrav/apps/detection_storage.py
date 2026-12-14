"""Route live detections and evidence through Module 03.

The engine composes the detector (Module 02), the camera source (Module 01)
and storage (Module 03) here so none of the foundation modules import each
other.  Persistence is fail-soft: a database or disk problem is logged and
never stops detection or the preview.

The inference thread only snapshots a crop and enqueues a bounded job.  A
dedicated storage worker encodes images, writes evidence and touches SQLite,
so a slow disk never blocks the camera or the detector.

Nothing in this module invents a value.  A detected class is stored as the
detector reported it, evidence stays unassigned until a zone event creates a
record, and model provenance is recorded only when the backend supplied it.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from ingrav.capabilities.tracking.iou import TrackedDetection
from ingrav.contracts.records import EvidenceStatus
from ingrav.contracts.taxonomy import class_directory_name
from ingrav.contracts.types import Box, PRect
from ingrav.foundation.storage.archive.outbox import ArchiveOutbox
from ingrav.foundation.storage.codec import sharpness
from ingrav.foundation.storage.database.detections import DetectionRepository, ModelRunRepository
from ingrav.foundation.storage.database.records import RecordStore
from ingrav.foundation.storage.evidence import EvidenceRepository, EvidenceWriter, PathManager
from ingrav.foundation.video_source.manager import FramePacket
from ingrav.runtime.storage_config import DetectionImageMode, DetectionsPolicy

LOGGER = logging.getLogger(__name__)

_ERROR_LIMIT = 300
DETECTION_ROLE = "detection"
_DEFAULT_QUEUE_SIZE = 64
_MAX_BEST_TRACKS = 128
# Track ids are sequential, so old capture state can be dropped once the map
# grows past this size; a forgotten track at worst captures one extra `first`
# crop if it ever reappears.
_MAX_TRACK_STATE = 4096


@dataclass(slots=True)
class _CaptureJob:
    """One accepted detection, snapshotted for the storage worker."""

    camera_id: str
    record_id: str | None
    track_id: int
    class_name: str
    original_class_name: str | None
    confidence: float
    box: PRect
    captured_at: datetime
    captured_monotonic: float
    frame_seq: int
    crop: Any | None
    frame: Any | None
    model_run_id: str | None
    model_id: str | None
    model_version: str | None
    backend: str | None


@dataclass(slots=True)
class _BestCandidate:
    job: _CaptureJob
    detection_id: int | None
    score: float
    last_seen_monotonic: float


class DetectionRecorder:
    """Persist model runs, detections and detection evidence through Module 03.

    ``STORAGE_DETECTIONS_POLICY`` is the record policy:

    * ``all`` — persist every accepted detection and its evidence.
    * ``events_only`` — persist only detections already linked to a record.
    * ``off`` — persist neither detection rows nor detection images.

    ``STORAGE_DETECTION_IMAGE_MODE`` controls how many crops are kept for one
    track: ``first``, ``best``, ``interval`` or ``all``.
    """

    def __init__(
        self,
        store: RecordStore,
        evidence_root: str | Path,
        *,
        detections_policy: DetectionsPolicy = "all",
        detection_image_mode: DetectionImageMode = "first",
        capture_interval_s: float = 2.0,
        max_images_per_track: int = 100,
        save_detection_crops: bool = True,
        save_annotated_frames: bool = False,
        image_format: str = "jpg",
        jpeg_quality: int = 90,
        min_free_gb: float = 0.0,
        queue_size: int = _DEFAULT_QUEUE_SIZE,
        archive_outbox: ArchiveOutbox | None = None,
    ) -> None:
        if capture_interval_s <= 0:
            raise ValueError("capture_interval_s must be > 0")
        if max_images_per_track < 1:
            raise ValueError("max_images_per_track must be >= 1")
        if queue_size < 1:
            raise ValueError("queue_size must be >= 1")
        self.store = store
        self.detections = DetectionRepository(store)
        self.model_runs = ModelRunRepository(store)
        evidence_repository = EvidenceRepository(store)
        self.evidence = EvidenceWriter(
            evidence_repository,
            PathManager(evidence_root),
            jpeg_quality=jpeg_quality,
            image_format=image_format,
            min_free_gb=min_free_gb,
        )
        self.evidence_repository = evidence_repository
        self.detections_policy = detections_policy
        self.detection_image_mode = detection_image_mode
        self.capture_interval_s = capture_interval_s
        self.max_images_per_track = max_images_per_track
        self.save_detection_crops = save_detection_crops
        self.save_annotated_frames = save_annotated_frames
        self.archive_outbox = archive_outbox
        self._best_idle_s = max(0.25, min(capture_interval_s, 5.0))
        self._lock = threading.Lock()
        self._run_ids: dict[str, str] = {}
        self._run_meta: dict[str, dict[str, str | None]] = {}
        self._captures_by_track: dict[tuple[str, int], int] = {}
        self._last_capture_monotonic: dict[tuple[str, int], float] = {}
        self._best: dict[tuple[str, int], _BestCandidate] = {}
        self._last_error: str | None = None
        self._queue_dropped = 0
        self._pending = 0
        self._images_stored = 0
        self._images_failed = 0
        self._images_skipped = 0
        self._annotated_stored = 0
        self._archive_queued = 0
        self._archive_failed = 0
        self._queue: queue.Queue[_CaptureJob | None] = queue.Queue(maxsize=queue_size)
        self._stopping = threading.Event()
        self._finished = threading.Event()
        self._done = threading.Event()
        self._worker = threading.Thread(
            target=self._run,
            name="detection-storage",
            daemon=True,
        )
        self._worker.start()

    # -- model provenance ---------------------------------------------
    def start_model_run(
        self,
        camera_id: str,
        *,
        model_id: str,
        backend: str,
        device: str | None = None,
        version: str | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> str | None:
        """Start one provenance row for a camera backend, fail-soft."""
        try:
            run = self.model_runs.start(
                model_id=model_id or backend,
                backend=backend,
                version=version,
                device=device,
                config=config,
            )
        except Exception as exc:
            self._warn("model run", camera_id, exc)
            return None
        with self._lock:
            self._run_ids[camera_id] = run.model_run_id
            self._run_meta[camera_id] = {
                "model_id": model_id or backend,
                "backend": backend,
                "model_version": version,
            }
        return run.model_run_id

    def finish(self) -> None:
        """Drain queued evidence, flush best crops and close model runs."""
        if self._finished.is_set():
            return
        self._finished.set()
        self._stopping.set()
        while True:
            try:
                self._queue.put(None, timeout=0.5)
                break
            except queue.Full:  # pragma: no cover - drain is fast
                continue
        if self._worker.is_alive():
            self._done.wait(timeout=10.0)
        run_ids: tuple[str, ...]
        with self._lock:
            run_ids = tuple(self._run_ids.values())
            self._run_ids.clear()
            self._run_meta.clear()
        for run_id in run_ids:
            try:
                self.model_runs.finish(run_id)
            except Exception as exc:  # pragma: no cover - shutdown best effort
                LOGGER.warning("model run finish failed: run=%s error=%s", run_id, exc)

    def wait_idle(self, timeout: float = 5.0) -> bool:
        """Block until queued jobs are processed; used by tests and shutdown tools."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                pending = self._pending
                best = bool(self._best)
            if pending == 0 and not best and self._queue.empty():
                return True
            time.sleep(0.01)
        return False

    def health(self) -> dict[str, object]:
        """Counts for the health endpoint; no paths or plate text."""
        with self._lock:
            result: dict[str, object] = {
                "enabled": True,
                "detections_policy": self.detections_policy,
                "detection_image_mode": self.detection_image_mode,
                "model_runs": len(self._run_ids),
                "queue_depth": self._queue.qsize(),
                "queue_dropped": self._queue_dropped,
                "images": {
                    "stored": self._images_stored,
                    "failed": self._images_failed,
                    "skipped": self._images_skipped,
                    "annotated": self._annotated_stored,
                },
                "archive_enqueue": {
                    "queued": self._archive_queued,
                    "failed": self._archive_failed,
                },
                "last_error": self._last_error,
            }
        try:
            result["detections"] = self.detections.count()
            result["evidence_status"] = self.evidence_repository.count_by_status()
            result.update(self.store.health())
        except Exception as exc:
            result.update({"ok": False, "error": type(exc).__name__})
        return result

    # -- inference-thread entry point ---------------------------------
    def accept(
        self,
        camera_id: str,
        packet: FramePacket,
        tracked: Sequence[TrackedDetection],
        *,
        record_id: str | None = None,
    ) -> None:
        """Snapshot accepted detections and enqueue storage work, fail-soft."""
        if not tracked or self._finished.is_set():
            return
        if self.detections_policy == "off":
            return
        if self.detections_policy == "events_only" and record_id is None:
            return
        frame_copy = None
        if self.save_annotated_frames and self.save_detection_crops:
            frame_copy = packet.frame.copy()
        now = time.monotonic()
        for item in tracked:
            detection = item.detection
            crop = None
            if self.save_detection_crops or self.save_annotated_frames:
                crop = _crop(packet.frame, detection.box)
            class_name = class_directory_name(detection.class_name)
            original = detection.raw_name or detection.class_name
            meta = self._run_meta.get(camera_id, {})
            job = _CaptureJob(
                camera_id=camera_id,
                record_id=record_id,
                track_id=item.track_id,
                class_name=class_name,
                original_class_name=original,
                confidence=detection.conf,
                box=detection.box,
                captured_at=packet.captured_wall,
                captured_monotonic=now,
                frame_seq=packet.seq,
                crop=crop,
                frame=frame_copy,
                model_run_id=self._run_ids.get(camera_id),
                model_id=meta.get("model_id"),
                model_version=meta.get("model_version"),
                backend=meta.get("backend"),
            )
            try:
                self._queue.put_nowait(job)
            except queue.Full:
                with self._lock:
                    self._queue_dropped += 1
                self._warn(
                    "queue",
                    camera_id,
                    RuntimeError("storage queue is full; detection evidence was dropped"),
                )
            else:
                with self._lock:
                    self._pending += 1

    # -- storage worker ------------------------------------------------
    def _run(self) -> None:
        while True:
            try:
                job = self._queue.get(timeout=0.25)
            except queue.Empty:
                self._flush_best(stale_only=True)
                if self._stopping.is_set() and self._queue.empty():
                    break
                continue
            try:
                if job is None:
                    break
                self._process(job)
            except Exception as exc:  # fail soft: detection must keep running
                self._warn("worker", job.camera_id if job is not None else "?", exc)
            finally:
                if job is not None:
                    with self._lock:
                        self._pending = max(0, self._pending - 1)
                self._queue.task_done()
            self._flush_best(stale_only=True)
        self._flush_best(force=True)
        self._done.set()

    def _process(self, job: _CaptureJob) -> None:
        detection_id = self._append_detection(job)
        if not self.save_detection_crops or job.crop is None:
            return
        mode = self.detection_image_mode
        if mode == "best":
            self._record_best(job, detection_id)
            return
        key = (job.camera_id, job.track_id)
        with self._lock:
            captured = self._captures_by_track.get(key, 0)
            last_capture = self._last_capture_monotonic.get(key)
        if mode == "first":
            if captured:
                return
            kind = "first"
        elif mode == "interval":
            if last_capture is not None and job.captured_monotonic - last_capture < (
                self.capture_interval_s
            ):
                return
            kind = "interval"
        else:
            kind = "all"
        self._store_crop(job, detection_id, kind)

    def _append_detection(self, job: _CaptureJob) -> int | None:
        if self.detections_policy not in {"all", "events_only"}:
            return None
        if self.detections_policy == "events_only" and job.record_id is None:
            return None
        row = self.detections.append(
            class_name=job.class_name,
            camera_id=job.camera_id,
            frame_id=job.frame_seq,
            captured_at=job.captured_at,
            confidence=job.confidence,
            box=_box(job.box),
            model_run_id=job.model_run_id,
            record_id=job.record_id,
            track_id=job.track_id,
            original_class_name=job.original_class_name,
            model_id=job.model_id,
            model_version=job.model_version,
            backend=job.backend,
        )
        return row.detection_id

    def _store_crop(self, job: _CaptureJob, detection_id: int | None, kind: str) -> bool:
        if job.crop is None:
            return False
        key = (job.camera_id, job.track_id)
        limit = 1 if kind in {"first", "best"} else self.max_images_per_track
        with self._lock:
            captured = self._captures_by_track.get(key, 0)
        if captured >= limit:
            with self._lock:
                self._images_skipped += 1
            return False
        evidence = self.evidence.capture_detection(
            camera_id=job.camera_id,
            class_name=job.class_name,
            image_bgr=job.crop,
            track_id=job.track_id,
            detection_id=detection_id,
            captured_at=job.captured_at,
            kind=kind,
            record_id=job.record_id,
            meta={
                "track_id": job.track_id,
                "class_name": job.class_name,
                "original_class_name": job.original_class_name,
                "frame_seq": job.frame_seq,
                "model_run_id": job.model_run_id,
                "mode": kind,
            },
        )
        if evidence.status is EvidenceStatus.STORED:
            with self._lock:
                self._images_stored += 1
                self._captures_by_track[key] = captured + 1
                self._last_capture_monotonic[key] = job.captured_monotonic
                while len(self._captures_by_track) > _MAX_TRACK_STATE:
                    oldest = next(iter(self._captures_by_track))
                    self._captures_by_track.pop(oldest, None)
                    self._last_capture_monotonic.pop(oldest, None)
            if detection_id is not None:
                self.detections.set_evidence(
                    detection_id,
                    evidence_id=evidence.evidence_id,
                    evidence_path=evidence.rel_path,
                    evidence_status=evidence.status.value,
                )
            self._queue_archive(job.camera_id, evidence.evidence_id)
            self._store_annotated(job, detection_id)
            return True
        with self._lock:
            self._images_failed += 1
        if detection_id is not None:
            self.detections.set_evidence(
                detection_id,
                evidence_id=evidence.evidence_id,
                evidence_path=None,
                evidence_status=evidence.status.value,
            )
        self._warn(
            "evidence",
            job.camera_id,
            RuntimeError(evidence.error or "evidence write failed"),
        )
        return False

    def _store_annotated(self, job: _CaptureJob, detection_id: int | None) -> None:
        if job.frame is None:
            return
        import cv2

        frame = job.frame.copy()
        height, width = frame.shape[:2]
        x0 = min(max(int(job.box.x0), 0), max(width - 1, 0))
        y0 = min(max(int(job.box.y0), 0), max(height - 1, 0))
        x1 = min(max(int(job.box.x1), 0), max(width - 1, 0))
        y1 = min(max(int(job.box.y1), 0), max(height - 1, 0))
        if x1 > x0 and y1 > y0:
            cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 170, 255), 2)
        evidence = self.evidence.capture_detection(
            camera_id=job.camera_id,
            class_name=job.class_name,
            image_bgr=frame,
            track_id=job.track_id,
            detection_id=detection_id,
            captured_at=job.captured_at,
            kind="annotated",
            record_id=job.record_id,
            meta={
                "track_id": job.track_id,
                "class_name": job.class_name,
                "frame_seq": job.frame_seq,
                "annotated": True,
            },
        )
        if evidence.status is EvidenceStatus.STORED:
            with self._lock:
                self._annotated_stored += 1
            self._queue_archive(job.camera_id, evidence.evidence_id)
        else:
            with self._lock:
                self._images_failed += 1
            self._warn(
                "annotated evidence",
                job.camera_id,
                RuntimeError(evidence.error or "annotated evidence write failed"),
            )

    def _queue_archive(self, camera_id: str, evidence_id: str) -> None:
        """Queue one stored detection image for the permanent archive, fail-soft."""
        outbox = self.archive_outbox
        if outbox is None:
            return
        try:
            record = outbox.enqueue(evidence_id)
        except Exception as exc:  # fail soft: local evidence is already safe
            with self._lock:
                self._archive_failed += 1
            self._warn("archive enqueue", camera_id, exc)
            return
        if record is not None:
            with self._lock:
                self._archive_queued += 1

    def _record_best(self, job: _CaptureJob, detection_id: int | None) -> None:
        if job.crop is None:
            return
        score = job.confidence * min(sharpness(job.crop) / 100.0, 1.0)
        key = (job.camera_id, job.track_id)
        with self._lock:
            current = self._best.get(key)
            if current is None or score > current.score:
                self._best[key] = _BestCandidate(
                    job=job,
                    detection_id=detection_id,
                    score=score,
                    last_seen_monotonic=job.captured_monotonic,
                )
            else:
                current.last_seen_monotonic = job.captured_monotonic
            overflow = len(self._best) > _MAX_BEST_TRACKS
        if overflow:
            self._flush_best(force=True)
        self._flush_best(stale_only=True)

    def _flush_best(self, *, stale_only: bool = False, force: bool = False) -> None:
        now = time.monotonic()
        with self._lock:
            pending = tuple(self._best.items())
        for key, candidate in pending:
            if not force and stale_only and now - candidate.last_seen_monotonic < self._best_idle_s:
                continue
            with self._lock:
                self._best.pop(key, None)
            try:
                self._store_crop(candidate.job, candidate.detection_id, "best")
            except Exception as exc:  # fail soft: keep the worker alive
                self._warn("best evidence", candidate.job.camera_id, exc)

    def _warn(self, phase: str, camera_id: str, exc: BaseException) -> None:
        message = f"{phase}: {exc}"[:_ERROR_LIMIT]
        with self._lock:
            if message == self._last_error:
                return
            self._last_error = message
        LOGGER.error(
            "Detection storage failed: camera=%s phase=%s error=%s",
            camera_id,
            phase,
            message,
        )


def _box(rect: PRect) -> Box:
    return Box(
        x0=float(rect.x0),
        y0=float(rect.y0),
        x1=float(rect.x1),
        y1=float(rect.y1),
    )


def _crop(frame: Any, box: PRect) -> Any | None:
    """Copy the full-frame box from *frame*, rejecting empty/invalid crops."""
    height, width = frame.shape[:2]
    x0 = min(max(int(box.x0), 0), width)
    y0 = min(max(int(box.y0), 0), height)
    x1 = min(max(int(box.x1), 0), width)
    y1 = min(max(int(box.y1), 0), height)
    if x1 <= x0 or y1 <= y0:
        return None
    return frame[y0:y1, x0:x1].copy()


__all__ = ["DETECTION_ROLE", "DetectionRecorder"]
