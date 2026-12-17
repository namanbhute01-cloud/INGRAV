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
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import cast
from zoneinfo import ZoneInfo

import cv2
import numpy as np
from numpy.typing import NDArray

from ingrav import __version__
from ingrav.apps.cli.live import LiveDetectionState, LiveDetectionWorker
from ingrav.apps.detection_storage import DetectionRecorder
from ingrav.apps.drive_archive import DriveArchiveWorker
from ingrav.apps.tracklet_storage import TrackletRecorder
from ingrav.capabilities.anpr.aggregate.aggregator import ConsensusPolicy
from ingrav.capabilities.anpr.config import AnprConfig
from ingrav.capabilities.anpr.detect.base import PlateDetector
from ingrav.capabilities.anpr.factory import create_detector_from_config, create_ocr_from_config
from ingrav.capabilities.anpr.ocr.base import PlateOcr
from ingrav.capabilities.anpr.preprocess.plate import PreprocessConfig
from ingrav.capabilities.anpr.quality.gate import QualityThresholds
from ingrav.capabilities.anpr.scheduler import SchedulePolicy
from ingrav.capabilities.anpr.search.region import SearchPolicy
from ingrav.capabilities.anpr.store import (
    PlateListFilters,
    PlateQueryResult,
    PlateStore,
    PlateStoreError,
)
from ingrav.capabilities.anpr.types import PlateAuditEntry
from ingrav.capabilities.anpr.worker import AnprJob, AnprWorker
from ingrav.capabilities.tracking import create_local_tracker, load_tracking_settings
from ingrav.capabilities.tracking.association import (
    AssociationMode,
    AssociationPolicy,
    AssociationService,
    CameraTopology,
    VehicleTracklet,
)
from ingrav.capabilities.tracking.association import (
    CameraTransition as AssociationTransition,
)
from ingrav.capabilities.tracking.iou import TrackedDetection
from ingrav.capabilities.tracking.journal import TrackletJournal
from ingrav.contracts.geometry import choose_imgsz, padded_crop
from ingrav.contracts.types import PlateRecord, PRect, TrackedVehicle
from ingrav.foundation.detection.backends import DetectionBackend, create_backend
from ingrav.foundation.detection.settings import MonitorConfig
from ingrav.foundation.storage.archive import (
    ArchiveOutbox,
    ArchiveService,
    DriveGateway,
    GoogleDriveGateway,
)
from ingrav.foundation.storage.database import (
    DATABASE_FILENAME,
    AssociationCandidateRepository,
    VisitRepository,
    apply_app_migrations,
)
from ingrav.foundation.storage.database.records import RecordStore
from ingrav.foundation.storage.evidence import EvidenceRepository, EvidenceWriter, PathManager
from ingrav.foundation.storage.exporters import ExportReport, StorageExporter
from ingrav.foundation.storage.roi_store import ROIState, ROIStore, ROIStoreError
from ingrav.foundation.video_source.adapters import FrameImage, FrameSource, create_source
from ingrav.foundation.video_source.manager import (
    FramePacket,
    FrameReader,
    ReaderHealth,
    ReaderState,
)
from ingrav.runtime.bus import EventBus
from ingrav.runtime.config import (
    AppConfig,
    CameraConfig,
    CamerasConfig,
    MultiCameraConfig,
)
from ingrav.runtime.roi import ROIConfig
from ingrav.runtime.storage_config import DriveArchiveConfig, StorageConfig
from ingrav.usecases.inbound_goods.multicamera import MultiCameraCoordinator
from ingrav.usecases.inbound_goods.transaction.service import InboundGoodsService

LOGGER = logging.getLogger(__name__)

STAGE = "S3"
JPEG_QUALITY = 70
RAW_JPEG_QUALITY = 85
_PLACEHOLDER_SIZE = (960, 540)
_PLACEHOLDER_QUALITY = 70
_FRAME_BOUNDARY = b"--frame\r\n"
_RETENTION_INTERVAL_S = 24 * 60 * 60
_EXPORT_INTERVAL_S = 60.0
_VISIT_CLOSE_INTERVAL_S = 60.0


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
        anpr_config: AnprConfig | None = None,
        event_bus: EventBus | None = None,
        plate_store: PlateStore | None = None,
        storage_config: StorageConfig | None = None,
        drive_gateway_factory: Callable[[DriveArchiveConfig], DriveGateway] | None = None,
    ) -> None:
        self._app_config = app_config
        self._cameras_config = cameras_config
        self._cameras = {camera.id: camera for camera in cameras_config.cameras}
        self._source_factory = source_factory or create_source
        self._backend_factory = backend_factory or _build_backend
        self._roi_store = roi_store
        self._roi_lock = threading.Lock()
        self._storage_config = storage_config
        self._detection_recorder: DetectionRecorder | None = None
        self._tracklet_recorder: TrackletRecorder | None = None
        self._multicamera: MultiCameraCoordinator | None = None
        self._record_store: RecordStore | None = None
        self._storage_error: str | None = None
        self._archive_worker: DriveArchiveWorker | None = None
        self._archive_error: str | None = None
        self._drive_gateway_factory = drive_gateway_factory
        self._export_thread: threading.Thread | None = None
        self._export_stop = threading.Event()
        self._export_status: dict[str, object] = {"enabled": False}
        self._visit_close_thread: threading.Thread | None = None
        self._visit_close_stop = threading.Event()
        self._anpr_config = anpr_config
        self._event_bus = event_bus
        self._plate_store = plate_store
        self._owns_plate_store = False
        self._anpr_startup_error: str | None = None
        self._anpr_worker_errors: dict[str, str] = {}
        self._anpr_workers: dict[str, AnprWorker] = {}
        self._retention_thread: threading.Thread | None = None
        self._retention_stop = threading.Event()
        self._start_anpr_store()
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
        if (
            self._anpr_config is not None
            and self._anpr_config.enabled
            and self._plate_store is None
            and self._anpr_startup_error is None
        ):
            self._start_anpr_store()
        self._restore_rois()
        self._start_detection_storage()
        self._start_visit_close_job()
        for camera in self._cameras.values():
            if not camera.enabled:
                continue
            self._readers[camera.id] = self._build_reader(camera)
        for reader in self._readers.values():
            reader.start()
        for camera in self._cameras.values():
            if camera.enabled and camera.detector.backend != "none":
                self._workers[camera.id] = self._build_worker(camera)
        if self.anpr_enabled:
            self._start_anpr_workers()
            self._start_retention_job()
        for worker in self._workers.values():
            worker.start()
        self._started_monotonic = time.monotonic()
        LOGGER.info(
            "Engine started: stage=%s cameras=%s preview=%dx%d@%dfps anpr=%s",
            STAGE,
            ", ".join(self._cameras),
            self._app_config.web.preview_width,
            int(self._app_config.web.preview_width * 9 / 16),
            self._app_config.web.preview_fps,
            "on" if self.anpr_enabled else "off",
        )

    def stop(self) -> None:
        """Stop detection workers and camera readers, releasing sources."""
        if self._started_monotonic is None:
            return
        self._stop_event.set()
        for worker in self._workers.values():
            worker.stop()
        self._workers.clear()
        self._visit_close_stop.set()
        visit_close_thread = self._visit_close_thread
        if visit_close_thread is not None:
            visit_close_thread.join(timeout=3.0)
        self._visit_close_thread = None
        self._stop_detection_storage()
        self._retention_stop.set()
        retention_thread = self._retention_thread
        if retention_thread is not None:
            retention_thread.join(timeout=3.0)
        self._retention_thread = None
        for anpr_worker in self._anpr_workers.values():
            anpr_worker.stop()
        self._anpr_workers.clear()
        self._anpr_worker_errors.clear()
        for reader in self._readers.values():
            reader.stop()
        self._readers.clear()
        if self._owns_plate_store and self._plate_store is not None:
            self._plate_store.close()
            self._plate_store = None
            self._owns_plate_store = False
        self._started_monotonic = None
        LOGGER.info("Engine stopped")

    def _start_detection_storage(self) -> None:
        """Open Module 03 for live detections, fail-soft.

        A storage problem must not stop cameras or detection, but it also must
        not silently fall back to the legacy ``data/detectedstuff`` writer: the
        recorder stays ``None`` and storage health reports the failure.
        """
        if self._storage_config is None or not self._storage_config.enabled:
            return
        store: RecordStore | None = None
        recorder: DetectionRecorder | None = None
        tracklet_recorder: TrackletRecorder | None = None
        multicamera: MultiCameraCoordinator | None = None
        archive_outbox: ArchiveOutbox | None = None
        try:
            store = RecordStore(self._storage_config.db_path)
            config = self._storage_config
            if config.drive.enabled:
                archive_outbox = ArchiveOutbox(store)
            recorder = DetectionRecorder(
                store,
                config.evidence_root,
                detections_policy=config.detections_policy,
                detection_image_mode=config.detection_image_mode,
                capture_interval_s=config.capture_interval_s,
                max_images_per_track=config.max_images_per_track,
                save_detection_crops=config.save_detection_crops,
                save_annotated_frames=config.save_annotated_frames,
                image_format=config.image_format,
                jpeg_quality=config.image_quality,
                min_free_gb=config.min_free_gb,
                archive_outbox=archive_outbox,
            )
            multicamera = self._build_multicamera(store, evidence_root=config.evidence_root)
            tracklet_recorder = TrackletRecorder(
                TrackletJournal(store),
                on_closed=(self._on_tracklets_closed if multicamera is not None else None),
            )
            for camera in self._cameras.values():
                if not camera.enabled or camera.detector.backend == "none":
                    continue
                detector = camera.detector
                tracker_settings = load_tracking_settings(detector.tracker_cfg)
                # One tracker buffer in seconds plus a margin for the sampled
                # clock; provisional until measured on site footage.
                close_after_s = (
                    tracker_settings.track_buffer_frames / camera.sampling.sample_fps + 1.0
                )
                tracklet_recorder.register_camera(
                    camera.id,
                    close_after_s=close_after_s,
                )
                recorder.start_model_run(
                    camera.id,
                    model_id=detector.model,
                    backend=detector.backend,
                    device=detector.device,
                    config={
                        "classes": list(detector.classes),
                        "conf": detector.conf,
                        "imgsz_min": detector.imgsz_min,
                        "imgsz_max": detector.imgsz_max,
                        "detections_policy": self._storage_config.detections_policy,
                    },
                )
        except Exception as exc:  # fail soft: the camera app keeps running
            self._storage_error = f"{type(exc).__name__}: {exc}"[:300]
            LOGGER.error(
                "Detection storage unavailable; continuing without Module 03 persistence: %s",
                exc,
            )
            if tracklet_recorder is not None:
                try:
                    tracklet_recorder.finish()
                except Exception:  # pragma: no cover - best effort
                    LOGGER.debug("tracklet recorder shutdown failed during startup")
            if recorder is not None:
                try:
                    recorder.finish()
                except Exception:  # pragma: no cover - best effort
                    LOGGER.debug("recorder shutdown failed during startup")
            if store is not None:
                try:
                    store.close()
                except Exception:  # pragma: no cover - best effort
                    LOGGER.debug("record store close failed during startup")
            return
        self._record_store = store
        self._detection_recorder = recorder
        self._tracklet_recorder = tracklet_recorder
        self._multicamera = multicamera
        self._storage_error = None
        self._archive_worker = None
        self._archive_error = None
        if archive_outbox is not None:
            self._start_archive_worker(store, self._storage_config, archive_outbox)
        self._export_status = {
            "enabled": self._storage_config.csv_auto_export
            or self._storage_config.export_on_shutdown,
            "auto": self._storage_config.csv_auto_export,
            "on_shutdown": self._storage_config.export_on_shutdown,
            "last_export": None,
            "error": None,
        }
        if self._storage_config.csv_auto_export:
            self._start_export_thread()

    def _start_archive_worker(
        self,
        store: RecordStore,
        config: StorageConfig,
        outbox: ArchiveOutbox,
    ) -> None:
        """Start the permanent Drive uploader, fail-soft and isolated."""
        try:
            factory = self._drive_gateway_factory
            if factory is not None:
                gateway = factory(config.drive)
            else:
                gateway = GoogleDriveGateway(
                    config.drive.credentials_file,
                    config.drive.token_file,
                    timeout_s=config.drive.timeout_s,
                )
            service = ArchiveService(
                outbox,
                EvidenceRepository(store),
                PathManager(config.evidence_root),
                gateway,
                root_folder_id=config.drive.root_folder_id,
                expected_account_email=config.drive.account_email,
                delete_local=config.drive.delete_local,
                max_attempts=config.drive.max_attempts,
                backoff_base_s=config.drive.backoff_base_s,
                backoff_max_s=config.drive.backoff_max_s,
            )
            worker = DriveArchiveWorker(
                service,
                outbox,
                interval_s=config.drive.upload_interval_s,
                batch_size=config.drive.batch_size,
                max_attempts=config.drive.max_attempts,
                lease_s=config.drive.lease_s,
            )
            worker.start()
        except Exception as exc:  # fail soft: detection storage stays available
            self._archive_error = f"{type(exc).__name__}: {exc}"[:300]
            LOGGER.error(
                "Drive archive unavailable; evidence stays local: %s",
                exc,
            )
            return
        self._archive_worker = worker
        LOGGER.info(
            "Drive archive started: account=%s batch=%d interval=%.0fs delete_local=%s",
            config.drive.account_email,
            config.drive.batch_size,
            config.drive.upload_interval_s,
            config.drive.delete_local,
        )

    def _build_multicamera(
        self,
        store: RecordStore,
        *,
        evidence_root: Path,
    ) -> MultiCameraCoordinator | None:
        """Wire one-visit orchestration when a gate camera is configured.

        Returns ``None`` when association is off or no enabled camera has the
        gate-entry role: a topology without an entry point would only collect
        candidates that can never become a transaction.
        """
        config = self._cameras_config
        policy_config = config.multicamera or MultiCameraConfig()
        if policy_config.association_mode == "off":
            return None
        roles: dict[str, str] = {}
        for camera in config.cameras:
            if camera.enabled and camera.role:
                roles[camera.id] = camera.role
        if "gate_entry" not in roles.values():
            return None
        transitions = tuple(
            AssociationTransition(
                transition.from_camera,
                transition.to_camera,
                transition.min_travel_s,
                transition.max_travel_s,
            )
            for transition in (config.camera_network.transitions if config.camera_network else ())
        )
        overlaps = frozenset(frozenset(group.cameras) for group in (config.overlap_groups or ()))
        policy = AssociationPolicy(
            mode=AssociationMode(policy_config.association_mode),
            plate_match_min_conf=policy_config.plate_match_min_conf,
            ambiguity_margin=policy_config.ambiguity_margin,
            max_candidates=policy_config.max_candidates,
        )
        writer = EvidenceWriter(EvidenceRepository(store), PathManager(evidence_root))
        inbound = InboundGoodsService(
            store,
            writer,
            site_timezone=self._app_config.timezone,
        )
        return MultiCameraCoordinator(
            visits=VisitRepository(store),
            candidates=AssociationCandidateRepository(store),
            journal=TrackletJournal(store),
            association=AssociationService(
                CameraTopology(transitions=transitions, overlap_pairs=overlaps),
                policy,
            ),
            inbound=inbound,
            camera_roles=roles,
            visit_close_after_s=policy_config.visit_close_after_s,
        )

    def _start_export_thread(self) -> None:
        """Regenerate CSV exports periodically without touching the video loop."""
        self._export_stop.clear()
        self._export_thread = threading.Thread(
            target=self._run_exports,
            name="storage-export",
            daemon=True,
        )
        self._export_thread.start()

    def _run_exports(self) -> None:
        while not self._export_stop.wait(_EXPORT_INTERVAL_S):
            self.export_storage_csv()

    def export_storage_csv(self) -> ExportReport | None:
        """Regenerate the Module 03 CSVs from SQLite; never raise to callers."""
        store = self._record_store
        config = self._storage_config
        if store is None or config is None:
            return None
        try:
            report = StorageExporter(
                store,
                config.export_root,
                evidence_root=config.evidence_root,
            ).export_detection_dataset()
        except Exception as exc:  # fail soft: export must not stop the app
            self._export_status["error"] = f"{type(exc).__name__}: {exc}"[:300]
            LOGGER.error("Storage CSV export failed: %s", exc)
            return None
        self._export_status["last_export"] = datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        )
        self._export_status["rows"] = report.rows
        self._export_status["files"] = [str(item.path) for item in report.files]
        self._export_status["missing_files"] = report.missing_files
        self._export_status["error"] = "; ".join(report.errors) if report.errors else None
        return report

    def _stop_detection_storage(self) -> None:
        recorder = self._detection_recorder
        tracklet_recorder = self._tracklet_recorder
        archive_worker = self._archive_worker
        store = self._record_store
        config = self._storage_config
        self._detection_recorder = None
        self._tracklet_recorder = None
        self._archive_worker = None
        self._record_store = None
        self._export_stop.set()
        export_thread = self._export_thread
        if export_thread is not None:
            export_thread.join(timeout=3.0)
        self._export_thread = None
        if tracklet_recorder is not None:
            try:
                tracklet_recorder.finish()
            except Exception:  # pragma: no cover - shutdown best effort
                LOGGER.warning("tracklet recorder shutdown failed")
        self._multicamera = None
        if recorder is not None:
            recorder.finish()
        if archive_worker is not None:
            archive_worker.stop(timeout=5.0)
        if store is not None and config is not None and config.export_on_shutdown:
            try:
                report = StorageExporter(
                    store,
                    config.export_root,
                    evidence_root=config.evidence_root,
                ).export_detection_dataset()
                self._export_status["last_export"] = datetime.now(timezone.utc).isoformat(
                    timespec="seconds"
                )
                self._export_status["rows"] = report.rows
                self._export_status["files"] = [str(item.path) for item in report.files]
                self._export_status["missing_files"] = report.missing_files
                self._export_status["error"] = "; ".join(report.errors) if report.errors else None
            except Exception as exc:  # pragma: no cover - shutdown best effort
                self._export_status["error"] = f"{type(exc).__name__}: {exc}"[:300]
                LOGGER.warning("Storage CSV export on shutdown failed: %s", exc)
        if store is not None:
            try:
                store.close()
            except Exception:  # pragma: no cover - shutdown best effort
                LOGGER.warning("record store close failed during shutdown")

    def _start_visit_close_job(self) -> None:
        """Close timed-out visits without blocking camera inference."""
        coordinator = self._multicamera
        if coordinator is None or coordinator.visit_close_after_s <= 0:
            return
        self._visit_close_stop.clear()
        thread = threading.Thread(
            target=self._run_visit_close,
            name="visit-timeout",
            daemon=True,
        )
        self._visit_close_thread = thread
        thread.start()

    def _run_visit_close(self) -> None:
        while True:
            coordinator = self._multicamera
            if coordinator is None:
                return
            try:
                coordinator.close_stale()
            except Exception as exc:  # fail soft: closure must not stop the app
                LOGGER.error("Visit timeout closure failed: %s", exc)
            if self._visit_close_stop.wait(_VISIT_CLOSE_INTERVAL_S):
                return

    def _on_detections(
        self,
        camera_id: str,
        packet: FramePacket,
        tracked: tuple[TrackedDetection, ...],
    ) -> None:
        """Persist accepted detections, then feed the ANPR worker."""
        recorder = self._detection_recorder
        if recorder is not None:
            recorder.accept(camera_id, packet, tracked)
        tracklet_recorder = self._tracklet_recorder
        if tracklet_recorder is not None:
            tracklet_recorder.accept(camera_id, packet, tracked)
        if self.anpr_enabled:
            self._anpr_result_callback(camera_id, packet, tracked)

    def _on_tracklets_closed(self, tracklets: tuple[VehicleTracklet, ...]) -> None:
        """Hand closed camera-local tracklets to visit orchestration."""
        coordinator = self._multicamera
        if coordinator is not None:
            coordinator.on_closed(tracklets)

    def storage_health(self) -> dict[str, object]:
        """Report Module 03 availability without exposing paths or plate text."""
        if self._detection_recorder is not None:
            result = self._detection_recorder.health()
            if self._tracklet_recorder is not None:
                result["tracklets"] = self._tracklet_recorder.health()
            result["export"] = dict(self._export_status)
            result["archive"] = self._archive_health()
            return result
        if self._storage_config is None:
            return {"enabled": False, "reason": "not_configured"}
        if not self._storage_config.enabled:
            return {"enabled": False, "reason": "disabled"}
        return {
            "enabled": True,
            "ok": False,
            "error": self._storage_error or "not_started",
            "archive": self._archive_health(),
        }

    def _archive_health(self) -> dict[str, object]:
        """Report Drive archive readiness without credentials or paths."""
        worker = self._archive_worker
        if worker is not None:
            try:
                return worker.health()
            except Exception as exc:  # fail soft: health must not break the web layer
                return {
                    "enabled": True,
                    "ok": False,
                    "error": type(exc).__name__,
                }
        config = self._storage_config
        if config is None or not config.drive.enabled:
            return {"enabled": False}
        return {
            "enabled": True,
            "ok": False,
            "error": self._archive_error or "not_started",
        }

    def _start_anpr_store(self) -> None:
        """Create the plate registry when Module 02 is enabled.

        A storage failure disables the plate list but must not prevent the
        vehicle-detection app from running.
        """
        if self._anpr_config is None or not self._anpr_config.enabled:
            return
        try:
            if self._event_bus is None:
                self._event_bus = EventBus()
            if self._plate_store is None:
                database_path = (
                    self._storage_config.db_path
                    if self._storage_config is not None
                    else self._app_config.data_dir / DATABASE_FILENAME
                )
                apply_app_migrations(database_path)
                self._plate_store = PlateStore(
                    database_path,
                    dedupe_window_s=self._anpr_config.registry.dedupe_window_s,
                    flag_edit_distance=self._anpr_config.registry.flag_edit_distance,
                    retention_days=self._anpr_config.privacy.retention_days,
                )
                self._owns_plate_store = True
        except Exception as exc:  # fail soft: keep the camera app alive
            LOGGER.error("ANPR unavailable; plate list disabled: %s", exc)
            self._anpr_startup_error = type(exc).__name__

    def _start_anpr_workers(self) -> None:
        self._anpr_worker_errors.clear()
        for camera in self._cameras.values():
            if not camera.enabled or camera.detector.backend == "none":
                continue
            try:
                self._anpr_workers[camera.id] = self._build_anpr_worker(camera)
            except Exception as exc:  # fail soft: one bad backend cannot stop the app
                self._anpr_worker_errors[camera.id] = type(exc).__name__
                LOGGER.error(
                    "ANPR worker unavailable: camera=%s error=%s",
                    camera.id,
                    exc,
                )
        for anpr_worker in self._anpr_workers.values():
            anpr_worker.start()

    def _start_retention_job(self) -> None:
        """Purge expired plates at startup and once per day thereafter."""
        self._retention_stop.clear()
        thread = threading.Thread(
            target=self._run_retention,
            name="anpr-retention",
            daemon=True,
        )
        self._retention_thread = thread
        thread.start()

    def _run_retention(self) -> None:
        while True:
            try:
                self.purge_plates()
            except Exception as exc:  # fail soft: retention must not stop the app
                LOGGER.error("Plate retention purge failed: %s", exc)
            if self._retention_stop.wait(_RETENTION_INTERVAL_S):
                return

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
        recorder = self._detection_recorder
        tracklet_recorder = self._tracklet_recorder
        settings = load_tracking_settings(detector.tracker_cfg)
        tracker = create_local_tracker(settings)
        LOGGER.info(
            "Local tracker: camera=%s kind=%s cfg=%s buffer=%d samples",
            camera.id,
            settings.kind,
            detector.tracker_cfg,
            settings.track_buffer_frames,
        )
        return LiveDetectionWorker(
            camera.id,
            self._backend_factory(camera),
            self._readers[camera.id],
            partial(self.roi_state, camera.id),
            partial(self.monitor, camera.id),
            sample_fps=camera.sampling.sample_fps,
            imgsz_min=detector.imgsz_min,
            imgsz_max=detector.imgsz_max,
            tracker=tracker,
            result_callback=(
                self._on_detections
                if recorder is not None or tracklet_recorder is not None or self.anpr_enabled
                else None
            ),
            reset_callback=(
                tracklet_recorder.reset_camera if tracklet_recorder is not None else None
            ),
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
        anpr_worker = self._anpr_workers.get(camera_id)
        if anpr_worker is not None:
            try:
                anpr_worker.set_padded_roi(self._anpr_padded_roi(camera_id))
            except Exception as exc:  # fail soft on the preview path
                LOGGER.error(
                    "ANPR ROI update failed: camera=%s error=%s",
                    camera_id,
                    exc,
                )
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
        if not enabled:
            anpr_worker = self._anpr_workers.get(camera_id)
            if anpr_worker is not None:
                anpr_worker.reset()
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

    # -- ANPR ----------------------------------------------------------
    @property
    def anpr_enabled(self) -> bool:
        """Whether Module 02 is enabled and its registry started cleanly."""
        return (
            self._anpr_config is not None
            and self._anpr_config.enabled
            and self._anpr_startup_error is None
        )

    @property
    def storage_config(self) -> StorageConfig | None:
        """Resolved Module 03 settings, when the app supplied them."""
        return self._storage_config

    @property
    def record_store(self) -> RecordStore | None:
        """The shared read/write record store, or ``None`` when storage is off."""
        return self._record_store

    @property
    def storage_error(self) -> str | None:
        """The last fail-soft storage startup error, if any."""
        return self._storage_error

    @property
    def event_bus(self) -> EventBus | None:
        """The process-wide plate event bus, when configured."""
        return self._event_bus

    @property
    def plate_store(self) -> PlateStore | None:
        """The plate registry, or ``None`` when ANPR is disabled."""
        return self._plate_store if self.anpr_enabled else None

    @property
    def plate_evidence_directory(self) -> Path:
        """Root directory for plate and vehicle crop evidence."""
        return self._app_config.data_dir / "evidence" / "plates"

    def anpr_health(self) -> dict[str, object]:
        """Return ANPR worker and registry health without plate text."""
        if self._anpr_config is None or not self._anpr_config.enabled:
            return {"enabled": False}
        if self._anpr_startup_error is not None:
            return {"enabled": False, "error": self._anpr_startup_error}
        config = self._anpr_config
        return {
            "enabled": True,
            "profile": config.profile,
            "backends": {
                "detector": config.detector.backend,
                "ocr": config.ocr.backend,
            },
            "cameras": {
                camera_id: worker.health() for camera_id, worker in self._anpr_workers.items()
            },
            "worker_errors": dict(self._anpr_worker_errors),
            "store": self._plate_store.health() if self._plate_store is not None else None,
        }

    def _build_anpr_backends(self) -> tuple[PlateDetector, PlateOcr]:
        config = self._anpr_config
        if config is None:
            raise PlateStoreError("ANPR configuration is missing")
        return create_detector_from_config(config), create_ocr_from_config(config)

    def _build_anpr_worker(self, camera: CameraConfig) -> AnprWorker:
        config = self._anpr_config
        if config is None or self._plate_store is None or self._event_bus is None:
            raise PlateStoreError("ANPR is not configured")
        detector, ocr = self._build_anpr_backends()
        quality = config.quality
        return AnprWorker(
            camera.id,
            detector=detector,
            ocr=ocr,
            padded_roi=self._anpr_padded_roi(camera.id),
            quality=QualityThresholds(
                min_width_px=quality.min_width_px,
                min_height_px=quality.min_height_px,
                min_sharpness=quality.min_sharpness,
                min_brightness=quality.brightness[0],
                max_brightness=quality.brightness[1],
                min_aspect=quality.aspect[0],
                max_aspect=quality.aspect[1],
            ),
            search=SearchPolicy(
                vehicle_pad_pct=config.search.vehicle_pad_pct,
                vertical_band=config.search.vertical_band,
                imgsz_min=config.detector.imgsz_min,
                imgsz_max=config.detector.imgsz_max,
            ),
            preprocess=PreprocessConfig(),
            schedule=SchedulePolicy(
                detect_every_n_samples=config.schedule.detect_every_n_samples,
                ocr_min_interval_s=config.schedule.ocr_min_interval_s,
                max_ocr_per_track=config.schedule.max_ocr_per_track,
            ),
            consensus=ConsensusPolicy(
                min_frames=config.consensus.min_frames,
                min_agreement=config.consensus.min_agreement,
                min_weight=config.consensus.min_weight,
                char_vote=config.consensus.char_vote,
                buffer_cap=config.consensus.buffer_cap,
                stop_after_confirmed_extra=config.schedule.stop_after_confirmed_extra,
            ),
            store=self._plate_store,
            event_bus=self._event_bus,
            evidence_directory=self.plate_evidence_directory,
            lost_timeout_s=max(0.1, camera.events.lost_timeout_s),
            queue_size=8,
            folder_timezone=ZoneInfo(self._app_config.timezone),
        )

    def _anpr_padded_roi(self, camera_id: str) -> PRect:
        """Return the current padded ROI in frame pixels.

        Before the first frame the frame size is unknown; a large search cap
        keeps detection inside the vehicle box until the ROI is refreshed.
        """
        state = self.roi_state(camera_id)
        width, height = self._frame_size(camera_id)
        if width is None or height is None:
            return PRect(0, 0, 1 << 20, 1 << 20)
        zone = state.roi.to_pixels(width, height)
        padded = padded_crop(zone, width, height, state.roi.pad_pct)
        if padded.w <= 0 or padded.h <= 0:
            return PRect(0, 0, max(1, width), max(1, height))
        return padded

    def _anpr_result_callback(
        self,
        camera_id: str,
        packet: FramePacket,
        tracked: tuple[TrackedDetection, ...],
    ) -> None:
        """Queue one live detection result for the ANPR worker."""
        anpr_worker = self._anpr_workers.get(camera_id)
        if anpr_worker is None or not tracked:
            return
        try:
            vehicles = tuple(
                TrackedVehicle(
                    camera_id=camera_id,
                    frame_seq=packet.seq,
                    ts=packet.captured_wall,
                    track_id=item.track_id,
                    class_name=item.detection.class_name,
                    confidence=item.detection.conf,
                    box=item.detection.box,
                )
                for item in tracked
            )
            anpr_worker.submit(
                AnprJob(
                    camera_id=camera_id,
                    frame_seq=packet.seq,
                    ts=packet.captured_wall,
                    image_bgr=packet.frame,
                    detections=vehicles,
                )
            )
        except Exception as exc:  # never let ANPR break live detection
            LOGGER.error("ANPR job build failed: camera=%s error=%s", camera_id, exc)

    def _require_plate_store(self) -> PlateStore:
        if not self.anpr_enabled or self._plate_store is None:
            raise PlateStoreError("ANPR is disabled")
        return self._plate_store

    def list_plates(self, filters: PlateListFilters) -> PlateQueryResult:
        """List plate rows with filters and cursor pagination."""
        return self._require_plate_store().list_plates(filters)

    def get_plate(self, plate_id: int) -> PlateRecord | None:
        """Return one plate registry row or ``None``."""
        return self._require_plate_store().get_plate(plate_id)

    def audit_plates(self, plate_id: int) -> tuple[PlateAuditEntry, ...]:
        """Return the audit trail for one plate row."""
        return self._require_plate_store().audit_plates(plate_id)

    def export_plates(self, fmt: str) -> str:
        """Export the plate list as CSV or JSON Lines."""
        return self._require_plate_store().export(fmt)

    def manual_correction(self, plate_id: int, new_text: str, *, actor: str) -> PlateRecord:
        """Apply an operator correction and write its audit entry."""
        return self._require_plate_store().manual_correction(
            plate_id,
            new_text,
            actor=actor,
            ts=datetime.now(timezone.utc),
        )

    def merge_plates(
        self,
        source_plate_id: int,
        target_plate_id: int,
        *,
        actor: str,
    ) -> PlateRecord:
        """Merge one reviewer-confirmed duplicate into a target row."""
        return self._require_plate_store().merge_plates(
            source_plate_id,
            target_plate_id,
            actor=actor,
        )

    def unmerge_plates(self, plate_id: int) -> PlateRecord:
        """Split a merged plate row back into its sources."""
        return self._require_plate_store().unmerge(plate_id)

    def purge_plates(self) -> list[str]:
        """Delete rows and crops older than the configured retention window."""
        store = self._require_plate_store()
        config = self._anpr_config
        retention_days = config.privacy.retention_days if config is not None else 90
        return store.purge_expired(retention_days)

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
                    "role": camera.role,
                    "enabled": camera.enabled,
                    "source_type": camera.source.type,
                    "detector": {
                        "backend": camera.detector.backend,
                        "model": camera.detector.model,
                        "device": camera.detector.device,
                        "classes": list(camera.detector.classes),
                        "conf": camera.detector.conf,
                        "iou": camera.detector.iou,
                        "max_det": camera.detector.max_det,
                        "imgsz_min": camera.detector.imgsz_min,
                        "imgsz_max": camera.detector.imgsz_max,
                    },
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
            "storage": self.storage_health(),
            "multicamera": self._multicamera_health(),
            "anpr": self.anpr_health(),
            "cameras": cameras,
            "errors": errors + detector_errors,
        }

    def _multicamera_health(self) -> dict[str, object]:
        """Counts only; an association score is never reported as accuracy."""
        coordinator = self._multicamera
        if coordinator is None:
            return {"enabled": False}
        try:
            return {"enabled": True, **coordinator.health()}
        except Exception as exc:  # fail soft: health must not break the web layer
            return {"enabled": True, "ok": False, "error": type(exc).__name__}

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
        iou=detector.iou,
        max_det=detector.max_det,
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
