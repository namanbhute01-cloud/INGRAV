"""Live Module 03 wiring: model runs, detections and detection evidence."""

from __future__ import annotations

import csv
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest

from drive_fakes import DRIVE_ACCOUNT, FakeDriveGateway
from ingrav.apps.detection_storage import DetectionRecorder
from ingrav.apps.engine import VisionEngine
from ingrav.capabilities.tracking.iou import TrackedDetection
from ingrav.contracts.records import EvidenceStatus
from ingrav.contracts.types import PRect
from ingrav.foundation.detection.backends.fake import FakeBackend
from ingrav.foundation.detection.types import Detection, FrameImage
from ingrav.foundation.storage.database.detections import DetectionRepository
from ingrav.foundation.storage.evidence import EvidenceRepository
from ingrav.foundation.storage.records import RecordStore
from ingrav.foundation.video_source.reader import FramePacket
from ingrav.runtime.config import (
    AppConfig,
    CameraConfig,
    CamerasConfig,
    DetectorConfig,
    LoggingConfig,
    SourceConfig,
    WebConfig,
)
from ingrav.runtime.roi import ROIConfig
from ingrav.runtime.storage_config import DriveArchiveConfig, StorageConfig

WHEN = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)


def _packet(frame: FrameImage | None = None, *, seq: int = 7) -> FramePacket:
    if frame is None:
        frame = np.full((120, 320, 3), 35, dtype=np.uint8)
    return FramePacket(
        seq=seq,
        frame=frame,
        captured_monotonic=time.monotonic(),
        captured_wall=WHEN,
        frame_index=seq,
        media_time_s=None,
    )


def _tracked(
    track_id: int = 1,
    *,
    class_name: str = "truck",
    box: PRect | None = None,
) -> TrackedDetection:
    return TrackedDetection(
        track_id=track_id,
        detection=Detection(
            box=box or PRect(10, 10, 60, 70),
            conf=0.9,
            class_name=class_name,
        ),
    )


@pytest.fixture
def store(tmp_path: Path) -> RecordStore:
    value = RecordStore(tmp_path / "site.db")
    try:
        yield value
    finally:
        value.close()


def test_all_policy_stores_detections_and_one_crop_per_track(
    store: RecordStore, tmp_path: Path
) -> None:
    recorder = DetectionRecorder(
        store,
        tmp_path / "events",
        detections_policy="all",
    )
    run_id = recorder.start_model_run(
        "CAM_01", model_id="vehicle_fake", backend="fake", device="cpu"
    )
    assert run_id is not None
    recorder.accept("CAM_01", _packet(), [_tracked()])
    recorder.accept("CAM_01", _packet(seq=8), [_tracked()])
    assert recorder.wait_idle()

    assert recorder.detections.count() == 2
    rows = recorder.detections.list_for_camera("CAM_01")
    assert {row.model_run_id for row in rows} == {run_id}
    assert {row.frame_id for row in rows} == {7, 8}
    assert all(row.record_id is None for row in rows)
    assert all(row.track_id == 1 for row in rows)
    assert all(row.backend == "fake" for row in rows)
    assert sum(row.evidence_status == "stored" for row in rows) == 1

    evidence = EvidenceRepository(store).list_unassigned(camera_id="CAM_01")
    assert len(evidence) == 1
    assert evidence[0].status.value == "stored"
    assert evidence[0].role == "detection"
    assert evidence[0].record_id is None
    assert evidence[0].class_name == "truck"
    assert evidence[0].rel_path.startswith("detections/trucks/")
    assert evidence[0].rel_path.endswith(f"track_0001_{evidence[0].evidence_id}.jpg")
    assert "2026-06-01_" in evidence[0].rel_path
    assert "CAM_01" in evidence[0].rel_path
    assert "/2026/" not in evidence[0].rel_path
    assert (tmp_path / "events" / evidence[0].rel_path).is_file()
    linked = next(row for row in rows if row.evidence_id == evidence[0].evidence_id)
    assert linked.evidence_path == evidence[0].rel_path
    assert evidence[0].detection_id == linked.detection_id


def test_events_only_persists_nothing_without_a_record(store: RecordStore, tmp_path: Path) -> None:
    recorder = DetectionRecorder(
        store,
        tmp_path / "events",
        detections_policy="events_only",
    )
    recorder.accept("CAM_01", _packet(), [_tracked()])
    assert recorder.wait_idle()
    assert recorder.detections.count() == 0
    assert EvidenceRepository(store).list_all() == []


def test_events_only_persists_detections_linked_to_a_record(
    store: RecordStore, tmp_path: Path
) -> None:
    recorder = DetectionRecorder(
        store,
        tmp_path / "events",
        detections_policy="events_only",
    )
    recorder.accept("CAM_01", _packet(), [_tracked()], record_id="INV-1")
    assert recorder.wait_idle()
    rows = recorder.detections.list_for_camera("CAM_01")
    assert len(rows) == 1 and rows[0].record_id == "INV-1"
    evidence = EvidenceRepository(store).list_all()
    assert len(evidence) == 1
    assert evidence[0].record_id == "INV-1"
    assert evidence[0].rel_path.startswith("detections/trucks/")


def test_off_policy_persists_nothing(store: RecordStore, tmp_path: Path) -> None:
    recorder = DetectionRecorder(store, tmp_path / "events", detections_policy="off")
    recorder.accept("CAM_01", _packet(), [_tracked()], record_id="INV-1")
    assert recorder.wait_idle()
    assert recorder.detections.count() == 0
    assert EvidenceRepository(store).list_all() == []
    assert not (tmp_path / "events").exists()


def test_empty_tracked_list_is_a_noop(store: RecordStore, tmp_path: Path) -> None:
    recorder = DetectionRecorder(store, tmp_path / "events", detections_policy="all")
    recorder.accept("CAM_01", _packet(), [])
    assert recorder.wait_idle()
    assert recorder.detections.count() == 0
    assert EvidenceRepository(store).list_unassigned() == []


def test_failed_evidence_is_recorded_not_hidden(store: RecordStore, tmp_path: Path) -> None:
    blocker = tmp_path / "blocked"
    blocker.write_text("not a directory")
    recorder = DetectionRecorder(
        store,
        blocker,
        detections_policy="all",
    )
    recorder.accept("CAM_01", _packet(), [_tracked()])
    assert recorder.wait_idle()
    assert recorder.detections.count() == 1
    rows = recorder.detections.list_for_camera("CAM_01")
    assert rows[0].evidence_status == "failed"
    assert rows[0].evidence_path is None
    evidence = EvidenceRepository(store).list_by_status(EvidenceStatus.FAILED)
    assert len(evidence) == 1
    assert evidence[0].error


def test_first_mode_keeps_only_the_first_crop(store: RecordStore, tmp_path: Path) -> None:
    recorder = DetectionRecorder(
        store,
        tmp_path / "events",
        detections_policy="all",
        detection_image_mode="first",
    )
    for seq in (1, 2, 3):
        recorder.accept("CAM_01", _packet(seq=seq), [_tracked()])
    assert recorder.wait_idle()
    assert recorder.detections.count() == 3
    evidence = EvidenceRepository(store).list_unassigned()
    assert len(evidence) == 1
    assert evidence[0].kind == "first"


def test_interval_mode_respects_the_capture_interval(store: RecordStore, tmp_path: Path) -> None:
    recorder = DetectionRecorder(
        store,
        tmp_path / "events",
        detections_policy="all",
        detection_image_mode="interval",
        capture_interval_s=0.05,
    )
    recorder.accept("CAM_01", _packet(seq=1), [_tracked()])
    # Accept the second sample in the same interval without waiting for the
    # worker: the gate is measured at acceptance time, so a loaded machine
    # must not stretch the gap past ``capture_interval_s``.
    recorder.accept("CAM_01", _packet(seq=2), [_tracked()])
    assert recorder.wait_idle()
    # The interval is measured on the acceptance clock; leave a wide margin so
    # a loaded CI runner cannot compress it below the threshold.
    time.sleep(0.2)
    recorder.accept("CAM_01", _packet(seq=3), [_tracked()])
    assert recorder.wait_idle()
    evidence = EvidenceRepository(store).list_unassigned()
    assert len(evidence) == 2
    assert all(item.kind == "interval" for item in evidence)


def test_all_mode_keeps_up_to_the_per_track_limit(store: RecordStore, tmp_path: Path) -> None:
    recorder = DetectionRecorder(
        store,
        tmp_path / "events",
        detections_policy="all",
        detection_image_mode="all",
        max_images_per_track=2,
    )
    for seq in (1, 2, 3):
        recorder.accept("CAM_01", _packet(seq=seq), [_tracked()])
    assert recorder.wait_idle()
    evidence = EvidenceRepository(store).list_unassigned()
    assert len(evidence) == 2
    assert recorder.health()["images"]["skipped"] == 1


def test_best_mode_keeps_one_sharp_crop_at_finish(store: RecordStore, tmp_path: Path) -> None:
    recorder = DetectionRecorder(
        store,
        tmp_path / "events",
        detections_policy="all",
        detection_image_mode="best",
        capture_interval_s=0.25,
    )
    recorder.accept("CAM_01", _packet(), [_tracked()])
    recorder.accept("CAM_01", _packet(seq=8), [_tracked()])
    recorder.finish()
    evidence = EvidenceRepository(store).list_unassigned()
    assert len(evidence) == 1
    assert evidence[0].kind == "best"
    assert evidence[0].status.value == "stored"


def test_save_crops_switch_keeps_rows_without_images(store: RecordStore, tmp_path: Path) -> None:
    recorder = DetectionRecorder(
        store,
        tmp_path / "events",
        detections_policy="all",
        save_detection_crops=False,
    )
    recorder.accept("CAM_01", _packet(), [_tracked()])
    assert recorder.wait_idle()
    assert recorder.detections.count() == 1
    assert EvidenceRepository(store).list_all() == []
    assert not (tmp_path / "events" / "detections").exists()


def test_crop_is_clamped_to_the_frame(store: RecordStore, tmp_path: Path) -> None:
    recorder = DetectionRecorder(
        store,
        tmp_path / "events",
        detections_policy="all",
    )
    recorder.accept(
        "CAM_01",
        _packet(),
        [_tracked(box=PRect(-20, -20, 500, 500))],
    )
    assert recorder.wait_idle()
    evidence = EvidenceRepository(store).list_unassigned()
    assert len(evidence) == 1
    saved = cv2.imread(
        str(tmp_path / "events" / evidence[0].rel_path),
        cv2.IMREAD_COLOR,
    )
    assert saved is not None
    assert saved.shape == (120, 320, 3)


def test_missing_or_unsafe_class_falls_back_to_unknown(store: RecordStore, tmp_path: Path) -> None:
    recorder = DetectionRecorder(
        store,
        tmp_path / "events",
        detections_policy="all",
    )
    recorder.accept("CAM_01", _packet(), [_tracked(class_name="../../etc")])
    assert recorder.wait_idle()
    evidence = EvidenceRepository(store).list_unassigned()
    assert len(evidence) == 1
    assert evidence[0].class_name == "unknown"
    assert evidence[0].rel_path.startswith("detections/unknown/")


def test_class_alias_is_canonicalised_for_the_folder(store: RecordStore, tmp_path: Path) -> None:
    recorder = DetectionRecorder(
        store,
        tmp_path / "events",
        detections_policy="all",
    )
    recorder.accept("CAM_01", _packet(), [_tracked(class_name="lorry")])
    assert recorder.wait_idle()
    row = recorder.detections.list_for_camera("CAM_01")[0]
    assert row.class_name == "truck"
    assert row.original_class_name == "lorry"
    evidence = EvidenceRepository(store).list_unassigned()
    assert evidence[0].rel_path.startswith("detections/trucks/")


def test_full_queue_drops_jobs_without_raising(store: RecordStore, tmp_path: Path) -> None:
    import threading

    recorder = DetectionRecorder(
        store,
        tmp_path / "events",
        detections_policy="all",
        queue_size=1,
    )
    release = threading.Event()
    recorder._process = lambda _job: release.wait(timeout=5.0)  # type: ignore[method-assign]
    for seq in (1, 2, 3):
        recorder.accept("CAM_01", _packet(seq=seq), [_tracked()])
    health = recorder.health()
    assert health["queue_dropped"] >= 1
    assert health["last_error"] is not None
    release.set()
    assert recorder.wait_idle()
    recorder.finish()


def test_finish_closes_runs_and_close_errors_are_swallowed(tmp_path: Path) -> None:
    store = RecordStore(tmp_path / "site.db")
    recorder = DetectionRecorder(store, tmp_path / "events", detections_policy="all")
    run_id = recorder.start_model_run("CAM_01", model_id="fake", backend="fake")
    recorder.finish()
    recorder.finish()
    assert run_id is not None
    run = recorder.model_runs.get(run_id)
    assert run is not None and run.ended_at is not None

    store.close()
    recorder.accept("CAM_01", _packet(), [_tracked()])  # must not raise


def test_health_reports_policy_and_counts(store: RecordStore, tmp_path: Path) -> None:
    recorder = DetectionRecorder(store, tmp_path / "events", detections_policy="all")
    recorder.accept("CAM_01", _packet(), [_tracked()])
    assert recorder.wait_idle()
    health = recorder.health()
    assert health["enabled"] is True
    assert health["detections_policy"] == "all"
    assert health["detections"] == 1
    assert health["evidence"] == 1
    assert health["evidence_status"] == {"stored": 1}
    assert health["queue_depth"] == 0


def _fake_script(image: FrameImage, call_number: int) -> list[Detection]:
    del call_number
    height, width = image.shape[:2]
    return [Detection(box=PRect(0, 0, int(width), int(height)), conf=0.9, class_name="truck")]


def _two_class_script(image: FrameImage, call_number: int) -> list[Detection]:
    del call_number
    height, width = image.shape[:2]
    split = int(width) // 2
    return [
        Detection(box=PRect(0, 0, split - 4, int(height)), conf=0.9, class_name="car"),
        Detection(
            box=PRect(split + 4, 0, int(width), int(height)),
            conf=0.85,
            class_name="truck",
        ),
    ]


def _engine(
    tmp_path: Path,
    clip: str,
    storage: StorageConfig,
    *,
    script: Callable[[FrameImage, int], list[Detection]] = _fake_script,
    classes: list[str] | None = None,
    drive_factory: Callable[[DriveArchiveConfig], object] | None = None,
) -> VisionEngine:
    app_config = AppConfig(
        timezone="UTC",
        data_dir=tmp_path / "data",
        web=WebConfig(preview_fps=10, preview_width=160),
        logging=LoggingConfig(level="WARNING", json=False),
    )
    camera = CameraConfig(
        id="CAM_01",
        name="Test gate",
        source=SourceConfig(type="file", url=clip, loop=True, pace="realtime"),
        detector=DetectorConfig(
            backend="fake",
            classes=classes if classes is not None else ["truck"],
            conf=0.35,
        ),
        default_roi=ROIConfig(x=0.25, y=0.25, w=0.5, h=0.5, pad_pct=0.1),
    )
    return VisionEngine(
        app_config,
        CamerasConfig(cameras=[camera]),
        backend_factory=lambda _camera: FakeBackend(script=script),
        storage_config=storage,
        drive_gateway_factory=drive_factory,  # type: ignore[arg-type]
    )


def test_engine_persists_detection_provenance_and_evidence(
    sample_clip: Path, tmp_path: Path
) -> None:
    storage = StorageConfig(
        db_path=tmp_path / "site.db",
        evidence_root=tmp_path / "events",
        export_root=tmp_path / "exports",
        detections_policy="all",
        csv_auto_export=False,
        export_on_shutdown=True,
    )
    engine = _engine(tmp_path, str(sample_clip), storage)
    engine.start()
    try:
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if engine.storage_health().get("detections", 0) > 0:
                break
            time.sleep(0.05)
        else:  # pragma: no cover - only on a very slow machine
            raise AssertionError("engine never persisted a detection")
    finally:
        engine.stop()

    store = RecordStore(storage.db_path)
    try:
        with store._lock:
            runs = store.connection.execute("SELECT * FROM model_runs").fetchall()
            detections = store.connection.execute("SELECT * FROM detections").fetchall()
            evidence_rows = store.connection.execute("SELECT * FROM evidence_files").fetchall()
        assert len(runs) == 1
        assert runs[0]["model_id"] == "models/weights/vehicle_yolo26n.pt"
        assert runs[0]["backend"] == "fake"
        assert runs[0]["ended_at"] is not None
        assert len(detections) >= 1
        assert all(row["camera_id"] == "CAM_01" for row in detections)
        assert all(row["model_run_id"] == runs[0]["model_run_id"] for row in detections)
        evidence = EvidenceRepository(store).list_unassigned(camera_id="CAM_01")
        assert evidence and all(item.status.value == "stored" for item in evidence)
        assert all((storage.evidence_root / item.rel_path).is_file() for item in evidence)
        assert evidence_rows
        assert any(row["rel_path"].startswith("detections/trucks/") for row in evidence_rows)
    finally:
        store.close()

    # The shutdown export regenerates the one combined CSV beside the images.
    assert (storage.evidence_root / "detections" / "detections.csv").is_file()
    assert not (storage.export_root / "evidence_index.csv").exists()
    assert not (storage.export_root / "model_runs.csv").exists()


def test_engine_does_not_write_to_the_legacy_detectedstuff_folder(
    sample_clip: Path, tmp_path: Path
) -> None:
    storage = StorageConfig(
        db_path=tmp_path / "site.db",
        evidence_root=tmp_path / "events",
        detections_policy="all",
        export_on_shutdown=False,
    )
    engine = _engine(tmp_path, str(sample_clip), storage)
    engine.start()
    try:
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if engine.storage_health().get("detections", 0) > 0:
                break
            time.sleep(0.05)
    finally:
        engine.stop()
    assert not (tmp_path / "data" / "detectedstuff").exists()


def test_engine_writes_car_and_truck_folders_rows_and_csvs(
    sample_clip: Path, tmp_path: Path
) -> None:
    storage = StorageConfig(
        db_path=tmp_path / "site.db",
        evidence_root=tmp_path / "events",
        export_root=tmp_path / "exports",
        detections_policy="all",
        detection_image_mode="all",
        max_images_per_track=3,
        export_on_shutdown=True,
    )
    engine = _engine(
        tmp_path,
        str(sample_clip),
        storage,
        script=_two_class_script,
        classes=["car", "truck"],
    )
    engine.start()
    try:
        deadline = time.monotonic() + 20.0
        classes: set[str] = set()
        while time.monotonic() < deadline:
            for name in ("cars", "trucks"):
                if (storage.evidence_root / "detections" / name).is_dir():
                    classes.add(name)
            if classes == {"cars", "trucks"}:
                break
            time.sleep(0.05)
        else:  # pragma: no cover - only on a very slow machine
            raise AssertionError(f"engine never wrote both class folders: {classes}")
    finally:
        engine.stop()

    for name in ("cars", "trucks"):
        files = list((storage.evidence_root / "detections" / name).glob("*.jpg"))
        assert files, f"no detection evidence under {name}"
        assert all(path.stat().st_size > 0 for path in files)
        assert all("track_" in path.name for path in files)

    store = RecordStore(storage.db_path)
    try:
        rows = DetectionRepository(store).list_all()
        assert {row.class_name for row in rows} == {"car", "truck"}
        assert all(row.track_id is not None for row in rows)
        evidence = EvidenceRepository(store).list_all()
        assert {item.class_name for item in evidence} == {"car", "truck"}
        assert all(item.status.value == "stored" for item in evidence)
        assert all(item.rel_path.startswith("detections/") for item in evidence)
        assert all(item.rel_path.count("/") == 2 for item in evidence)
    finally:
        store.close()

    dataset = storage.evidence_root / "detections" / "detections.csv"
    with dataset.open(encoding="utf-8", newline="") as handle:
        detection_rows = list(csv.DictReader(handle))
    assert {row["class_name"] for row in detection_rows} == {"car", "truck"}
    assert all(row["evidence_file_exists"] == "yes" for row in detection_rows)
    assert not (storage.export_root / "evidence_index.csv").exists()
    assert not (storage.export_root / "model_runs.csv").exists()


def test_disabled_storage_leaves_the_engine_unchanged(sample_clip: Path, tmp_path: Path) -> None:
    storage = StorageConfig(
        backend="none",
        db_path=tmp_path / "site.db",
        evidence_root=tmp_path / "events",
    )
    engine = _engine(tmp_path, str(sample_clip), storage)
    engine.start()
    try:
        assert engine.storage_health() == {"enabled": False, "reason": "disabled"}
    finally:
        engine.stop()
    assert not storage.db_path.exists()


def test_engine_archives_detection_evidence_then_deletes_the_local_copy(
    sample_clip: Path, tmp_path: Path
) -> None:
    from ingrav.foundation.storage.archive.outbox import ArchiveOutbox

    drive = DriveArchiveConfig(
        enabled=True,
        root_folder_id="drive-root",
        account_email=DRIVE_ACCOUNT,
        upload_interval_s=0.05,
        batch_size=5,
        lease_s=60.0,
        delete_local=True,
    )
    storage = StorageConfig(
        db_path=tmp_path / "site.db",
        evidence_root=tmp_path / "events",
        export_root=tmp_path / "exports",
        detections_policy="all",
        export_on_shutdown=False,
        drive=drive,
    )
    gateway = FakeDriveGateway()
    gateway.folders[("INGRAV_ARCHIVE", None)] = "drive-root"
    engine = _engine(
        tmp_path,
        str(sample_clip),
        storage,
        drive_factory=lambda _config: gateway,
    )
    engine.start()
    try:
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            archive = engine.storage_health().get("archive", {})
            outbox = archive.get("outbox", {}) if isinstance(archive, dict) else {}
            if isinstance(outbox, dict) and outbox.get("local_deleted", 0) > 0:
                break
            time.sleep(0.05)
        else:  # pragma: no cover - only on a very slow machine
            raise AssertionError("engine never archived a detection image")
        health = engine.storage_health()["archive"]
        assert health["enabled"] is True
        assert health["ready"] is True
    finally:
        engine.stop()

    assert gateway.uploads
    assert all(
        gateway.folder_path(str(upload["parent_id"]))[:2] == ("INGRAV_ARCHIVE", "detections")
        for upload in gateway.uploads
    )
    store = RecordStore(storage.db_path)
    try:
        outbox = ArchiveOutbox(store)
        deleted = [item for item in outbox.list_all() if item.status.value == "local_deleted"]
        assert deleted
        evidence = {item.evidence_id: item for item in EvidenceRepository(store).list_all()}
        for item in deleted:
            assert not (storage.evidence_root / evidence[item.evidence_id].rel_path).exists()
        assert len(gateway.uploads) >= len(deleted)
    finally:
        store.close()
