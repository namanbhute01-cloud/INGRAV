"""Live Module 03 wiring: model runs, detections and unassigned evidence."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from ingrav.apps.detection_storage import DetectionRecorder
from ingrav.apps.engine import VisionEngine
from ingrav.capabilities.tracking.iou import TrackedDetection
from ingrav.contracts.records import EvidenceStatus
from ingrav.contracts.types import PRect
from ingrav.foundation.detection.backends.fake import FakeBackend
from ingrav.foundation.detection.types import Detection, FrameImage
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
from ingrav.runtime.storage_config import StorageConfig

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


def _tracked(track_id: int = 1, *, class_name: str = "truck") -> TrackedDetection:
    return TrackedDetection(
        track_id=track_id,
        detection=Detection(
            box=PRect(10, 10, 60, 70),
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

    assert recorder.detections.count() == 2
    rows = recorder.detections.list_for_camera("CAM_01")
    assert {row.model_run_id for row in rows} == {run_id}
    assert {row.frame_id for row in rows} == {7, 8}
    assert all(row.record_id is None for row in rows)

    evidence = EvidenceRepository(store).list_unassigned(camera_id="CAM_01")
    assert len(evidence) == 1
    assert evidence[0].status.value == "stored"
    assert evidence[0].role == "detection"
    assert evidence[0].record_id is None
    assert (tmp_path / "events" / evidence[0].rel_path).is_file()


def test_events_only_links_nothing_until_zone_events_exist(
    store: RecordStore, tmp_path: Path
) -> None:
    recorder = DetectionRecorder(
        store,
        tmp_path / "events",
        detections_policy="events_only",
    )
    recorder.accept("CAM_01", _packet(), [_tracked()])
    assert recorder.detections.count() == 0
    assert len(EvidenceRepository(store).list_unassigned()) == 1


def test_off_policy_keeps_evidence_but_no_detection_rows(
    store: RecordStore, tmp_path: Path
) -> None:
    recorder = DetectionRecorder(store, tmp_path / "events", detections_policy="off")
    recorder.accept("CAM_01", _packet(), [_tracked()])
    assert recorder.detections.count() == 0
    assert len(EvidenceRepository(store).list_unassigned()) == 1


def test_empty_tracked_list_is_a_noop(store: RecordStore, tmp_path: Path) -> None:
    recorder = DetectionRecorder(store, tmp_path / "events", detections_policy="all")
    recorder.accept("CAM_01", _packet(), [])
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
    assert recorder.detections.count() == 1
    evidence = EvidenceRepository(store).list_by_status(EvidenceStatus.FAILED)
    assert len(evidence) == 1
    assert evidence[0].error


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
    health = recorder.health()
    assert health["enabled"] is True
    assert health["detections_policy"] == "all"
    assert health["detections"] == 1


def _fake_script(image: FrameImage, call_number: int) -> list[Detection]:
    del call_number
    height, width = image.shape[:2]
    return [Detection(box=PRect(0, 0, int(width), int(height)), conf=0.9, class_name="truck")]


def _engine(tmp_path: Path, clip: str, storage: StorageConfig) -> VisionEngine:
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
        detector=DetectorConfig(backend="fake", classes=["truck"], conf=0.35),
        default_roi=ROIConfig(x=0.25, y=0.25, w=0.5, h=0.5, pad_pct=0.1),
    )
    return VisionEngine(
        app_config,
        CamerasConfig(cameras=[camera]),
        backend_factory=lambda _camera: FakeBackend(script=_fake_script),
        storage_config=storage,
    )


def test_engine_persists_detection_provenance_and_evidence(
    sample_clip: Path, tmp_path: Path
) -> None:
    storage = StorageConfig(
        db_path=tmp_path / "site.db",
        evidence_root=tmp_path / "events",
        detections_policy="all",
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
        assert len(runs) == 1
        assert runs[0]["model_id"] == "models/yolo26n.pt"
        assert runs[0]["backend"] == "fake"
        assert runs[0]["ended_at"] is not None
        assert len(detections) >= 1
        assert all(row["camera_id"] == "CAM_01" for row in detections)
        assert all(row["model_run_id"] == runs[0]["model_run_id"] for row in detections)
        evidence = EvidenceRepository(store).list_unassigned(camera_id="CAM_01")
        assert evidence and all(item.status.value == "stored" for item in evidence)
        assert all((storage.evidence_root / item.rel_path).is_file() for item in evidence)
    finally:
        store.close()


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
