"""Engine wiring: a closed gate tracklet opens exactly one visit and record."""

from __future__ import annotations

import time
from pathlib import Path

from ingrav.apps.engine import VisionEngine
from ingrav.contracts.types import PRect
from ingrav.foundation.detection.backends.fake import FakeBackend
from ingrav.foundation.detection.types import Detection, FrameImage
from ingrav.foundation.storage.database import RecordStore, VisitRepository
from ingrav.runtime.config import (
    AppConfig,
    CameraConfig,
    CamerasConfig,
    DetectorConfig,
    LoggingConfig,
    MultiCameraConfig,
    SourceConfig,
    WebConfig,
)
from ingrav.runtime.roi import ROIConfig
from ingrav.runtime.storage_config import StorageConfig

ROLE = "gate_entry"


def _fake_script(image: FrameImage, call_number: int) -> list[Detection]:
    del call_number
    height, width = image.shape[:2]
    return [Detection(box=PRect(0, 0, int(width), int(height)), conf=0.9, class_name="truck")]


def _engine(
    tmp_path: Path,
    clip: str,
    storage: StorageConfig,
    *,
    role: str | None = ROLE,
) -> VisionEngine:
    app_config = AppConfig(
        timezone="UTC",
        data_dir=tmp_path / "data",
        web=WebConfig(preview_fps=10, preview_width=160),
        logging=LoggingConfig(level="WARNING", json=False),
    )
    camera = CameraConfig(
        id="C01",
        name="Test gate",
        role=role,
        source=SourceConfig(type="file", url=clip, loop=True, pace="realtime"),
        detector=DetectorConfig(backend="fake", classes=["truck"], conf=0.35),
        default_roi=ROIConfig(x=0.25, y=0.25, w=0.5, h=0.5, pad_pct=0.1),
    )
    return VisionEngine(
        app_config,
        CamerasConfig(
            cameras=[camera],
            multicamera=MultiCameraConfig(association_mode="review_only"),
        ),
        backend_factory=lambda _camera: FakeBackend(script=_fake_script),
        storage_config=storage,
    )


def _run_until_detection(engine: VisionEngine) -> dict[str, object]:
    engine.start()
    health: dict[str, object] = {}
    try:
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if engine.storage_health().get("detections", 0) > 0:
                break
            time.sleep(0.05)
        else:  # pragma: no cover - only on a very slow machine
            raise AssertionError("engine never persisted a detection")
        health = engine.health()
    finally:
        engine.stop()
    return health


def _storage(tmp_path: Path) -> StorageConfig:
    return StorageConfig(
        db_path=tmp_path / "site.db",
        evidence_root=tmp_path / "events",
        export_on_shutdown=False,
    )


def test_engine_flushes_a_gate_tracklet_into_one_visit(sample_clip: Path, tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    engine = _engine(tmp_path, str(sample_clip), storage)
    health = _run_until_detection(engine)

    with RecordStore(storage.db_path) as store:
        visits = VisitRepository(store)
        assert visits.count() == 1
        (visit,) = visits.open_visits()
        assert visit.gate_camera_id == "C01"
        assert visit.entry_tracklet_id.startswith("TRK-")
        assert visit.entry_at == visit.last_seen
        records = store.list_records(record_type="inbound_visit")
        assert [record.record_id for record in records] == [visit.record_id]

    assert health["multicamera"]["enabled"] is True


def test_engine_without_a_gate_role_creates_no_visit(sample_clip: Path, tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    engine = _engine(tmp_path, str(sample_clip), storage, role=None)
    health = _run_until_detection(engine)

    with RecordStore(storage.db_path) as store:
        assert VisitRepository(store).count() == 0
        assert store.list_records(record_type="inbound_visit") == []

    assert health["multicamera"] == {"enabled": False}
