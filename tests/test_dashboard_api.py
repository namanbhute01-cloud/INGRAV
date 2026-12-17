"""Read-only dashboard API tests."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path

import pytest

from ingrav.apps.engine import VisionEngine
from ingrav.apps.web.app import create_app
from ingrav.contracts.status import VerificationStatus
from ingrav.foundation.storage.database import RecordStore
from ingrav.foundation.storage.database.detections import (
    DetectionRepository,
    ModelRunRepository,
)
from ingrav.foundation.storage.evidence.writer import EvidenceRepository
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
from ingrav.usecases.inbound_goods.pipeline import RECORD_TYPE
from ingrav.usecases.inbound_goods.transaction.reducer import new_document

try:
    from fastapi.testclient import TestClient
except RuntimeError:  # pragma: no cover - only when httpx2 is unavailable
    TestClient = None  # type: ignore[assignment,misc]

pytestmark = pytest.mark.skipif(
    TestClient is None, reason="FastAPI TestClient needs httpx2 (Python >= 3.11)"
)

CAPTURED = datetime(2026, 12, 15, 9, 41, 18, tzinfo=timezone.utc)


def _storage(tmp_path: Path) -> StorageConfig:
    return StorageConfig(
        db_path=tmp_path / "site.db",
        evidence_root=tmp_path / "events",
        export_root=tmp_path / "exports",
        export_on_shutdown=False,
    )


def _engine(tmp_path: Path, storage: StorageConfig | None) -> VisionEngine:
    app_config = AppConfig(
        timezone="UTC",
        data_dir=tmp_path / "data",
        web=WebConfig(preview_fps=10, preview_width=160),
        logging=LoggingConfig(level="WARNING", json=False),
    )
    camera = CameraConfig(
        id="C01",
        name="Gate Front",
        role="gate_entry",
        source=SourceConfig(type="file", url="data/samples/sample.mp4"),
        detector=DetectorConfig(backend="fake", classes=["truck"], conf=0.35),
        default_roi=ROIConfig(x=0.25, y=0.25, w=0.5, h=0.5, pad_pct=0.1),
    )
    return VisionEngine(
        app_config,
        CamerasConfig(cameras=[camera]),
        storage_config=storage,
    )


def _seed(store: RecordStore, storage: StorageConfig) -> None:
    run = ModelRunRepository(store).start(model_id="vehicle_fake", backend="fake")
    ModelRunRepository(store).finish(run.model_run_id)
    detection = DetectionRepository(store).append(
        class_name="truck",
        camera_id="C01",
        captured_at=CAPTURED,
        confidence=0.91,
        track_id=7,
        model_run_id=run.model_run_id,
        model_id=run.model_id,
        backend="fake",
        evidence_id="EV-0001",
        evidence_path="detections/trucks/2026-12-15_09-41-18_C01_track7_EV-0001.jpg",
        evidence_status="stored",
    )
    rel_path = "detections/trucks/2026-12-15_09-41-18_C01_track7_EV-0001.jpg"
    evidence = EvidenceRepository(store)
    evidence.create_pending(
        evidence_id="EV-0001",
        record_id=None,
        camera_id="C01",
        role="detection",
        kind="crop",
        rel_path=rel_path,
        captured_at=CAPTURED,
        class_name="truck",
        detection_id=detection.detection_id,
    )
    target = storage.evidence_root / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = b"fake-jpeg-bytes"
    target.write_bytes(payload)
    evidence.mark_stored(
        "EV-0001",
        sha256=hashlib.sha256(payload).hexdigest(),
        size=len(payload),
        width=320,
        height=180,
    )
    document = new_document(
        transaction_id="INV-2026-00001",
        entry_time=CAPTURED,
        cameras={"gate_front": "C01"},
        vehicle_class="truck",
    )
    store.create_record(
        RECORD_TYPE,
        document,
        record_id="INV-2026-00001",
        status=VerificationStatus.PENDING,
    )
    store.append_log(
        message_id="msg-1",
        kind="detection",
        source="test",
        observed_at=CAPTURED,
        received_at=CAPTURED,
        camera_id="C01",
        payload={"class_name": "truck"},
    )
    csv_path = storage.evidence_root / "detections" / "detections.csv"
    csv_path.write_text("detection_id,class_name\n1,truck\n", encoding="utf-8")


def _client(engine: VisionEngine, store: RecordStore) -> TestClient:
    engine._record_store = store
    return TestClient(create_app(engine))


def test_overview_and_lists(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    store = RecordStore(storage.db_path)
    _seed(store, storage)
    try:
        client = _client(_engine(tmp_path, storage), store)
        overview = client.get("/api/dashboard/overview")
        assert overview.status_code == 200
        body = overview.json()
        assert body["cameras"]["total"] == 1
        assert body["detections"]["available"] is True
        assert body["detections"]["total"] == 1
        assert body["detections"]["by_class"] == {"truck": 1}
        assert body["inbound"]["total"] == 1
        assert body["inbound"]["by_status"] == {"PENDING": 1}
        assert body["evidence"]["total"] == 1
        assert body["recent_detections"][0]["label"] == "DET-000001"
        assert body["recent_visits"][0]["id"] == "INV-2026-00001"

        detections = client.get("/api/dashboard/detections", params={"class": "truck"}).json()
        assert detections["total"] == 1
        item = detections["items"][0]
        assert item["camera_name"] == "Gate Front"
        assert item["model"]["id"] == "vehicle_fake"
        assert item["evidence"]["url"] == "/api/dashboard/evidence/EV-0001/file"

        missing = client.get("/api/dashboard/detections", params={"class": "bus"}).json()
        assert missing["total"] == 0
        assert missing["items"] == []

        visits = client.get("/api/dashboard/visits").json()
        assert visits["total"] == 1
        visit = visits["items"][0]
        assert visit["plate"] is None
        assert visit["plate_status"] == "PENDING"
        assert visit["camera_id"] == "C01"
        assert visit["checklist"]["identity"] == "PENDING"

        evidence = client.get("/api/dashboard/evidence").json()
        assert evidence["total"] == 1
        assert evidence["items"][0]["url"] == "/api/dashboard/evidence/EV-0001/file"

        models = client.get("/api/dashboard/models").json()
        assert models["cameras"][0]["detector"]["model"].endswith("vehicle_yolo26n.pt")
        assert models["model_runs"][0]["model_id"] == "vehicle_fake"
        assert models["anpr"]["enabled"] is False

        logs = client.get("/api/dashboard/logs").json()
        assert logs["items"][0]["message_id"] == "msg-1"
    finally:
        store.close()


def test_evidence_file_and_generated_csv(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    store = RecordStore(storage.db_path)
    _seed(store, storage)
    try:
        client = _client(_engine(tmp_path, storage), store)
        image = client.get("/api/dashboard/evidence/EV-0001/file")
        assert image.status_code == 200
        assert image.content == b"fake-jpeg-bytes"
        assert image.headers["content-type"] == "image/jpeg"
        assert image.headers["cache-control"] == "private, max-age=3600"

        csv_response = client.get("/api/dashboard/detections/export.csv")
        assert csv_response.status_code == 200
        assert csv_response.text.startswith("detection_id,class_name")
        assert "attachment" in csv_response.headers["content-disposition"]

        missing = client.get("/api/dashboard/evidence/EV-MISSING/file")
        assert missing.status_code == 404
    finally:
        store.close()


def test_visits_state_filter(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    store = RecordStore(storage.db_path)
    _seed(store, storage)
    try:
        client = _client(_engine(tmp_path, storage), store)
        assert client.get("/api/dashboard/visits", params={"state": "open"}).json()["total"] == 1
        assert client.get("/api/dashboard/visits", params={"state": "closed"}).json()["total"] == 0
        invalid = client.get("/api/dashboard/visits", params={"state": "lost"})
        assert invalid.status_code == 422
    finally:
        store.close()


def test_storage_disabled_returns_503_and_honest_overview(tmp_path: Path) -> None:
    engine = _engine(tmp_path, None)
    client = TestClient(create_app(engine))
    overview = client.get("/api/dashboard/overview")
    assert overview.status_code == 200
    body = overview.json()
    assert body["detections"] == {
        "available": False,
        "total": 0,
        "by_class": {},
        "last_captured_at": None,
    }
    assert body["storage"]["enabled"] is False
    for path in ("/api/dashboard/detections", "/api/dashboard/visits", "/api/dashboard/evidence"):
        response = client.get(path)
        assert response.status_code == 503


def test_dashboard_cors_preflight(tmp_path: Path) -> None:
    engine = _engine(tmp_path, None)
    client = TestClient(create_app(engine))
    response = client.options(
        "/api/health",
        headers={
            "Origin": "http://localhost:8081",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:8081"
