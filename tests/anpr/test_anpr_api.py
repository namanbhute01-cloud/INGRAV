"""P1.F acceptance tests A-18..A-25: plate API, UI contract, privacy, failure."""

from __future__ import annotations

import csv
import io
import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from anpr_core.aggregate.aggregator import ConsensusPolicy
from anpr_core.config import AnprConfig, default_anpr_config_path, load_anpr_config
from anpr_core.detect.fake import FakePlateDetector
from anpr_core.errors import OcrError
from anpr_core.ocr.base import OcrResult
from anpr_core.ocr.fake import FakePlateOcr
from anpr_core.preprocess.plate import PreprocessConfig
from anpr_core.quality.gate import QualityThresholds
from anpr_core.scheduler import SchedulePolicy
from anpr_core.search.region import SearchPolicy
from industrial_vision.anpr.store import PlateListFilters, PlateStore
from industrial_vision.anpr.worker import AnprJob, AnprWorker
from industrial_vision.config import (
    AppConfig,
    CameraConfig,
    CamerasConfig,
    DetectorConfig,
    LoggingConfig,
    SourceConfig,
    WebConfig,
)
from industrial_vision.engine import VisionEngine
from industrial_vision.events.bus import EventBus
from industrial_vision.roi.roi_config import ROIConfig
from industrial_vision.storage.database import apply_app_migrations
from industrial_vision.web.app import create_app
from ingrav_contracts.types import PlateReading, PlateStatus, PRect, TrackedVehicle

try:
    from fastapi.testclient import TestClient
except RuntimeError:  # pragma: no cover - only when httpx2 is unavailable
    TestClient = None  # type: ignore[assignment,misc]

pytestmark = pytest.mark.skipif(
    TestClient is None, reason="FastAPI TestClient needs httpx2 (Python >= 3.11)"
)

BASE_TS = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
STATE_CODES = frozenset({"MH", "KA", "DL", "TN", "UP", "GJ", "WB", "TS"})


# ----------------------------------------------------------------- helpers
def _store(tmp_path: Path, **kwargs: object) -> PlateStore:
    path = tmp_path / "industrial_vision.db"
    apply_app_migrations(path)
    return PlateStore(path, **kwargs)  # type: ignore[arg-type]


def _anpr_config(*, enabled: bool = True, **updates: object) -> AnprConfig:
    config = load_anpr_config(default_anpr_config_path())
    return config.model_copy(update={"enabled": enabled, **updates})


def _engine(
    tmp_path: Path,
    *,
    enabled: bool = True,
    store: PlateStore | None = None,
    bus: EventBus | None = None,
    source: Path | None = None,
    camera_ids: tuple[str, ...] = ("CAM_01",),
    detector_backend: str = "fake",
) -> VisionEngine:
    app_config = AppConfig(
        timezone="UTC",
        data_dir=tmp_path,
        web=WebConfig(preview_fps=10, preview_width=160),
        logging=LoggingConfig(level="WARNING", json=False),
    )
    cameras = [
        CameraConfig(
            id=camera_id,
            name=f"Test gate {camera_id}",
            source=SourceConfig(
                type="file",
                url=str(source or tmp_path / "missing.mp4"),
                loop=True,
                pace="max",
            ),
            detector=DetectorConfig(backend=detector_backend, classes=["truck"]),
            default_roi=ROIConfig(x=0.10, y=0.10, w=0.80, h=0.80, pad_pct=0.10),
        )
        for camera_id in camera_ids
    ]
    return VisionEngine(
        app_config,
        CamerasConfig(cameras=cameras),
        anpr_config=_anpr_config(enabled=enabled),
        event_bus=bus,
        plate_store=store,
    )


def _reading(
    *,
    text: str | None = "MH12AB1234",
    track_id: int = 1,
    status: PlateStatus = PlateStatus.CONFIRMED,
    ts: datetime | None = None,
    confidence: float = 0.9,
    alternatives: tuple[tuple[str, float], ...] = (),
    plate_crop: str | None = None,
    vehicle_crop: str | None = None,
) -> PlateReading:
    seen = ts or BASE_TS
    return PlateReading(
        track_id=track_id,
        text_final=text,
        confidence=confidence,
        status=status,
        valid_format="standard" if text else "none",
        frames_used=3,
        agreement=0.8,
        alternatives=alternatives,
        first_seen=seen,
        last_seen=seen,
        best_plate_crop=plate_crop,
        best_vehicle_crop=vehicle_crop,
    )


def _add(
    store: PlateStore,
    *,
    text: str | None = "MH12AB1234",
    camera: str = "CAM_01",
    track_id: int = 1,
    status: PlateStatus = PlateStatus.CONFIRMED,
    ts: datetime | None = None,
    vehicle_class: str = "truck",
    plate_crop: str | None = None,
    vehicle_crop: str | None = None,
):
    return store.write_reading(
        camera,
        _reading(
            text=text,
            track_id=track_id,
            status=status,
            ts=ts,
            plate_crop=plate_crop,
            vehicle_crop=vehicle_crop,
        ),
        vehicle_class=vehicle_class,
        plate_crop_path=plate_crop,
        vehicle_crop_path=vehicle_crop,
    )


def _client(engine: VisionEngine) -> TestClient:
    """A client whose lifespan is not entered (no capture/worker threads)."""
    return TestClient(create_app(engine))


def _wait_until(predicate, *, timeout_s: float = 5.0, interval_s: float = 0.02) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(interval_s)
    raise AssertionError("condition was not met before the deadline")


def _worker(
    tmp_path: Path,
    store: PlateStore,
    bus: EventBus,
    *,
    ocr=None,
    detector=None,
    queue_size: int = 8,
) -> AnprWorker:
    return AnprWorker(
        "CAM_01",
        detector=detector or FakePlateDetector(),
        ocr=ocr or FakePlateOcr(text="MH12AB1234"),
        padded_roi=PRect(0, 0, 1280, 720),
        quality=QualityThresholds(min_width_px=80, min_height_px=18),
        search=SearchPolicy(vehicle_pad_pct=0.05),
        preprocess=PreprocessConfig(),
        schedule=SchedulePolicy(
            detect_every_n_samples=1,
            ocr_min_interval_s=0.0,
            max_ocr_per_track=20,
        ),
        consensus=ConsensusPolicy(
            min_frames=1,
            min_agreement=0.0,
            min_weight=0.0,
            char_vote=False,
            buffer_cap=10,
            stop_after_confirmed_extra=0,
        ),
        state_codes=STATE_CODES,
        store=store,
        event_bus=bus,
        evidence_directory=tmp_path / "evidence" / "plates",
        lost_timeout_s=0.05,
        queue_size=queue_size,
    )


def _job(index: int, *, box: PRect | None = None, ts: datetime | None = None) -> AnprJob:
    rng = np.random.default_rng(7 + index)
    image = rng.integers(30, 220, (720, 1280, 3), dtype=np.uint8)
    seen = ts or (BASE_TS + timedelta(milliseconds=250 * index))
    vehicle = TrackedVehicle(
        camera_id="CAM_01",
        frame_seq=index,
        ts=seen,
        track_id=1,
        class_name="truck",
        confidence=0.9,
        box=box or PRect(300, 300, 900, 650),
    )
    return AnprJob(
        camera_id="CAM_01",
        frame_seq=index,
        ts=seen,
        image_bgr=image,
        detections=(vehicle,),
    )


# ------------------------------------------------------------------- A-18
def test_a18_list_filter_paginate_detail_and_export(tmp_path: Path) -> None:
    store = _store(tmp_path)
    try:
        day1 = BASE_TS
        day3 = BASE_TS + timedelta(days=2)
        first = _add(store, text="MH12AB1234", track_id=1, ts=day1)
        second = _add(store, text="KA01CD5678", track_id=2, ts=day1 + timedelta(hours=1))
        third = _add(
            store,
            text=None,
            track_id=3,
            status=PlateStatus.UNREADABLE,
            ts=day3,
            vehicle_class="bus",
        )
        fourth = _add(
            store,
            text="DL02EF9012",
            track_id=4,
            status=PlateStatus.PROVISIONAL,
            ts=day3 + timedelta(hours=1),
            camera="CAM_02",
        )
        fifth = _add(store, text="TN03GH3456", track_id=5, ts=day3 + timedelta(hours=2))
        engine = _engine(tmp_path, store=store, bus=EventBus(), camera_ids=("CAM_01", "CAM_02"))
        client = _client(engine)

        response = client.get("/api/plates", params={"limit": 2})
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-store"
        page1 = response.json()
        assert [row["plate_id"] for row in page1["items"]] == [fifth.plate_id, fourth.plate_id]
        cursor = page1["next_before_plate_id"]
        assert cursor == fourth.plate_id

        page2 = client.get("/api/plates", params={"limit": 2, "before": cursor}).json()
        assert [row["plate_id"] for row in page2["items"]] == [third.plate_id, second.plate_id]
        page3 = client.get(
            "/api/plates", params={"limit": 2, "before": page2["next_before_plate_id"]}
        ).json()
        assert [row["plate_id"] for row in page3["items"]] == [first.plate_id]
        assert page3["next_before_plate_id"] is None

        unreadable = client.get("/api/plates", params={"status": "unreadable"}).json()
        assert [row["plate_id"] for row in unreadable["items"]] == [third.plate_id]
        both = client.get("/api/plates", params={"status": "unreadable,provisional"}).json()
        assert {row["plate_id"] for row in both["items"]} == {third.plate_id, fourth.plate_id}

        prefix = client.get("/api/plates", params={"q": "ka01"}).json()
        assert [row["plate_id"] for row in prefix["items"]] == [second.plate_id]

        by_camera = client.get("/api/plates", params={"camera": "CAM_02"}).json()
        assert [row["plate_id"] for row in by_camera["items"]] == [fourth.plate_id]

        # from/to select rows whose visibility interval overlaps the window.
        after = client.get(
            "/api/plates",
            params={"from": (BASE_TS + timedelta(days=1)).isoformat()},
        ).json()
        assert {row["plate_id"] for row in after["items"]} == {
            third.plate_id,
            fourth.plate_id,
            fifth.plate_id,
        }
        before = client.get(
            "/api/plates", params={"to": (BASE_TS + timedelta(hours=2)).isoformat()}
        ).json()
        assert {row["plate_id"] for row in before["items"]} == {first.plate_id, second.plate_id}

        detail = client.get(f"/api/plates/{first.plate_id}")
        assert detail.status_code == 200
        payload = detail.json()
        assert payload["text_auto"] == "MH12AB1234"
        assert payload["text_final"] == "MH12AB1234"
        assert payload["status"] == "confirmed"
        assert payload["camera_id"] == "CAM_01"
        assert payload["audit"] == []
        assert payload["plate_crop_url"] is None
        assert client.get("/api/plates/99999").status_code == 404
        assert client.get("/api/plates?camera=NOPE").status_code == 404

        csv_response = client.get("/api/plates/export.csv")
        assert csv_response.status_code == 200
        assert csv_response.headers["content-type"].startswith("text/csv")
        rows = list(csv.DictReader(io.StringIO(csv_response.text)))
        assert [row["plate_id"] for row in rows] == [
            str(first.plate_id),
            str(second.plate_id),
            str(third.plate_id),
            str(fourth.plate_id),
            str(fifth.plate_id),
        ]
        assert rows[4]["text_final"] == "TN03GH3456"

        jsonl_response = client.get("/api/plates/export.jsonl")
        assert jsonl_response.status_code == 200
        lines = [json.loads(line) for line in jsonl_response.text.splitlines() if line]
        assert len(lines) == 5
        assert lines[2]["status"] == "unreadable"
        assert lines[2]["text_final"] is None

        assert client.get("/api/plates", params={"status": "bogus"}).status_code == 422
        assert client.get("/api/plates", params={"from": "not-a-date"}).status_code == 422
        assert client.get("/api/plates", params={"limit": 0}).status_code == 422
    finally:
        store.close()


# ------------------------------------------------------------------- A-19
def test_a19_manual_correction_preserves_auto_text_and_writes_audit(tmp_path: Path) -> None:
    store = _store(tmp_path)
    try:
        record = _add(store, text="MH12AB1234", track_id=1)
        engine = _engine(tmp_path, store=store, bus=EventBus())
        client = _client(engine)

        response = client.patch(
            f"/api/plates/{record.plate_id}",
            json={"text_final": "MH12AB1235", "note": "operator read the crop"},
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["text_auto"] == "MH12AB1234"
        assert payload["text_final"] == "MH12AB1235"
        assert payload["status"] == "manual"
        assert payload["confidence"] == 1.0
        assert payload["corrected_by"] == "operator"
        assert payload["corrected_at"] is not None

        audit = client.get(f"/api/plates/{record.plate_id}").json()["audit"]
        assert len(audit) == 1
        assert audit[0]["action"] == "manual_correction"
        assert audit[0]["old_value"] == "MH12AB1234"
        assert audit[0]["new_value"] == "MH12AB1235"
        assert audit[0]["actor"] == "operator"

        assert (
            client.patch(
                f"/api/plates/{record.plate_id}", json={"text_final": "  ###  "}
            ).status_code
            == 422
        )
        assert (
            client.patch("/api/plates/99999", json={"text_final": "MH12AB1234"}).status_code == 404
        )
        assert (
            client.patch(
                f"/api/plates/{record.plate_id}", json={"text_final": "X", "extra": True}
            ).status_code
            == 422
        )
    finally:
        store.close()


def test_a18_merge_and_unmerge_are_reversible(tmp_path: Path) -> None:
    store = _store(tmp_path)
    try:
        target = _add(store, text="MH12AB1234", track_id=1)
        source = _add(
            store,
            text="MH12AB1235",
            track_id=2,
            ts=BASE_TS + timedelta(seconds=5),
        )
        # Near matches stay separate rows for the reviewer to resolve.
        detail_before = store.get_plate(source.plate_id)
        assert detail_before is not None
        assert detail_before.possible_duplicate_of == target.plate_id

        engine = _engine(tmp_path, store=store, bus=EventBus())
        client = _client(engine)

        merged = client.post(f"/api/plates/{source.plate_id}/merge", json={"into": target.plate_id})
        assert merged.status_code == 200
        payload = merged.json()
        assert payload["plate_id"] == target.plate_id
        assert payload["text_final"] == "MH12AB1234"
        assert payload["sightings"] == 2

        listed = client.get("/api/plates").json()["items"]
        assert [row["plate_id"] for row in listed] == [target.plate_id]
        detail = client.get(f"/api/plates/{source.plate_id}").json()
        assert detail["merged_into"] == target.plate_id

        restored = client.post(f"/api/plates/{source.plate_id}/unmerge")
        assert restored.status_code == 200
        assert restored.json()["merged_into"] is None
        listed = client.get("/api/plates").json()["items"]
        assert {row["plate_id"] for row in listed} == {target.plate_id, source.plate_id}
        audit = client.get(f"/api/plates/{source.plate_id}").json()["audit"]
        assert [entry["action"] for entry in audit][-2:] == ["merge", "unmerge"]
    finally:
        store.close()


def test_a18_live_stream_publishes_plate_events(tmp_path: Path) -> None:
    store = _store(tmp_path)
    try:
        bus = EventBus()
        record = _add(store, track_id=1)
        engine = _engine(tmp_path, store=store, bus=bus)
        client = _client(engine)

        with client.stream("GET", "/api/stream/plates") as response:
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("text/event-stream")
            bus.publish(
                "confirmed",
                plate_id=record.plate_id,
                payload={"plate_id": record.plate_id, "status": "confirmed"},
            )
            lines: list[str] = []
            for line in response.iter_lines():
                if line:
                    lines.append(line)
                if any(item.startswith("data:") for item in lines):
                    break

        stream = "\n".join(lines)
        assert "event: plate.confirmed" in stream
        assert f'"plate_id":{record.plate_id}' in stream
        assert "text_final" not in stream
    finally:
        store.close()


# ------------------------------------------------------------------- A-20
def test_a20_registry_survives_restart_without_duplicates(tmp_path: Path) -> None:
    path = tmp_path / "industrial_vision.db"
    apply_app_migrations(path)
    first_store = PlateStore(path, dedupe_window_s=3600.0)
    try:
        first = _add(first_store, text="MH12AB1234", track_id=7, ts=BASE_TS)
    finally:
        first_store.close()

    second_store = PlateStore(path, dedupe_window_s=3600.0)
    try:
        rows = second_store.list_plates(PlateListFilters()).rows
        assert [(row.plate_id, row.text_final) for row in rows] == [(first.plate_id, "MH12AB1234")]

        # The same live track resumes after restart: update, never insert.
        resumed = _add(
            second_store,
            text="MH12AB1234",
            track_id=7,
            ts=BASE_TS + timedelta(seconds=40),
        )
        assert resumed.plate_id == first.plate_id
        assert resumed.sightings == 2

        # A different track in the dedupe window merges on exact text.
        merged = _add(
            second_store,
            text="MH12AB1234",
            track_id=8,
            ts=BASE_TS + timedelta(seconds=60),
        )
        assert merged.plate_id == first.plate_id
        assert merged.sightings == 3
        assert merged.track_ids == (7, 8)
        assert len(second_store.list_plates(PlateListFilters()).rows) == 1
        assert second_store.health()["writer_ok"] is True
        assert second_store.health()["write_errors"] == 0
    finally:
        second_store.close()


# ------------------------------------------------------------------- A-21
def test_a21_parallel_reads_and_edits_do_not_deadlock(tmp_path: Path) -> None:
    store = _store(tmp_path)
    try:
        seeded = [
            _add(store, text=f"MH12AB{1000 + index}", track_id=index + 1) for index in range(8)
        ]
        stop = threading.Event()
        write_errors: list[BaseException] = []

        def writer() -> None:
            try:
                for index in range(40):
                    _add(
                        store,
                        text=f"ZZ{index:06d}QQ",
                        track_id=100 + index,
                        ts=BASE_TS + timedelta(seconds=index),
                    )
            except BaseException as exc:  # pragma: no cover - reported below
                write_errors.append(exc)
            finally:
                stop.set()

        thread = threading.Thread(target=writer, name="plate-test-writer", daemon=True)
        thread.start()

        def task(index: int) -> None:
            if index % 3 == 0:
                store.list_plates(PlateListFilters(limit=10))
            elif index % 3 == 1:
                store.get_plate(seeded[index % len(seeded)].plate_id)
            else:
                store.manual_correction(
                    seeded[index % len(seeded)].plate_id,
                    f"TN99XY{2000 + index}",
                    actor="operator",
                    ts=BASE_TS + timedelta(seconds=index),
                )

        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(task, index) for index in range(50)]
            for future in futures:
                future.result(timeout=15.0)
        _wait_until(stop.is_set, timeout_s=15.0)
        thread.join(timeout=5.0)
        assert write_errors == []
        assert not thread.is_alive()

        rows = store.list_plates(PlateListFilters(limit=500)).rows
        assert len(rows) == len(seeded) + 40
        assert store.health()["writer_ok"] is True
        assert store.health()["write_errors"] == 0
        assert store.audit_plates(seeded[0].plate_id)
    finally:
        store.close()


# ------------------------------------------------------------------- A-22
def test_a22_engine_survives_missing_anpr_backend(
    tmp_path: Path, sample_clip: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _store(tmp_path)
    bus = EventBus()

    def broken_factory(*_args: object, **_kwargs: object):
        raise RuntimeError("model weights are missing")

    monkeypatch.setattr("industrial_vision.engine.create_detector_from_config", broken_factory)
    engine = _engine(tmp_path, store=store, bus=bus, source=sample_clip)
    try:
        with TestClient(create_app(engine)) as client:
            assert engine.anpr_enabled is True
            assert engine._anpr_workers == {}
            health = client.get("/api/anpr/health")
            assert health.status_code == 200
            payload = health.json()
            assert payload["enabled"] is True
            assert payload["worker_errors"] == {"CAM_01": "RuntimeError"}
            assert client.get("/api/plates").status_code == 200
            assert client.get("/api/health").status_code == 200
            assert not [
                thread for thread in threading.enumerate() if thread.name.startswith("anpr-CAM")
            ]
    finally:
        store.close()


def test_a22_engine_survives_store_failure(
    tmp_path: Path, sample_clip: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken_migrations(_path: object) -> tuple[int, ...]:
        raise OSError("disk is not writable")

    monkeypatch.setattr("industrial_vision.engine.apply_app_migrations", broken_migrations)
    engine = _engine(tmp_path, source=sample_clip)
    assert engine.anpr_enabled is False
    assert engine.plate_store is None
    assert engine.anpr_health() == {"enabled": False, "error": "OSError"}
    with TestClient(create_app(engine)) as client:
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/plates").status_code == 404
        assert client.get("/api/anpr/health").status_code == 404
        assert client.get("/api/stream/plates").status_code == 404


def test_a22_worker_survives_ocr_failure(tmp_path: Path) -> None:
    store = _store(tmp_path)
    bus = EventBus()
    worker = _worker(tmp_path, store, bus, ocr=FailingRecognizeOcr())
    try:
        worker.start()
        for index in range(3):
            worker.submit(_job(index))
        _wait_until(lambda: worker.health()["frames_processed"] >= 1, timeout_s=10.0)
        _wait_until(lambda: worker.health()["ocr_errors"] >= 1, timeout_s=10.0)
        assert worker.stop() is True
        health = worker.health()
        assert health["status"] in {"running", "error"}
        assert health["ocr_errors"] >= 1
        assert store.health()["writer_ok"] is True
    finally:
        worker.stop()
        store.close()


def test_a22_queue_overflow_drops_oldest_and_counts(tmp_path: Path) -> None:
    store = _store(tmp_path)
    worker = _worker(tmp_path, store, EventBus(), queue_size=3)
    try:
        accepted = [worker.submit(_job(index)) for index in range(10)]
        assert accepted[:3] == [True, True, True]
        assert all(value is False for value in accepted[3:])
        health = worker.health()
        assert health["queue_depth"] == 3
        assert health["dropped"] == 7
    finally:
        store.close()


def test_a22_worker_survives_idle_queue_gap(tmp_path: Path) -> None:
    store = _store(tmp_path)
    worker = _worker(tmp_path, store, EventBus())
    try:
        worker.start()
        # Real detection can be slower than the idle poll: the worker must not
        # exit just because its queue was briefly empty.
        time.sleep(0.6)
        assert [thread for thread in threading.enumerate() if thread.name == "anpr-CAM_01"], (
            "ANPR worker exited while idle"
        )
        worker.submit(_job(0))
        _wait_until(lambda: worker.health()["frames_processed"] >= 1, timeout_s=10.0)
        assert worker.stop() is True
    finally:
        worker.stop()
        store.close()


class FailingRecognizeOcr(FakePlateOcr):
    """Loads cleanly but every recognition raises."""

    def recognize(self, plate_bgr: np.ndarray) -> OcrResult:
        raise OcrError("scripted recognition failure")


# ------------------------------------------------------------------- A-23
def test_a23_privacy_and_retention_purge(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="industrial_vision")
    caplog.set_level(logging.INFO, logger="anpr_core")
    store = _store(tmp_path)
    bus = EventBus()
    worker = _worker(tmp_path, store, bus)
    try:
        worker.start()
        now = datetime.now(timezone.utc)
        worker.submit(_job(0, ts=now))
        worker.submit(_job(1, ts=now + timedelta(milliseconds=250)))
        _wait_until(lambda: len(store.list_plates(PlateListFilters()).rows) == 1)
        _wait_until(lambda: worker.health()["frames_processed"] >= 2, timeout_s=10.0)
        assert worker.stop() is True

        rows = store.list_plates(PlateListFilters()).rows
        assert len(rows) == 1
        current = rows[0]
        assert current.text_final == "MH12AB1234"
        assert "MH12AB1234" not in caplog.text
        assert current.best_plate_crop is not None
        assert Path(current.best_plate_crop).is_file()
        assert (
            Path(current.best_plate_crop)
            .resolve()
            .is_relative_to((tmp_path / "evidence" / "plates").resolve())
        )
        assert current.best_vehicle_crop is not None
        assert Path(current.best_vehicle_crop).is_file()

        old_ts = datetime.now(timezone.utc) - timedelta(days=120)
        old_dir = tmp_path / "evidence" / "plates" / "2025-01-01" / "CAM_01"
        old_dir.mkdir(parents=True)
        old_plate = old_dir / "old_plate.jpg"
        old_plate.write_bytes(b"old plate crop")
        old_vehicle = old_dir / "old_vehicle.jpg"
        old_vehicle.write_bytes(b"old vehicle crop")
        old = _add(
            store,
            text="KA09ZZ0001",
            track_id=99,
            ts=old_ts,
            plate_crop=str(old_plate),
            vehicle_crop=str(old_vehicle),
        )

        deleted = store.purge_expired(90)
        assert str(old_plate) in deleted
        assert str(old_vehicle) in deleted
        assert not old_plate.exists()
        assert not old_vehicle.exists()
        assert store.get_plate(old.plate_id) is None
        assert store.get_plate(current.plate_id) is not None
    finally:
        worker.stop()
        store.close()


def test_a23_purge_clears_duplicate_and_merge_references(tmp_path: Path) -> None:
    store = _store(tmp_path)
    try:
        now = datetime.now(timezone.utc)
        old = now - timedelta(days=120)
        old_dir = tmp_path / "evidence" / "plates" / "2025-01-01" / "CAM_01"
        old_dir.mkdir(parents=True)
        first_crop = old_dir / "first.jpg"
        first_crop.write_bytes(b"expired crop")
        first = _add(
            store,
            text="MH12AB1234",
            track_id=10,
            ts=old,
            plate_crop=str(first_crop),
        )
        # Near match: flagged, not merged, and referencing the older row.
        flagged = _add(
            store,
            text="MH12AB1235",
            track_id=11,
            ts=old + timedelta(seconds=5),
        )
        assert store.get_plate(flagged.plate_id).possible_duplicate_of == first.plate_id
        # Reviewer merge: the hidden source and its target both expire.
        target = _add(store, text="TN03GH3456", track_id=20, ts=old)
        source = _add(
            store,
            text="TN03GH3456",
            track_id=21,
            ts=old + timedelta(hours=1),
        )
        store.merge_plates(source.plate_id, target.plate_id, actor="operator")
        current = _add(store, text="KA01XY9999", track_id=30, ts=now)

        deleted = store.purge_expired(90)
        assert str(first_crop) in deleted
        assert not first_crop.exists()
        for record in (first, flagged, target, source):
            assert store.get_plate(record.plate_id) is None
        assert store.get_plate(current.plate_id) is not None
        # Stale track ids must not resolve to deleted rows on the next pass.
        reused = _add(
            store,
            text="KA01XY8888",
            track_id=10,
            ts=now + timedelta(seconds=10),
        )
        assert reused.plate_id != first.plate_id
    finally:
        store.close()


def test_a23_unreadable_pass_is_recorded_on_shutdown(tmp_path: Path) -> None:
    store = _store(tmp_path)
    worker = _worker(
        tmp_path,
        store,
        EventBus(),
        detector=FakePlateDetector(empty=True),
    )
    try:
        worker.start()
        worker.submit(_job(0))
        _wait_until(lambda: worker.health()["frames_processed"] >= 1, timeout_s=10.0)
        assert worker.stop() is True
        rows = store.list_plates(PlateListFilters()).rows
        assert len(rows) == 1
        assert rows[0].status is PlateStatus.UNREADABLE
        assert rows[0].text_final is None
    finally:
        worker.stop()
        store.close()


def test_a23_engine_retention_purges_on_start(tmp_path: Path, sample_clip: Path) -> None:
    path = tmp_path / "industrial_vision.db"
    apply_app_migrations(path)
    store = PlateStore(path)
    old_ts = datetime.now(timezone.utc) - timedelta(days=120)
    old_dir = tmp_path / "evidence" / "plates" / "2025-01-01" / "CAM_01"
    old_dir.mkdir(parents=True)
    old_plate = old_dir / "startup_old.jpg"
    old_plate.write_bytes(b"expired crop")
    try:
        old = _add(
            store,
            text="KA09ZZ0002",
            track_id=42,
            ts=old_ts,
            plate_crop=str(old_plate),
        )
    finally:
        store.close()

    engine = _engine(
        tmp_path,
        source=sample_clip,
        detector_backend="none",
    )
    with TestClient(create_app(engine)) as client:
        assert client.get("/api/health").status_code == 200
        plate_store = engine.plate_store
        assert plate_store is not None
        _wait_until(lambda: plate_store.get_plate(old.plate_id) is None)
        assert not old_plate.exists()
    # The engine created the store, so stop() also closes it.
    assert engine.plate_store is None


# ------------------------------------------------------------------- A-24
def test_a24_evidence_endpoint_rejects_path_traversal(tmp_path: Path) -> None:
    store = _store(tmp_path)
    try:
        evidence_root = tmp_path / "evidence" / "plates"
        good_dir = evidence_root / "2026-01-01" / "CAM_01"
        good_dir.mkdir(parents=True)
        good = good_dir / "good.jpg"
        good.write_bytes(b"real plate crop")
        outside = tmp_path / "outside.jpg"
        outside.write_bytes(b"not plate evidence")
        link = good_dir / "link.jpg"
        link.symlink_to(outside)

        good_record = _add(store, track_id=1, plate_crop=str(good))
        outside_record = _add(store, text="KA01AA0001", track_id=2, plate_crop=str(outside))
        traversal_record = _add(
            store,
            text="KA01AA0002",
            track_id=3,
            plate_crop=str(good_dir / ".." / ".." / ".." / "outside.jpg"),
        )
        link_record = _add(store, text="KA01AA0003", track_id=4, plate_crop=str(link))
        missing_record = _add(
            store, text="KA01AA0004", track_id=5, plate_crop=str(good_dir / "missing.jpg")
        )

        engine = _engine(tmp_path, store=store, bus=EventBus())
        client = _client(engine)

        response = client.get(f"/api/plates/{good_record.plate_id}/plate.jpg")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("image/jpeg")
        assert response.content == b"real plate crop"

        for record in (outside_record, traversal_record, link_record, missing_record):
            assert client.get(f"/api/plates/{record.plate_id}/plate.jpg").status_code == 404
        assert client.get(f"/api/plates/{good_record.plate_id}/vehicle.jpg").status_code == 404
        assert client.get("/api/plates/99999/plate.jpg").status_code == 404
    finally:
        store.close()


# ------------------------------------------------------------------- A-25
def test_a25_disabled_anpr_leaves_the_app_unchanged(tmp_path: Path, sample_clip: Path) -> None:
    engine = _engine(tmp_path, enabled=False, source=sample_clip)
    assert engine.anpr_enabled is False
    assert engine.plate_store is None
    assert engine.event_bus is None
    assert engine.health()["anpr"] == {"enabled": False}

    with TestClient(create_app(engine)) as client:
        _wait_until(
            lambda: client.get("/api/health").json()["cameras"]["CAM_01"]["frames_decoded"] > 0
        )
        assert not [thread for thread in threading.enumerate() if thread.name.startswith("anpr-")]
        for url in (
            "/api/plates",
            "/api/plates/1",
            "/api/plates/export.csv",
            "/api/plates/export.jsonl",
            "/api/stream/plates",
            "/api/anpr/health",
        ):
            assert client.get(url).status_code == 404, url
        assert client.patch("/api/plates/1", json={"text_final": "X"}).status_code == 404
        assert client.post("/api/plates/1/merge", json={"into": 2}).status_code == 404
        assert client.post("/api/plates/1/unmerge").status_code == 404

        health = client.get("/api/health").json()
        assert health["anpr"] == {"enabled": False}
        assert health["status"] == "ok"
        preview = client.get("/api/frame/CAM_01.jpg")
        if preview.status_code != 200:
            # A single decode failure during looped file playback is retried.
            _wait_until(
                lambda: client.get("/api/frame/CAM_01.jpg").status_code == 200,
                timeout_s=10.0,
            )
            preview = client.get("/api/frame/CAM_01.jpg")
        assert preview.status_code == 200
        assert preview.headers["content-type"].startswith("image/jpeg")
        detect = client.get("/api/cameras/CAM_01/detections")
        assert detect.status_code == 200
