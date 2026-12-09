"""Detection rows and model-run provenance."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from ingrav.contracts.types import Box
from ingrav.foundation.storage.detections import DetectionRepository, ModelRunRepository
from ingrav.foundation.storage.records import RecordStore


@pytest.fixture
def store(tmp_path: Path) -> RecordStore:
    value = RecordStore(tmp_path / "db.sqlite")
    try:
        yield value
    finally:
        value.close()


def test_detection_rows_round_trip(store: RecordStore) -> None:
    repository = DetectionRepository(store)
    when = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
    row = repository.append(
        class_name="truck",
        camera_id="CAM_01",
        frame_id=42,
        captured_at=when,
        confidence=0.75,
        box=Box(1.0, 2.0, 30.0, 40.0),
    )
    assert row.detection_id > 0
    assert row.class_name == "truck"
    assert row.box == Box(1.0, 2.0, 30.0, 40.0)
    assert row.captured_at == when
    assert repository.count() == 1
    assert repository.list_for_camera("CAM_01") == [row]
    assert repository.list_for_record("missing") == []


def test_detections_link_to_a_record(store: RecordStore) -> None:
    repository = DetectionRepository(store)
    first = repository.append(class_name="truck", camera_id="CAM_01")
    second = repository.append(class_name="car", camera_id="CAM_01")
    assert repository.attach([first.detection_id, second.detection_id], "INV-1") == 2
    assert [row.detection_id for row in repository.list_for_record("INV-1")] == [
        first.detection_id,
        second.detection_id,
    ]
    assert repository.count(record_id="INV-1") == 2
    assert repository.delete_for_records(["INV-1"]) == 2
    assert repository.count() == 0


def test_unknown_values_are_stored_as_null_not_invented(store: RecordStore) -> None:
    repository = DetectionRepository(store)
    row = repository.append(class_name="truck")
    assert row.camera_id is None
    assert row.confidence is None
    assert row.box is None
    assert row.model_run_id is None
    assert row.record_id is None


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"class_name": " "}, "class_name"),
        ({"class_name": "truck", "confidence": 1.5}, "confidence"),
        ({"class_name": "truck", "confidence": -0.1}, "confidence"),
    ],
)
def test_invalid_detection_values_are_rejected(
    store: RecordStore, kwargs: dict[str, object], message: str
) -> None:
    repository = DetectionRepository(store)
    with pytest.raises(ValueError, match=message):
        repository.append(**kwargs)  # type: ignore[arg-type]


def test_attach_is_idempotent(store: RecordStore) -> None:
    repository = DetectionRepository(store)
    row = repository.append(class_name="truck")
    repository.attach([row.detection_id], "INV-1")
    assert repository.attach([row.detection_id], "INV-2") == 1
    assert [item.record_id for item in repository.list_for_record("INV-2")] == ["INV-2"]
    assert repository.attach([], "INV-1") == 0


def test_model_runs_track_provenance(store: RecordStore) -> None:
    runs = ModelRunRepository(store)
    run = runs.start(
        model_id="vehicle_mirage",
        backend="mirage",
        version="4.2.6",
        sha256="abc",
        device="cpu",
        imgsz=640,
        config={"conf": 0.1},
    )
    assert run.model_run_id.startswith("MR-")
    assert run.started_at is not None
    stored = runs.get(run.model_run_id)
    assert stored is not None
    assert stored.config == {"conf": 0.1}
    assert stored.ended_at is None
    runs.finish(run.model_run_id)
    first_end = runs.get(run.model_run_id)
    assert first_end is not None and first_end.ended_at is not None
    runs.finish(run.model_run_id)
    assert runs.get(run.model_run_id) == first_end  # COALESCE keeps the first time
    assert runs.get("missing") is None


def test_model_run_requires_model_and_backend(store: RecordStore) -> None:
    runs = ModelRunRepository(store)
    with pytest.raises(ValueError):
        runs.start(model_id="", backend="mirage")
    with pytest.raises(ValueError):
        runs.start(model_id="m", backend="")
