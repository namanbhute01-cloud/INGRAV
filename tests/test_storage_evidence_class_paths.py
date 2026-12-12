"""Class-scoped evidence folders for detection-derived images."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ingrav.contracts.taxonomy import detection_folder_name
from ingrav.foundation.storage.database.records import RecordStore
from ingrav.foundation.storage.evidence import EvidenceRepository, EvidenceWriter, PathManager

WHEN = datetime(2026, 6, 1, 12, 30, 45, tzinfo=timezone.utc)


def test_detection_folder_names_are_plural_for_known_classes() -> None:
    assert detection_folder_name("car") == "cars"
    assert detection_folder_name("truck") == "trucks"
    assert detection_folder_name("lorry") == "trucks"
    assert detection_folder_name("bus") == "buses"
    assert detection_folder_name("../../etc") == "unknown"


def test_detection_path_is_flat_inside_one_plural_class_folder(tmp_path: Path) -> None:
    manager = PathManager(tmp_path / "root")
    destination = manager.build_detection(
        class_name="car",
        camera_id="CAM_01",
        name="EV-abc123",
        track_id=4,
        captured_at=WHEN,
    )
    assert destination.relative == (
        "detections/cars/2026-06-01_12-30-45_CAM_01_track_0004_EV-abc123.jpg"
    )
    assert destination.absolute.parent == (tmp_path / "root" / "detections" / "cars")


def test_build_without_class_keeps_the_record_template(tmp_path: Path) -> None:
    manager = PathManager(tmp_path / "root")
    destination = manager.build(record_id="INV-1", role="gate_front", name="frame")
    assert destination.relative == "records/INV-1/gate_front/frame.jpg"


def test_build_with_class_inserts_a_class_directory(tmp_path: Path) -> None:
    manager = PathManager(tmp_path / "root")
    destination = manager.build(
        record_id="INV-1",
        role="detection",
        name="truck_1_2",
        class_name="truck",
    )
    parts = destination.relative.split("/")
    assert parts[-2] == "truck"
    assert parts[-1] == "truck_1_2.jpg"


def test_build_unassigned_with_class_inserts_a_class_directory(tmp_path: Path) -> None:
    manager = PathManager(tmp_path / "root")
    destination = manager.build_unassigned(
        camera_id="CAM_01",
        name="bus_1_2",
        class_name="bus",
    )
    parts = destination.relative.split("/")
    assert "bus" in parts
    assert parts[-1] == "bus_1_2.jpg"
    assert not Path(destination.relative).is_absolute()


def test_capture_passes_class_name_to_the_path(tmp_path: Path) -> None:
    store = RecordStore(tmp_path / "db.sqlite")
    writer = EvidenceWriter(
        EvidenceRepository(store),
        PathManager(tmp_path / "evidence"),
    )
    try:
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        evidence = writer.capture(
            record_id=None,
            camera_id="CAM_01",
            role="detection",
            kind="first",
            image_bgr=image,
            class_name="truck",
        )
        assert evidence.status.value == "stored"
        assert "/truck/" in evidence.rel_path
    finally:
        store.close()
