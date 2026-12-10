"""Class-scoped evidence folders for detection-derived images."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ingrav.foundation.storage.database.records import RecordStore
from ingrav.foundation.storage.evidence import EvidenceRepository, EvidenceWriter, PathManager


def test_build_without_class_keeps_the_template_path(tmp_path: Path) -> None:
    manager = PathManager(tmp_path / "root")
    destination = manager.build(record_id="INV-1", role="gate_front", name="frame")
    assert destination.relative.endswith("INV-1/gate_front/frame.jpg")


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
