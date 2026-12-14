"""Database-driven CSV exports: idempotency, integrity and escaping."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from ingrav.contracts.types import Box
from ingrav.foundation.storage.archive.outbox import ArchiveOutbox
from ingrav.foundation.storage.database.detections import (
    DetectionRepository,
    ModelRunRepository,
)
from ingrav.foundation.storage.database.records import RecordStore
from ingrav.foundation.storage.evidence import (
    EvidenceRepository,
    EvidenceWriter,
    PathManager,
)
from ingrav.foundation.storage.exporters import StorageExporter

WHEN = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def store(tmp_path: Path) -> RecordStore:
    value = RecordStore(tmp_path / "site.db")
    try:
        yield value
    finally:
        value.close()


@pytest.fixture
def populated(store: RecordStore, tmp_path: Path) -> StorageExporter:
    detections = DetectionRepository(store)
    runs = ModelRunRepository(store)
    run = runs.start(
        model_id="vehicle_fake",
        backend="fake",
        version="1",
        device="cpu",
        config={"conf": 0.35},
    )
    writer = EvidenceWriter(
        EvidenceRepository(store),
        PathManager(tmp_path / "events"),
        jpeg_quality=80,
    )
    evidence = writer.capture_detection(
        camera_id="CAM_01",
        class_name="truck",
        image_bgr=np.zeros((12, 20, 3), dtype=np.uint8),
        track_id=3,
        captured_at=WHEN,
    )
    assert evidence is not None
    detections.append(
        class_name="truck",
        camera_id="CAM_01",
        frame_id=7,
        captured_at=WHEN,
        confidence=0.82,
        box=Box(1.0, 2.0, 30.0, 40.0),
        model_run_id=run.model_run_id,
        track_id=3,
        original_class_name="lorry",
        model_id="vehicle_fake",
        model_version="1",
        backend="fake",
        evidence_id=evidence.evidence_id,
        evidence_path=evidence.rel_path,
        evidence_status="stored",
    )
    runs.finish(run.model_run_id)
    return StorageExporter(
        store,
        tmp_path / "exports",
        evidence_root=tmp_path / "events",
    )


def test_export_all_writes_every_dataset(populated: StorageExporter) -> None:
    report = populated.export_all()
    assert report.errors == ()
    names = {item.path.name for item in report.files}
    assert names == {"detections.csv", "evidence_index.csv", "model_runs.csv"}
    assert report.rows == 3
    assert report.missing_files == 0


def test_single_detection_dataset_lives_beside_the_class_folders(
    populated: StorageExporter, tmp_path: Path
) -> None:
    report = populated.export_detection_dataset()
    assert report.errors == ()
    assert len(report.files) == 1
    target = tmp_path / "events" / "detections" / "detections.csv"
    assert report.files[0].path == target
    assert target.is_file()
    assert not populated.export_root.exists()


def test_export_is_repeatable_and_matches_the_database(
    populated: StorageExporter, tmp_path: Path
) -> None:
    populated.export_all()
    first = {
        name: (tmp_path / "exports" / name).read_bytes()
        for name in ("detections.csv", "evidence_index.csv", "model_runs.csv")
    }
    populated.export_all()
    second = {
        name: (tmp_path / "exports" / name).read_bytes()
        for name in ("detections.csv", "evidence_index.csv", "model_runs.csv")
    }
    assert first == second

    with (tmp_path / "exports" / "detections.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["class_name"] == "truck"
    assert rows[0]["original_class_name"] == "lorry"
    assert rows[0]["track_id"] == "3"
    assert rows[0]["evidence_status"] == "stored"
    assert rows[0]["evidence_path"].startswith("detections/trucks/")
    assert rows[0]["evidence_file_exists"] == "yes"
    assert rows[0]["evidence_sha256"]
    assert rows[0]["evidence_size_bytes"] == str(
        (tmp_path / "events" / rows[0]["evidence_path"]).stat().st_size
    )

    with (tmp_path / "exports" / "evidence_index.csv").open(encoding="utf-8", newline="") as handle:
        evidence = list(csv.DictReader(handle))
    assert len(evidence) == 1
    assert evidence[0]["status"] == "stored"
    assert evidence[0]["class_name"] == "truck"
    assert evidence[0]["size_bytes"] == str(
        (tmp_path / "events" / evidence[0]["file_path"]).stat().st_size
    )


def test_evidence_index_omits_paths_for_missing_files(
    populated: StorageExporter, store: RecordStore, tmp_path: Path
) -> None:
    populated.export_all()
    for item in EvidenceRepository(store).list_all():
        (tmp_path / "events" / item.rel_path).unlink()

    report = populated.export_evidence_index(tmp_path / "exports" / "evidence_index.csv")
    assert report.missing_files == 1
    with (tmp_path / "exports" / "evidence_index.csv").open(encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row["file_path"] == ""
    assert row["status"] == "stored"


def test_archive_state_and_drive_ids_are_exported(
    populated: StorageExporter, store: RecordStore, tmp_path: Path
) -> None:
    evidence = EvidenceRepository(store).list_all()[0]
    outbox = ArchiveOutbox(store)
    assert outbox.enqueue(evidence.evidence_id, now=WHEN) is not None
    outbox.mark_verified(
        evidence.evidence_id,
        drive_file_id="drive-123",
        drive_parent_id="folder-trucks",
        drive_name="crop.jpg",
        remote_size=1234,
        remote_md5="a" * 32,
        now=WHEN,
    )
    outbox.mark_local_deleted(evidence.evidence_id, now=WHEN)
    (tmp_path / "events" / evidence.rel_path).unlink()

    report = populated.export_all()

    assert report.missing_files == 0
    with (tmp_path / "exports" / "detections.csv").open(encoding="utf-8", newline="") as handle:
        detection = next(csv.DictReader(handle))
    assert detection["archive_state"] == "local_deleted"
    assert detection["archive_drive_file_id"] == "drive-123"
    assert detection["archive_verified_at"]
    assert detection["archive_local_deleted_at"]
    assert detection["evidence_file_exists"] == "no"

    with (tmp_path / "exports" / "evidence_index.csv").open(encoding="utf-8", newline="") as handle:
        index = next(csv.DictReader(handle))
    assert index["file_path"] == ""
    assert index["archive_state"] == "local_deleted"
    assert index["archive_drive_file_id"] == "drive-123"


def test_csv_quotes_fields_and_guards_formulas(
    populated: StorageExporter, store: RecordStore
) -> None:
    DetectionRepository(store).append(
        class_name='=HYPERLINK("http://evil","x")',
        camera_id="CAM_01",
        captured_at=WHEN,
        confidence=0.5,
    )
    populated.export_detections(populated.export_root / "detections.csv")
    text = (populated.export_root / "detections.csv").read_text(encoding="utf-8")
    assert "'=HYPERLINK" in text
    assert '""http://evil""' in text  # standard CSV quote doubling

    with (populated.export_root / "detections.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert rows[1]["class_name"].startswith("'=")


def test_export_creates_the_output_directory(populated: StorageExporter) -> None:
    assert not populated.export_root.exists()
    populated.export_all()
    assert populated.export_root.is_dir()
