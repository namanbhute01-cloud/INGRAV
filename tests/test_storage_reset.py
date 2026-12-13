"""Safe detection reset: dry-run, archive, backup, preservation and health."""

from __future__ import annotations

import csv
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from ingrav.apps.cli.storage_cli import main
from ingrav.foundation.storage.database.detections import DetectionRepository
from ingrav.foundation.storage.database.records import RecordStore
from ingrav.foundation.storage.database.sqlite import apply_app_migrations
from ingrav.foundation.storage.evidence import (
    EvidenceRepository,
    EvidenceWriter,
    PathManager,
)
from ingrav.usecases.inbound_goods.transaction.service import open_service

WHEN = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)


def _args(tmp_path: Path, command: str, *extra: str) -> list[str]:
    return [
        "--db",
        str(tmp_path / "site.db"),
        "--evidence-root",
        str(tmp_path / "events"),
        "--export-root",
        str(tmp_path / "exports"),
        command,
        *extra,
    ]


def _seed(tmp_path: Path) -> dict[str, str]:
    db = tmp_path / "site.db"
    store, service = open_service(db, tmp_path / "events")
    try:
        record = service.create(plate="KA01AB1234")
        service.close(record.record_id)
    finally:
        store.close()

    store = RecordStore(db)
    try:
        writer = EvidenceWriter(
            EvidenceRepository(store),
            PathManager(tmp_path / "events"),
        )
        unlinked = writer.capture_detection(
            camera_id="CAM_01",
            class_name="truck",
            image_bgr=np.zeros((10, 10, 3), dtype=np.uint8),
            track_id=1,
            captured_at=WHEN,
        )
        DetectionRepository(store).append(
            class_name="truck",
            camera_id="CAM_01",
            captured_at=WHEN,
            confidence=0.9,
            evidence_id=unlinked.evidence_id,
            evidence_path=unlinked.rel_path,
            evidence_status="stored",
        )
        linked = writer.capture_detection(
            camera_id="CAM_01",
            class_name="car",
            image_bgr=np.ones((8, 8, 3), dtype=np.uint8),
            track_id=2,
            captured_at=WHEN,
            record_id=record.record_id,
        )
        DetectionRepository(store).append(
            class_name="car",
            camera_id="CAM_01",
            captured_at=WHEN,
            confidence=0.8,
            record_id=record.record_id,
            evidence_id=linked.evidence_id,
            evidence_path=linked.rel_path,
            evidence_status="stored",
        )
    finally:
        store.close()

    plate_crop = tmp_path / "events" / "plates" / "CAM_01" / "plate.jpg"
    plate_crop.parent.mkdir(parents=True)
    plate_crop.write_bytes(b"plate-crop")
    apply_app_migrations(db)
    connection = sqlite3.connect(db)
    try:
        connection.execute(
            """
            INSERT INTO plate_records (
              camera_id, text_final, status, track_ids_json, first_seen,
              last_seen, best_plate_crop, created_at, updated_at
            ) VALUES (?, ?, 'confirmed', '[]', ?, ?, ?, ?, ?)
            """,
            (
                "CAM_01",
                "KA01AB1234",
                WHEN.isoformat(),
                WHEN.isoformat(),
                str(plate_crop),
                WHEN.isoformat(),
                WHEN.isoformat(),
            ),
        )
        connection.commit()
    finally:
        connection.close()

    legacy = tmp_path / "detectedstuff" / "CAM_01" / "bus.jpg"
    legacy.parent.mkdir(parents=True)
    legacy.write_bytes(b"legacy")
    unassigned = tmp_path / "events" / "_unassigned" / "old.jpg"
    unassigned.parent.mkdir(parents=True)
    unassigned.write_bytes(b"historical")
    assert main(_args(tmp_path, "export")) == 0
    return {"record_id": record.record_id, "plate_crop": str(plate_crop)}


def test_dry_run_is_default_and_changes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _seed(tmp_path)
    capsys.readouterr()
    before = (tmp_path / "site.db").read_bytes()

    assert main(_args(tmp_path, "reset-detections")) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["confirmation_required"] == "DETECTION_RESET"
    assert payload["would_delete"] == {
        "detection_rows": 1,
        "detection_evidence_rows": 1,
    }
    assert payload["would_archive"]["files"] == 1
    assert payload["would_archive"]["detections_csv_present"] is True
    assert payload["preserved"]["detection_rows"] == 1
    assert payload["preserved"]["legacy_detectedstuff_files"] == 1
    assert payload["preserved"]["_unassigned_legacy_files"] == 1
    assert payload["legacy_note"]

    assert (tmp_path / "site.db").read_bytes() == before
    assert not (tmp_path / "archive").exists()
    assert list((tmp_path / "events" / "detections" / "trucks").iterdir())


def test_apply_requires_the_exact_confirmation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    _seed(tmp_path)
    capsys.readouterr()
    assert main(_args(tmp_path, "reset-detections", "--apply", "--confirm", "nope")) == 2
    assert "DETECTION_RESET" in caplog.text
    assert not (tmp_path / "archive").exists()
    assert list((tmp_path / "events" / "detections" / "trucks").iterdir())

    assert main(_args(tmp_path, "reset-detections", "--apply", "--dry-run")) == 2


def test_apply_archives_backs_up_and_preserves(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ids = _seed(tmp_path)
    capsys.readouterr()
    assert (
        main(
            _args(
                tmp_path,
                "reset-detections",
                "--apply",
                "--confirm",
                "DETECTION_RESET",
            )
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["applied"] is True
    assert payload["detections_deleted"] == 1
    assert payload["evidence_deleted"] == 1
    assert payload["files_archived"] == 2  # one crop plus detections.csv
    assert payload["detections_csv_rows"] == 1
    assert payload["health"]["ok"] is True

    archive = Path(payload["archive_root"])
    backup = Path(payload["backup_path"])
    assert archive.parent == tmp_path / "archive"
    assert backup.is_file()
    manifest = json.loads((archive / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["confirmation"] == "DETECTION_RESET"
    assert manifest["detection_rows_deleted"] == 1
    assert manifest["health"]["ok"] is True

    backup_connection = sqlite3.connect(backup)
    try:
        assert backup_connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert backup_connection.execute("SELECT COUNT(*) FROM detections").fetchone()[0] == 2
        assert backup_connection.execute("SELECT COUNT(*) FROM plate_records").fetchone()[0] == 1
    finally:
        backup_connection.close()

    store = RecordStore(tmp_path / "site.db")
    try:
        rows = DetectionRepository(store).list_all()
        evidence = EvidenceRepository(store).list_all()
    finally:
        store.close()
    assert [row.record_id for row in rows] == [ids["record_id"]]
    assert all(item.record_id == ids["record_id"] for item in evidence)
    assert Path(ids["plate_crop"]).is_file()
    assert (tmp_path / "detectedstuff" / "CAM_01" / "bus.jpg").is_file()
    assert (tmp_path / "events" / "_unassigned" / "old.jpg").is_file()
    assert not list((tmp_path / "events" / "detections" / "trucks").glob("*.jpg"))

    csv_path = tmp_path / "events" / "detections" / "detections.csv"
    with csv_path.open(encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == 1
    assert csv_rows[0]["record_id"] == ids["record_id"]
    for name in ("cars", "trucks", "buses", "motorcycles", "unknown"):
        assert (tmp_path / "events" / "detections" / name).is_dir()
