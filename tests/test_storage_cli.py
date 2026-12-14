"""Operator CLI for Module 03 exports and health."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from ingrav.apps.cli.storage_cli import main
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


def _seed(tmp_path: Path) -> None:
    store = RecordStore(tmp_path / "site.db")
    try:
        run = ModelRunRepository(store).start(model_id="fake", backend="fake")
        ModelRunRepository(store).finish(run.model_run_id)
        writer = EvidenceWriter(
            EvidenceRepository(store),
            PathManager(tmp_path / "events"),
        )
        evidence = writer.capture_detection(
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
            evidence_id=evidence.evidence_id,
            evidence_path=evidence.rel_path,
            evidence_status="stored",
        )
    finally:
        store.close()

    store, service = open_service(tmp_path / "site.db", tmp_path / "events")
    try:
        record = service.create(plate="KA01AB1234")
        service.close(record.record_id)
    finally:
        store.close()


def test_export_writes_one_combined_csv_and_is_repeatable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _seed(tmp_path)
    assert main(_args(tmp_path, "export")) == 0
    output = capsys.readouterr().out
    assert "detections.csv: 1 row(s)" in output
    assert "inbound_events.csv" not in output

    target = tmp_path / "events" / "detections" / "detections.csv"
    assert target.is_file()
    assert not (tmp_path / "exports").exists()
    first = target.read_bytes()
    assert main(_args(tmp_path, "export")) == 0
    assert target.read_bytes() == first

    with target.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["class_name"] == "truck"
    assert rows[0]["evidence_path"].startswith("detections/trucks/")
    assert rows[0]["evidence_file_exists"] == "yes"


def test_export_full_writes_the_optional_audit_csvs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _seed(tmp_path)
    assert main(_args(tmp_path, "export", "--full")) == 0
    output = capsys.readouterr().out
    assert "detections.csv: 1 row(s)" in output
    assert "inbound_events.csv: 1 row(s)" in output

    names = {
        "detections.csv",
        "evidence_index.csv",
        "model_runs.csv",
        "inbound_events.csv",
    }
    first = {name: (tmp_path / "exports" / name).read_bytes() for name in names}
    assert main(_args(tmp_path, "export", "--full")) == 0
    second = {name: (tmp_path / "exports" / name).read_bytes() for name in names}
    assert first == second
    assert b"KA01AB1234" in first["inbound_events.csv"]


def test_health_reports_counts_and_missing_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _seed(tmp_path)
    assert main(_args(tmp_path, "health")) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["detections"] == 1
    assert payload["model_runs"] == 1
    assert payload["evidence_status"] == {"stored": 1}
    assert payload["missing_files"] == {"count": 0, "sample": []}

    store = RecordStore(tmp_path / "site.db")
    try:
        evidence_rows = EvidenceRepository(store).list_all()
    finally:
        store.close()
    for item in evidence_rows:
        if item.rel_path.startswith("detections/"):
            (tmp_path / "events" / item.rel_path).unlink()
    assert main(_args(tmp_path, "health")) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["missing_files"]["count"] == 1


def test_health_reports_archive_states_without_counting_archived_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _seed(tmp_path)
    store = RecordStore(tmp_path / "site.db")
    try:
        evidence = EvidenceRepository(store).list_all()
        detection_evidence = next(
            item for item in evidence if item.rel_path.startswith("detections/")
        )
        outbox = ArchiveOutbox(store)
        assert outbox.enqueue(detection_evidence.evidence_id, now=WHEN) is not None
        outbox.mark_verified(
            detection_evidence.evidence_id,
            drive_file_id="drive-999",
            drive_parent_id="folder-trucks",
            drive_name="crop.jpg",
            remote_size=123,
            remote_md5="a" * 32,
            now=WHEN,
        )
        outbox.mark_local_deleted(detection_evidence.evidence_id, now=WHEN)
    finally:
        store.close()
    (tmp_path / "events" / detection_evidence.rel_path).unlink()

    assert main(_args(tmp_path, "health")) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["missing_files"] == {"count": 0, "sample": []}
    assert payload["archive"]["states"]["local_deleted"] == 1
    assert payload["archive"]["verified"] == 1
    assert payload["archive"]["failed"] == 0
    assert payload["archive"]["awaiting_upload"] == 0


def test_export_survives_a_missing_database_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "fresh" / "nested"
    code = main(
        [
            "--db",
            str(target / "site.db"),
            "--evidence-root",
            str(target / "events"),
            "--export-root",
            str(target / "exports"),
            "export",
        ]
    )
    assert code == 0
    assert (target / "events" / "detections" / "detections.csv").read_text(encoding="utf-8")
