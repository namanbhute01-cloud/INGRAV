"""Operator CLI for the permanent Google Drive archive."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from drive_fakes import DRIVE_ACCOUNT, FakeDriveGateway, capture_detection
from ingrav.apps.cli.drive_cli import main
from ingrav.foundation.storage.archive import ArchiveOutbox
from ingrav.foundation.storage.database.records import RecordStore

BASE = datetime(2025, 1, 1, 20, 0, tzinfo=timezone.utc)


@pytest.fixture
def drive_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("STORAGE_DB_PATH", str(tmp_path / "site.db"))
    monkeypatch.setenv("STORAGE_EVIDENCE_ROOT", str(tmp_path / "events"))
    monkeypatch.setenv("STORAGE_EXPORT_ROOT", str(tmp_path / "exports"))
    monkeypatch.setenv("STORAGE_DRIVE_ENABLED", "true")
    monkeypatch.setenv("STORAGE_DRIVE_ROOT_FOLDER_ID", "drive-root")
    monkeypatch.setenv("STORAGE_DRIVE_ACCOUNT_EMAIL", DRIVE_ACCOUNT)
    # Exercise the explicit opt-in used after live verification.
    monkeypatch.setenv("STORAGE_DRIVE_DELETE_LOCAL", "true")
    return tmp_path


def _gateway() -> FakeDriveGateway:
    gateway = FakeDriveGateway()
    gateway.folders[("INGRAV_ARCHIVE", None)] = "drive-root"
    return gateway


def _seed(tmp_path: Path, *, outbox: bool = True) -> str:
    store = RecordStore(tmp_path / "site.db")
    try:
        evidence = capture_detection(store, tmp_path / "events")
        if outbox:
            ArchiveOutbox(store).enqueue(evidence.evidence_id, now=BASE)
        return evidence.evidence_id
    finally:
        store.close()


def _json(capsys: pytest.CaptureFixture[str]) -> dict[str, object]:
    return json.loads(capsys.readouterr().out)


def test_status_reports_queue_and_configuration(
    drive_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _seed(drive_env)
    gateway = _gateway()

    assert main(["status"], gateway_factory=lambda _config: gateway) == 0

    payload = _json(capsys)
    assert payload["drive"]["enabled"] is True
    assert payload["drive"]["root_folder_configured"] is True
    assert payload["drive"]["account_email"] == DRIVE_ACCOUNT
    assert payload["drive"]["delete_local"] is True
    assert payload["outbox"] == {"pending": 1}
    assert payload["verified"] == 0
    assert payload["oldest_awaiting"][0]["state"] == "pending"  # type: ignore[index]


def test_db_flag_overrides_configured_database(
    drive_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other_db = drive_env / "other.db"
    store = RecordStore(other_db)
    try:
        evidence = capture_detection(store, drive_env / "other-events")
        ArchiveOutbox(store).enqueue(evidence.evidence_id, now=BASE)
    finally:
        store.close()
    gateway = _gateway()

    assert main(["status", "--db", str(other_db)], gateway_factory=lambda _config: gateway) == 0

    payload = _json(capsys)
    assert payload["outbox"] == {"pending": 1}


def test_status_remote_checks_account_and_root(
    drive_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _seed(drive_env)
    gateway = _gateway()

    assert main(["status", "--remote"], gateway_factory=lambda _config: gateway) == 0

    payload = _json(capsys)
    assert payload["remote"] == {
        "account": DRIVE_ACCOUNT,
        "root_folder_id": "drive-root",
        "root_found": True,
        "root_is_folder": True,
    }


def test_status_remote_fails_for_the_wrong_account(
    drive_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _seed(drive_env)
    gateway = _gateway()
    gateway.account = "someone-else@example.com"

    assert main(["status", "--remote"], gateway_factory=lambda _config: gateway) == 1
    payload = _json(capsys)
    assert "does not match" in payload["remote"]["error"]  # type: ignore[index]


def test_drain_uploads_verifies_and_deletes_local(
    drive_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    evidence_id = _seed(drive_env, outbox=False)
    gateway = _gateway()

    assert main(["drain", "--limit", "5"], gateway_factory=lambda _config: gateway) == 0

    payload = _json(capsys)
    assert payload["processed"] == 1
    assert payload["failed"] == 0
    assert payload["local_deleted"] == 1
    assert payload["outbox"] == {"local_deleted": 1}
    assert len(gateway.uploads) == 1
    store = RecordStore(drive_env / "site.db")
    try:
        record = ArchiveOutbox(store).require(evidence_id)
        assert record.status.value == "local_deleted"
        assert record.drive_file_id == gateway.uploads[0]["file_id"]
    finally:
        store.close()
    assert not list((drive_env / "events").rglob("*.jpg"))


def test_drain_stops_before_deleting_when_auth_fails(
    drive_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _seed(drive_env, outbox=False)
    gateway = _gateway()
    gateway.account = "someone-else@example.com"

    assert main(["drain", "--limit", "5"], gateway_factory=lambda _config: gateway) == 2

    assert gateway.uploads == []
    files = list((drive_env / "events").rglob("*.jpg"))
    assert len(files) == 1


def test_init_creates_root_and_standard_folders(
    drive_env: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STORAGE_DRIVE_ENABLED", "false")
    monkeypatch.delenv("STORAGE_DRIVE_ROOT_FOLDER_ID")
    gateway = FakeDriveGateway()

    assert main(["init", "--skip-write-test"], gateway_factory=lambda _config: gateway) == 0

    payload = _json(capsys)
    assert payload["root_folder_id"]
    assert payload["account"] == DRIVE_ACCOUNT
    assert payload["write_test"] == {}
    assert payload["write_test_ok"] is True
    assert ("INGRAV_ARCHIVE", None) in gateway.folders
    folders = payload["folders"]
    assert folders["detections"]
    assert folders["trucks"]
    assert folders["records"]
    assert folders["exports"]


def test_init_write_test_uploads_and_trashes_a_sample_per_class(
    drive_env: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STORAGE_DRIVE_ENABLED", "false")
    monkeypatch.delenv("STORAGE_DRIVE_ROOT_FOLDER_ID")
    gateway = FakeDriveGateway()

    assert main(["init"], gateway_factory=lambda _config: gateway) == 0

    payload = _json(capsys)
    assert payload["write_test_ok"] is True
    assert set(payload["write_test"].values()) == {"ok"}
    assert len(gateway.uploads) == len(payload["write_test"])
    assert set(gateway.trashed) == {str(upload["file_id"]) for upload in gateway.uploads}


def test_init_creates_one_folder_per_configured_detection_class(
    drive_env: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STORAGE_DRIVE_ENABLED", "false")
    monkeypatch.delenv("STORAGE_DRIVE_ROOT_FOLDER_ID")
    monkeypatch.setenv("DETECTION_CLASSES", "car,truck,forklift")
    gateway = FakeDriveGateway()

    assert main(["init"], gateway_factory=lambda _config: gateway) == 0

    payload = _json(capsys)
    assert payload["class_folders"] == ["cars", "forklift", "trucks"]
    folders = payload["folders"]
    for class_name in ("cars", "forklift", "trucks"):
        assert gateway.folder_path(folders[class_name]) == (
            "INGRAV_ARCHIVE",
            "detections",
            class_name,
        )
    assert "motorcycles" not in folders
    assert set(payload["write_test"]) == {"cars", "forklift", "trucks"}
    assert len(gateway.uploads) == 3


def test_init_reads_detection_classes_from_camera_config(
    drive_env: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STORAGE_DRIVE_ENABLED", "false")
    monkeypatch.delenv("STORAGE_DRIVE_ROOT_FOLDER_ID")
    monkeypatch.delenv("DETECTION_CLASSES", raising=False)
    config_dir = drive_env / "config"
    config_dir.mkdir()
    (config_dir / "cameras.yaml").write_text(
        """
cameras:
  - id: C01
    name: Gate
    source: {type: file, url: data/samples/sample.mp4}
    detector: {backend: fake, classes: [car, truck, forklift]}
    default_roi: {x: 0.1, y: 0.1, w: 0.5, h: 0.5}
""",
        encoding="utf-8",
    )
    gateway = FakeDriveGateway()

    assert main(["init", "--skip-write-test"], gateway_factory=lambda _config: gateway) == 0

    payload = _json(capsys)
    assert payload["class_folders"] == ["cars", "forklift", "trucks"]
    assert payload["write_test"] == {}
    assert gateway.folder_path(payload["folders"]["forklift"]) == (
        "INGRAV_ARCHIVE",
        "detections",
        "forklift",
    )


def test_retry_requeues_failed_rows(drive_env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    evidence_id = _seed(drive_env)
    store = RecordStore(drive_env / "site.db")
    try:
        outbox = ArchiveOutbox(store)
        record = outbox.claim(limit=1, lease_s=60, max_attempts=3, now=BASE)[0]
        outbox.mark_failed(record.evidence_id, error="quota", now=BASE)
    finally:
        store.close()

    assert main(["retry"], gateway_factory=_gateway) == 0

    payload = _json(capsys)
    assert payload["requeued"] == 1
    store = RecordStore(drive_env / "site.db")
    try:
        assert ArchiveOutbox(store).require(evidence_id).status.value == "retry"
    finally:
        store.close()


def test_enqueue_backfills_stored_evidence(
    drive_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    evidence_id = _seed(drive_env, outbox=False)

    assert main(["enqueue"], gateway_factory=_gateway) == 0

    payload = _json(capsys)
    assert payload["queued"] == 1
    store = RecordStore(drive_env / "site.db")
    try:
        assert ArchiveOutbox(store).require(evidence_id).status.value == "pending"
    finally:
        store.close()


def test_status_reads_drive_configuration_from_dot_env(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    for key in (
        "STORAGE_DB_PATH",
        "STORAGE_EVIDENCE_ROOT",
        "STORAGE_EXPORT_ROOT",
        "STORAGE_DRIVE_ENABLED",
        "STORAGE_DRIVE_ROOT_FOLDER_ID",
        "STORAGE_DRIVE_ACCOUNT_EMAIL",
    ):
        monkeypatch.delenv(key, raising=False)
    (tmp_path / ".env").write_text(
        "\n".join(
            (
                f"STORAGE_DB_PATH={tmp_path / 'site.db'}",
                f"STORAGE_EVIDENCE_ROOT={tmp_path / 'events'}",
                f"STORAGE_EXPORT_ROOT={tmp_path / 'exports'}",
                "STORAGE_DRIVE_ENABLED=true",
                "STORAGE_DRIVE_ROOT_FOLDER_ID=drive-root",
                f"STORAGE_DRIVE_ACCOUNT_EMAIL={DRIVE_ACCOUNT}",
                "",
            )
        ),
        encoding="utf-8",
    )
    _seed(tmp_path)

    assert main(["status"], gateway_factory=lambda _config: _gateway()) == 0

    payload = _json(capsys)
    assert payload["drive"]["enabled"] is True
    assert payload["drive"]["root_folder_configured"] is True
    assert payload["outbox"] == {"pending": 1}


def test_status_reports_a_missing_database(
    drive_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["status"], gateway_factory=_gateway) == 1
    payload = _json(capsys)
    assert payload["error"] == "database not found"


def test_auth_refuses_to_start_without_a_client_file(
    drive_env: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "STORAGE_DRIVE_CREDENTIALS_FILE",
        str(drive_env / "missing-client.json"),
    )

    assert main(["auth"], gateway_factory=_gateway) == 2
