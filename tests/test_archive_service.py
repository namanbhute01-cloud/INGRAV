"""Drive archive service: verification before local deletion, retries, duplicates."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from drive_fakes import DRIVE_ACCOUNT, FakeDriveGateway, capture_detection
from ingrav.contracts.archive import ArchiveRecord, ArchiveStatus
from ingrav.foundation.storage.archive import (
    DETECTION_CLASS_FOLDERS,
    ArchiveOutbox,
    ArchiveService,
    DriveAuthError,
    DriveError,
    DriveNotFound,
)
from ingrav.foundation.storage.archive.outbox import ArchiveOutbox as OutboxClass
from ingrav.foundation.storage.database.records import RecordStore
from ingrav.foundation.storage.evidence import EvidenceRepository, PathManager

BASE = datetime(2026, 12, 14, 16, 0, tzinfo=timezone.utc)


def _setup(
    tmp_path: Path,
    *,
    delete_local: bool = True,
    delete_file: Callable[[Path], None] | None = None,
    class_name: str = "truck",
) -> tuple[RecordStore, object, OutboxClass, FakeDriveGateway, ArchiveService]:
    store = RecordStore(tmp_path / "site.db")
    evidence = capture_detection(store, tmp_path / "events", class_name=class_name)
    outbox = ArchiveOutbox(store)
    assert outbox.enqueue(evidence.evidence_id, now=BASE) is not None
    gateway = FakeDriveGateway()
    gateway.folders[("INGRAV_ARCHIVE", None)] = "drive-root"
    service = ArchiveService(
        outbox,
        EvidenceRepository(store),
        PathManager(tmp_path / "events"),
        gateway,
        root_folder_id="drive-root",
        expected_account_email=DRIVE_ACCOUNT,
        delete_local=delete_local,
        delete_file=delete_file,
    )
    assert service.preflight() == DRIVE_ACCOUNT
    return store, evidence, outbox, gateway, service


def _claim(
    outbox: OutboxClass,
    *,
    now: datetime = BASE,
    max_attempts: int = 12,
) -> ArchiveRecord:
    records = outbox.claim(limit=1, lease_s=60.0, max_attempts=max_attempts, now=now)
    assert records, "expected one due archive row"
    return records[0]


def test_upload_verifies_remote_metadata_then_deletes_local(tmp_path: Path) -> None:
    store, evidence, outbox, gateway, service = _setup(tmp_path)
    try:
        local = tmp_path / "events" / evidence.rel_path
        expected = local.read_bytes()
        record = _claim(outbox)
        outcome = service.process(record, now=BASE)

        assert outcome.status is ArchiveStatus.LOCAL_DELETED
        assert outcome.local_deleted is True
        assert not local.exists()
        assert len(gateway.uploads) == 1
        upload = gateway.uploads[0]
        parent_path = gateway.folder_path(str(upload["parent_id"]))
        assert parent_path == ("INGRAV_ARCHIVE", "detections", "trucks")
        assert upload["name"] == evidence.rel_path.rsplit("/", 1)[-1]
        properties = upload["properties"]
        assert properties["ingrav_evidence_id"] == evidence.evidence_id
        assert properties["ingrav_sha256"] == evidence.sha256
        assert properties["ingrav_camera_id"] == "CAM_01"

        saved = outbox.require(evidence.evidence_id)
        assert saved.status is ArchiveStatus.LOCAL_DELETED
        assert saved.drive_file_id == upload["file_id"]
        assert saved.drive_name == upload["name"]
        assert saved.drive_parent_id == upload["parent_id"]
        assert saved.remote_size == len(expected)
        assert saved.remote_md5 == gateway.files[str(upload["file_id"])].md5
        assert saved.verified_at is not None
        assert saved.local_deleted_at is not None
        assert service.health()["deleted"] == 1
    finally:
        store.close()


def test_transient_upload_error_keeps_local_and_schedules_retry(tmp_path: Path) -> None:
    store, evidence, outbox, gateway, service = _setup(tmp_path)
    try:
        extra = timedelta(seconds=15)
        gateway.upload_error = DriveError("network unavailable", retryable=True)
        record = _claim(outbox)
        outcome = service.process(record, now=BASE)

        assert outcome.status is ArchiveStatus.RETRY
        assert outcome.retryable is True
        assert (tmp_path / "events" / evidence.rel_path).is_file()
        saved = outbox.require(evidence.evidence_id)
        assert saved.attempts == 1
        assert saved.next_attempt_at == BASE + extra
        assert "network unavailable" in (saved.last_error or "")
        assert gateway.uploads == []
    finally:
        store.close()


def test_permanent_upload_error_marks_failed_and_keeps_local(tmp_path: Path) -> None:
    store, evidence, outbox, gateway, service = _setup(tmp_path)
    try:
        gateway.upload_error = DriveError("quota exceeded", retryable=False)
        record = _claim(outbox)
        outcome = service.process(record, now=BASE)

        assert outcome.status is ArchiveStatus.FAILED
        assert (tmp_path / "events" / evidence.rel_path).is_file()
        saved = outbox.require(evidence.evidence_id)
        assert saved.status is ArchiveStatus.FAILED
        assert "quota exceeded" in (saved.last_error or "")
    finally:
        store.close()


def test_verification_mismatch_never_deletes_local(tmp_path: Path) -> None:
    store, evidence, outbox, gateway, service = _setup(tmp_path)
    try:
        original = gateway.upload

        def corrupt_metadata(path: Path, **kwargs: object) -> object:
            remote = original(path, **kwargs)  # type: ignore[arg-type]
            return replace(remote, md5="0" * 32)

        gateway.upload = corrupt_metadata  # type: ignore[method-assign]
        record = _claim(outbox)
        outcome = service.process(record, now=BASE)

        assert outcome.status is ArchiveStatus.FAILED
        assert "MD5" in (outcome.error or "")
        assert (tmp_path / "events" / evidence.rel_path).is_file()
        assert outbox.require(evidence.evidence_id).status is ArchiveStatus.FAILED
    finally:
        store.close()


def test_reserved_drive_id_is_adopted_without_a_second_upload(tmp_path: Path) -> None:
    store, evidence, outbox, gateway, service = _setup(tmp_path)
    try:
        local = tmp_path / "events" / evidence.rel_path
        data = local.read_bytes()
        folders = service.ensure_standard_folders()
        remote = gateway.put_remote(
            evidence_id=evidence.evidence_id,
            parent_id=folders["trucks"],
            name=evidence.rel_path.rsplit("/", 1)[-1],
            data=data,
            sha256=evidence.sha256 or "",
        )
        outbox.reserve_drive_id(evidence.evidence_id, remote.file_id, now=BASE)

        outcome = service.process(_claim(outbox), now=BASE)

        assert outcome.status is ArchiveStatus.LOCAL_DELETED
        assert gateway.uploads == []
        assert not local.exists()
        assert outbox.require(evidence.evidence_id).drive_file_id == remote.file_id
    finally:
        store.close()


def test_uncertain_upload_is_found_by_evidence_property_on_retry(tmp_path: Path) -> None:
    store, evidence, outbox, gateway, service = _setup(tmp_path)
    try:
        local = tmp_path / "events" / evidence.rel_path
        data = local.read_bytes()
        folders = service.ensure_standard_folders()
        gateway.upload_error = DriveError("response lost", retryable=True)
        service.process(_claim(outbox), now=BASE)
        assert local.is_file()

        gateway.upload_error = None
        gateway.put_remote(
            evidence_id=evidence.evidence_id,
            parent_id=folders["trucks"],
            name=evidence.rel_path.rsplit("/", 1)[-1],
            data=data,
            sha256=evidence.sha256 or "",
        )
        outcome = service.process(_claim(outbox, now=BASE + timedelta(seconds=16)), now=BASE)

        assert outcome.status is ArchiveStatus.LOCAL_DELETED
        assert gateway.uploads == []
        assert not local.exists()
    finally:
        store.close()


def test_auth_error_does_not_consume_a_retry_attempt(tmp_path: Path) -> None:
    store, evidence, outbox, gateway, service = _setup(tmp_path)
    try:
        gateway.upload_error = DriveAuthError("token expired")
        record = _claim(outbox)
        outcome = service.process(record, now=BASE)

        assert outcome.auth_error is True
        assert outcome.status is ArchiveStatus.RETRY
        saved = outbox.require(evidence.evidence_id)
        assert saved.attempts == 0
        assert (tmp_path / "events" / evidence.rel_path).is_file()
    finally:
        store.close()


def test_missing_local_file_without_remote_is_failed_not_uploaded(tmp_path: Path) -> None:
    store, evidence, outbox, gateway, service = _setup(tmp_path)
    try:
        (tmp_path / "events" / evidence.rel_path).unlink()
        outcome = service.process(_claim(outbox), now=BASE)

        assert outcome.status is ArchiveStatus.FAILED
        assert "missing" in (outcome.error or "").lower()
        assert gateway.uploads == []
    finally:
        store.close()


def test_local_file_changed_after_storage_is_refused(tmp_path: Path) -> None:
    store, evidence, outbox, gateway, service = _setup(tmp_path)
    try:
        local = tmp_path / "events" / evidence.rel_path
        local.write_bytes(local.read_bytes() + b"tampered")
        outcome = service.process(_claim(outbox), now=BASE)

        assert outcome.status is ArchiveStatus.FAILED
        assert "SHA-256" in (outcome.error or "")
        assert gateway.uploads == []
        assert local.is_file()
    finally:
        store.close()


def test_delete_failure_leaves_verified_row_for_cleanup(tmp_path: Path) -> None:
    calls = {"count": 0}

    def fail_once(_path: Path) -> None:
        calls["count"] += 1
        raise OSError("permission denied")

    store, evidence, outbox, _gateway, service = _setup(tmp_path, delete_file=fail_once)
    try:
        local = tmp_path / "events" / evidence.rel_path
        outcome = service.process(_claim(outbox), now=BASE)

        assert outcome.status is ArchiveStatus.VERIFIED
        assert outcome.local_deleted is False
        assert local.is_file()
        assert outbox.require(evidence.evidence_id).status is ArchiveStatus.VERIFIED

        service._delete_file = lambda path: path.unlink()  # type: ignore[method-assign]
        deleted = service.cleanup_verified(now=BASE)
        assert deleted == 1
        assert not local.exists()
        assert outbox.require(evidence.evidence_id).status is ArchiveStatus.LOCAL_DELETED
        assert calls["count"] == 1
    finally:
        store.close()


def test_delete_local_false_keeps_verified_file(tmp_path: Path) -> None:
    store, evidence, outbox, _gateway, service = _setup(tmp_path, delete_local=False)
    try:
        local = tmp_path / "events" / evidence.rel_path
        outcome = service.process(_claim(outbox), now=BASE)

        assert outcome.status is ArchiveStatus.VERIFIED
        assert local.is_file()
        assert service.cleanup_verified(now=BASE) == 0
        assert outbox.require(evidence.evidence_id).status is ArchiveStatus.VERIFIED
    finally:
        store.close()


def test_preflight_rejects_a_different_account(tmp_path: Path) -> None:
    store, _evidence, _outbox, gateway, service = _setup(tmp_path)
    try:
        gateway.account = "someone-else@example.com"
        with pytest.raises(DriveAuthError):
            service.preflight()
    finally:
        store.close()


def test_preflight_requires_the_configured_root_folder(tmp_path: Path) -> None:
    store = RecordStore(tmp_path / "site.db")
    try:
        capture_detection(store, tmp_path / "events")
        gateway = FakeDriveGateway()
        service = ArchiveService(
            ArchiveOutbox(store),
            EvidenceRepository(store),
            PathManager(tmp_path / "events"),
            gateway,
            root_folder_id="missing-root",
            expected_account_email=DRIVE_ACCOUNT,
        )
        with pytest.raises(DriveNotFound):
            service.preflight()
    finally:
        store.close()


def test_standard_layout_creates_every_class_folder(tmp_path: Path) -> None:
    store, _evidence, _outbox, gateway, service = _setup(tmp_path)
    try:
        folders = service.ensure_standard_folders()
        for class_name in DETECTION_CLASS_FOLDERS:
            assert gateway.folder_path(folders[class_name]) == (
                "INGRAV_ARCHIVE",
                "detections",
                class_name,
            )
        assert gateway.folder_path(folders["records"]) == ("INGRAV_ARCHIVE", "records")
        assert gateway.folder_path(folders["exports"]) == ("INGRAV_ARCHIVE", "exports")
    finally:
        store.close()


def test_configured_layout_and_upload_use_a_custom_class_folder(tmp_path: Path) -> None:
    store, _evidence, outbox, gateway, service = _setup(tmp_path, class_name="forklift")
    try:
        folders = service.ensure_standard_folders(class_names=["car", "truck", "forklift"])
        assert set(folders).issuperset({"cars", "trucks", "forklift"})
        assert "motorcycles" not in folders
        assert gateway.folder_path(folders["forklift"]) == (
            "INGRAV_ARCHIVE",
            "detections",
            "forklift",
        )

        outcome = service.process(_claim(outbox), now=BASE)

        assert outcome.status is ArchiveStatus.LOCAL_DELETED
        upload = gateway.uploads[0]
        assert gateway.folder_path(str(upload["parent_id"])) == (
            "INGRAV_ARCHIVE",
            "detections",
            "forklift",
        )
    finally:
        store.close()
