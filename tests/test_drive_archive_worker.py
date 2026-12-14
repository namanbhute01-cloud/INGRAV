"""Bounded Drive archive worker: cycles, preflight, auth pauses and backfill."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path

from drive_fakes import DRIVE_ACCOUNT, FakeDriveGateway, capture_detection
from ingrav.apps.drive_archive import DriveArchiveWorker
from ingrav.contracts.archive import ArchiveStatus
from ingrav.foundation.storage.archive import (
    ArchiveOutbox,
    ArchiveService,
    DriveAuthError,
    DriveError,
)
from ingrav.foundation.storage.database.records import RecordStore
from ingrav.foundation.storage.evidence import EvidenceRepository, PathManager

BASE = datetime(2025, 1, 1, 19, 0, tzinfo=timezone.utc)


def _setup(
    tmp_path: Path,
    *,
    enqueue: bool = True,
    batch_size: int = 5,
    max_attempts: int = 3,
) -> tuple[RecordStore, object, ArchiveOutbox, FakeDriveGateway, DriveArchiveWorker]:
    store = RecordStore(tmp_path / "site.db")
    evidence = capture_detection(store, tmp_path / "events")
    outbox = ArchiveOutbox(store)
    if enqueue:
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
        max_attempts=max_attempts,
        delete_local=True,
    )
    worker = DriveArchiveWorker(
        service,
        outbox,
        interval_s=0.05,
        batch_size=batch_size,
        max_attempts=max_attempts,
        lease_s=60.0,
    )
    return store, evidence, outbox, gateway, worker


def test_worker_uploads_verifies_then_deletes_and_reports_health(tmp_path: Path) -> None:
    store, evidence, outbox, gateway, worker = _setup(tmp_path)
    try:
        assert worker.run_once(now=BASE) == 1
        assert not (tmp_path / "events" / evidence.rel_path).exists()
        assert len(gateway.uploads) == 1
        assert outbox.require(evidence.evidence_id).status is ArchiveStatus.LOCAL_DELETED

        health = worker.health()
        assert health["enabled"] is True
        assert health["running"] is False
        assert health["ready"] is True
        assert health["processed"] == 1
        assert health["failed"] == 0
        assert health["outbox"] == {"local_deleted": 1}
        assert health["service"]["uploaded"] == 1  # type: ignore[index]
    finally:
        store.close()


def test_worker_backfills_stored_evidence_without_an_outbox_row(tmp_path: Path) -> None:
    store, evidence, outbox, gateway, worker = _setup(tmp_path, enqueue=False)
    try:
        assert worker.run_once(now=BASE) == 1
        assert outbox.require(evidence.evidence_id).status is ArchiveStatus.LOCAL_DELETED
        assert not (tmp_path / "events" / evidence.rel_path).exists()
        assert len(gateway.uploads) == 1
    finally:
        store.close()


def test_preflight_failure_claims_nothing_and_keeps_attempts(tmp_path: Path) -> None:
    store, evidence, outbox, gateway, worker = _setup(tmp_path)
    try:
        gateway.folders.clear()
        gateway.files.clear()
        assert worker.run_once(now=BASE) == 0

        saved = outbox.require(evidence.evidence_id)
        assert saved.status is ArchiveStatus.PENDING
        assert saved.attempts == 0
        assert (tmp_path / "events" / evidence.rel_path).is_file()
        health = worker.health()
        assert health["ready"] is False
        assert health["ok"] is False
        assert "preflight_error" in health
    finally:
        store.close()


def test_auth_failure_pauses_the_batch_without_consuming_attempts(tmp_path: Path) -> None:
    store, first, outbox, gateway, worker = _setup(tmp_path, batch_size=2)
    try:
        second = capture_detection(store, tmp_path / "events", track_id=9)
        assert outbox.enqueue(second.evidence_id, now=BASE) is not None
        gateway.upload_error = DriveAuthError("token expired")

        assert worker.run_once(now=BASE) == 1

        assert outbox.require(first.evidence_id).status is ArchiveStatus.RETRY
        second_row = outbox.require(second.evidence_id)
        assert second_row.status is ArchiveStatus.RETRY
        assert second_row.attempts == 0
        health = worker.health()
        assert health["ready"] is False
        assert health["service"]["retried"] == 1  # type: ignore[index]
        assert (tmp_path / "events" / first.rel_path).is_file()
    finally:
        store.close()


def test_permanent_failure_is_counted_and_keeps_the_local_file(tmp_path: Path) -> None:
    store, evidence, outbox, gateway, worker = _setup(tmp_path)
    try:
        gateway.upload_error = DriveError("quota exceeded", retryable=False)

        assert worker.run_once(now=BASE) == 1

        assert outbox.require(evidence.evidence_id).status is ArchiveStatus.FAILED
        assert (tmp_path / "events" / evidence.rel_path).is_file()
        health = worker.health()
        assert health["failed"] == 1
        assert health["ok"] is False
    finally:
        store.close()


def test_transient_failure_schedules_a_retry_not_a_delete(tmp_path: Path) -> None:
    store, evidence, outbox, gateway, worker = _setup(tmp_path)
    try:
        gateway.upload_error = DriveError("network unavailable", retryable=True)

        assert worker.run_once(now=BASE) == 1

        saved = outbox.require(evidence.evidence_id)
        assert saved.status is ArchiveStatus.RETRY
        assert saved.attempts == 1
        assert saved.next_attempt_at > BASE
        assert (tmp_path / "events" / evidence.rel_path).is_file()
    finally:
        store.close()


def test_worker_thread_starts_once_and_stops(tmp_path: Path) -> None:
    store, evidence, outbox, _gateway, worker = _setup(tmp_path)
    try:
        worker.start()
        worker.start()
        assert worker.running is True
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if outbox.require(evidence.evidence_id).status is ArchiveStatus.LOCAL_DELETED:
                break
            time.sleep(0.01)
        worker.stop(timeout=5.0)
        assert worker.running is False
        assert outbox.require(evidence.evidence_id).status is ArchiveStatus.LOCAL_DELETED
    finally:
        store.close()
