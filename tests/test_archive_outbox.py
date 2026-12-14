"""Durable archive outbox: enqueue, leases, retries and state transitions."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from drive_fakes import capture_detection
from ingrav.contracts.archive import ArchiveStatus
from ingrav.foundation.storage.archive import ArchiveOutbox
from ingrav.foundation.storage.database.records import RecordStore

BASE = datetime(2026, 12, 14, 17, 0, tzinfo=timezone.utc)


def _store(tmp_path: Path) -> RecordStore:
    return RecordStore(tmp_path / "site.db")


def test_enqueue_is_idempotent_and_requires_stored_evidence(tmp_path: Path) -> None:
    store = _store(tmp_path)
    try:
        evidence = capture_detection(store, tmp_path / "events")
        outbox = ArchiveOutbox(store)
        first = outbox.enqueue(evidence.evidence_id, now=BASE)
        second = outbox.enqueue(evidence.evidence_id, now=BASE)
        assert first is not None
        assert second is not None
        assert first.status is ArchiveStatus.PENDING
        assert second.created_at == first.created_at
        assert outbox.enqueue("EV-missing", now=BASE) is None
        assert outbox.count_by_state() == {"pending": 1}
    finally:
        store.close()


def test_enqueue_missing_backfills_only_stored_rows_without_a_row(tmp_path: Path) -> None:
    store = _store(tmp_path)
    try:
        first = capture_detection(store, tmp_path / "events", track_id=1)
        second = capture_detection(store, tmp_path / "events", track_id=2)
        outbox = ArchiveOutbox(store)
        assert outbox.enqueue(first.evidence_id, now=BASE) is not None

        queued = outbox.enqueue_missing(limit=10, now=BASE)

        assert queued == 1
        assert outbox.get(first.evidence_id) is not None
        assert outbox.get(second.evidence_id) is not None
        assert outbox.enqueue_missing(limit=10, now=BASE) == 0
    finally:
        store.close()


def test_claim_leases_a_row_once_and_records_the_attempt(tmp_path: Path) -> None:
    store = _store(tmp_path)
    try:
        evidence = capture_detection(store, tmp_path / "events")
        outbox = ArchiveOutbox(store)
        outbox.enqueue(evidence.evidence_id, now=BASE)

        first = outbox.claim(limit=5, lease_s=60, max_attempts=3, now=BASE)
        second = outbox.claim(limit=5, lease_s=60, max_attempts=3, now=BASE)

        assert [item.evidence_id for item in first] == [evidence.evidence_id]
        assert first[0].status is ArchiveStatus.UPLOADING
        assert first[0].attempts == 1
        assert first[0].lease_until == BASE + timedelta(seconds=60)
        assert second == []
    finally:
        store.close()


def test_claim_respects_next_attempt_and_max_attempts(tmp_path: Path) -> None:
    store = _store(tmp_path)
    try:
        evidence = capture_detection(store, tmp_path / "events")
        outbox = ArchiveOutbox(store)
        outbox.enqueue(evidence.evidence_id, now=BASE)
        record = outbox.claim(limit=1, lease_s=60, max_attempts=3, now=BASE)[0]
        outbox.mark_retry(
            record.evidence_id,
            error="busy",
            next_attempt_at=BASE + timedelta(seconds=30),
            now=BASE,
        )

        assert outbox.claim(limit=1, lease_s=60, max_attempts=3, now=BASE) == []
        later = outbox.claim(
            limit=1,
            lease_s=60,
            max_attempts=3,
            now=BASE + timedelta(seconds=31),
        )
        assert [item.evidence_id for item in later] == [evidence.evidence_id]
        assert later[0].attempts == 2
    finally:
        store.close()


def test_recover_stale_returns_expired_uploads_to_retry(tmp_path: Path) -> None:
    store = _store(tmp_path)
    try:
        evidence = capture_detection(store, tmp_path / "events")
        outbox = ArchiveOutbox(store)
        outbox.enqueue(evidence.evidence_id, now=BASE)
        outbox.claim(limit=1, lease_s=10, max_attempts=3, now=BASE)

        assert outbox.recover_stale(now=BASE + timedelta(seconds=9)) == 0
        assert outbox.recover_stale(now=BASE + timedelta(seconds=11)) == 1

        saved = outbox.require(evidence.evidence_id)
        assert saved.status is ArchiveStatus.RETRY
        assert saved.lease_until is None
        assert saved.next_attempt_at == BASE + timedelta(seconds=11)
        assert saved.last_error == "upload lease expired"
        assert saved.attempts == 1
    finally:
        store.close()


def test_failed_retry_exhaustion_is_explicit(tmp_path: Path) -> None:
    store = _store(tmp_path)
    try:
        evidence = capture_detection(store, tmp_path / "events")
        outbox = ArchiveOutbox(store)
        outbox.enqueue(evidence.evidence_id, now=BASE)
        for attempt in range(2):
            record = outbox.claim(limit=1, lease_s=60, max_attempts=2, now=BASE)[0]
            outbox.mark_retry(
                record.evidence_id,
                error=f"failure {attempt}",
                next_attempt_at=BASE,
                now=BASE,
            )

        assert outbox.fail_exhausted(max_attempts=2, now=BASE) == 1
        saved = outbox.require(evidence.evidence_id)
        assert saved.status is ArchiveStatus.FAILED
        assert saved.attempts == 2
        assert outbox.claim(limit=1, lease_s=60, max_attempts=2, now=BASE) == []

        assert outbox.retry_failed(limit=10, now=BASE) == 1
        retried = outbox.require(evidence.evidence_id)
        assert retried.status is ArchiveStatus.RETRY
        assert retried.attempts == 0
    finally:
        store.close()


def test_release_does_not_consume_an_attempt(tmp_path: Path) -> None:
    store = _store(tmp_path)
    try:
        evidence = capture_detection(store, tmp_path / "events")
        outbox = ArchiveOutbox(store)
        outbox.enqueue(evidence.evidence_id, now=BASE)
        record = outbox.claim(limit=1, lease_s=60, max_attempts=1, now=BASE)[0]

        released = outbox.release(
            record.evidence_id,
            error="token expired",
            next_attempt_at=BASE,
            now=BASE,
        )

        assert released.status is ArchiveStatus.RETRY
        assert released.attempts == 0
        assert outbox.claim(limit=1, lease_s=60, max_attempts=1, now=BASE)
    finally:
        store.close()


def test_reserve_and_verify_keep_remote_metadata(tmp_path: Path) -> None:
    store = _store(tmp_path)
    try:
        evidence = capture_detection(store, tmp_path / "events")
        outbox = ArchiveOutbox(store)
        outbox.enqueue(evidence.evidence_id, now=BASE)
        outbox.reserve_drive_id(evidence.evidence_id, "drive-1", now=BASE)
        outbox.reserve_drive_id(evidence.evidence_id, "drive-2", now=BASE)
        assert outbox.require(evidence.evidence_id).drive_file_id == "drive-1"

        verified = outbox.mark_verified(
            evidence.evidence_id,
            drive_file_id="drive-1",
            drive_parent_id="folder-1",
            drive_name="crop.jpg",
            remote_size=123,
            remote_md5="a" * 32,
            now=BASE,
        )
        assert verified.status is ArchiveStatus.VERIFIED
        assert verified.verified is True
        assert verified.verified_at == BASE
        assert verified.remote_size == 123

        saved = outbox.mark_local_deleted(evidence.evidence_id, now=BASE)
        assert saved.status is ArchiveStatus.LOCAL_DELETED
        assert saved.local_deleted_at == BASE
        assert saved.verified is True
    finally:
        store.close()


def test_local_delete_marker_requires_verification(tmp_path: Path) -> None:
    store = _store(tmp_path)
    try:
        evidence = capture_detection(store, tmp_path / "events")
        outbox = ArchiveOutbox(store)
        outbox.enqueue(evidence.evidence_id, now=BASE)

        saved = outbox.mark_local_deleted(evidence.evidence_id, now=BASE)

        assert saved.status is ArchiveStatus.PENDING
        assert saved.local_deleted_at is None
    finally:
        store.close()


def test_count_and_list_are_ordered_and_bounded(tmp_path: Path) -> None:
    store = _store(tmp_path)
    try:
        first = capture_detection(store, tmp_path / "events", track_id=1)
        second = capture_detection(store, tmp_path / "events", track_id=2)
        outbox = ArchiveOutbox(store)
        outbox.enqueue(first.evidence_id, now=BASE)
        outbox.enqueue(second.evidence_id, now=BASE + timedelta(seconds=1))

        rows = outbox.list_by_state(ArchiveStatus.PENDING, limit=1)
        states = outbox.list_by_states(
            (ArchiveStatus.PENDING, ArchiveStatus.RETRY),
            limit=10,
        )

        assert [item.evidence_id for item in rows] == [first.evidence_id]
        assert [item.evidence_id for item in states] == [
            first.evidence_id,
            second.evidence_id,
        ]
        assert outbox.count_by_state() == {"pending": 2}
        assert len(outbox.list_all(limit=1)) == 1
    finally:
        store.close()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("limit", 0),
        ("lease_s", 0),
        ("max_attempts", 0),
    ],
)
def test_claim_rejects_invalid_bounds(tmp_path: Path, field: str, value: int) -> None:
    store = _store(tmp_path)
    try:
        outbox = ArchiveOutbox(store)
        kwargs = {"limit": 1, "lease_s": 1.0, "max_attempts": 1}
        kwargs[field] = value
        with pytest.raises(ValueError):
            outbox.claim(**kwargs)  # type: ignore[arg-type]
    finally:
        store.close()
