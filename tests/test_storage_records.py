"""Generic record, log and snapshot storage tests."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from ingrav.contracts.records import Record
from ingrav.contracts.status import VerificationStatus
from ingrav.foundation.storage.database import apply_app_migrations
from ingrav.foundation.storage.migrations import Migration, apply_migrations
from ingrav.foundation.storage.records import RecordStore, StorageError


def _record(store: RecordStore, record_id: str = "REC-00000001") -> Record:
    return store.create_record(
        "widget",
        {"name": "first"},
        record_id=record_id,
        status=VerificationStatus.PENDING,
    )


def test_namespaces_keep_versions_independent() -> None:
    connection = sqlite3.connect(":memory:", isolation_level=None)
    try:
        assert apply_migrations(
            connection,
            (Migration(1, "create_a", ("CREATE TABLE a (id INTEGER PRIMARY KEY)",)),),
            namespace="core",
        ) == (1,)
        assert apply_migrations(
            connection,
            (Migration(1, "create_b", ("CREATE TABLE b (id INTEGER PRIMARY KEY)",)),),
            namespace="inbound_goods",
        ) == (1,)
        rows = connection.execute(
            "SELECT namespace, version, name FROM schema_migrations ORDER BY namespace"
        ).fetchall()
        assert rows == [
            ("core", 1, "create_a"),
            ("inbound_goods", 1, "create_b"),
        ]
        assert apply_migrations(connection, (), namespace="core") == ()
    finally:
        connection.close()


def test_legacy_migration_rows_become_app_namespace() -> None:
    connection = sqlite3.connect(":memory:", isolation_level=None)
    try:
        connection.execute(
            "CREATE TABLE schema_migrations ("
            "version INTEGER PRIMARY KEY, name TEXT NOT NULL, applied_at TEXT NOT NULL)"
        )
        connection.execute(
            "INSERT INTO schema_migrations VALUES (1, 'create_plate_registry', '2026-01-01')"
        )
        assert apply_migrations(connection, (), namespace="app") == ()
        rows = connection.execute(
            "SELECT namespace, version, name FROM schema_migrations"
        ).fetchall()
        assert rows == [("app", 1, "create_plate_registry")]
    finally:
        connection.close()


def test_apply_app_migrations_creates_core_and_plate_tables(tmp_path: Path) -> None:
    path = tmp_path / "app.db"
    applied = apply_app_migrations(path)
    assert 1 in applied
    connection = sqlite3.connect(path)
    try:
        names = {
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
    finally:
        connection.close()
    assert {"records", "record_log", "record_snapshots", "evidence_files", "detections"} <= names
    assert {"plate_records", "plate_audit"} <= names


def test_record_lifecycle_snapshots_and_chain(tmp_path: Path) -> None:
    store = RecordStore(tmp_path / "records.db")
    try:
        created = _record(store)
        assert created.version == 1
        assert created.status is VerificationStatus.PENDING
        assert created.closed_at is None

        updated = store.update_record(
            created.record_id,
            {"name": "second"},
            status=VerificationStatus.VERIFIED,
            expected_version=1,
            reason="operator",
            actor="alice",
        )
        assert updated.version == 2
        assert updated.doc == {"name": "second"}
        assert updated.status is VerificationStatus.VERIFIED
        assert store.verify_chain(created.record_id) is True

        snapshots = store.snapshots(created.record_id)
        assert [item["version"] for item in snapshots] == [1]
        assert snapshots[0]["reason"] == "operator"
        assert snapshots[0]["prev_hash"] is None

        store.update_record(created.record_id, {"name": "third"}, expected_version=2)
        assert len(store.snapshots(created.record_id)) == 2
        assert store.verify_chain(created.record_id) is True

        closed = store.update_record(created.record_id, {"name": "third"}, state="closed")
        assert closed.state == "closed"
        assert closed.closed_at is not None
    finally:
        store.close()


def test_optimistic_version_mismatch_does_not_write(tmp_path: Path) -> None:
    store = RecordStore(tmp_path / "records.db")
    try:
        record = _record(store)
        store.update_record(record.record_id, {"name": "second"})
        with pytest.raises(StorageError, match="expected version"):
            store.update_record(record.record_id, {"name": "lost"}, expected_version=1)
        current = store.get_record(record.record_id)
        assert current is not None
        assert current.doc == {"name": "second"}
        assert len(store.snapshots(record.record_id)) == 1
    finally:
        store.close()


def test_record_ids_are_allocated_inside_the_insert_transaction(tmp_path: Path) -> None:
    store = RecordStore(tmp_path / "records.db")
    try:
        first = store.create_record("widget", {"n": 1})
        second = store.create_record("widget", {"n": 2})
        assert first.record_id == "REC-00000001"
        assert second.record_id == "REC-00000002"
        assert store.allocate_id("other", "INV-{year}-{seq:05d}", period="2026") == "INV-2026-00001"
        assert store.allocate_id("other", "INV-{year}-{seq:05d}", period="2026") == "INV-2026-00002"
        assert store.allocate_id("other", "INV-{year}-{seq:05d}", period="2027") == "INV-2027-00001"
    finally:
        store.close()


def test_log_is_append_only_and_deduplicates_messages(tmp_path: Path) -> None:
    store = RecordStore(tmp_path / "records.db")
    try:
        record = _record(store)
        now = datetime.now(timezone.utc)
        entry = store.append_log(
            message_id="msg-1",
            kind="frame",
            source="camera",
            observed_at=now,
            received_at=now + timedelta(milliseconds=5),
            record_id=record.record_id,
            camera_id="CAM_01",
            keys={"track": 7},
            payload={"class": "truck"},
        )
        duplicate = store.append_log(
            message_id="msg-1",
            kind="frame",
            source="camera",
            observed_at=now,
            received_at=now,
            record_id=record.record_id,
        )
        assert duplicate.seq == entry.seq
        assert duplicate.payload == {"class": "truck"}
        assert [item.message_id for item in store.list_log(record.record_id)] == ["msg-1"]
        assert store.list_log() == [entry]
        assert store.health() == {"ok": True, "records": 1, "evidence": 0}
    finally:
        store.close()


def test_list_records_filters_and_orders(tmp_path: Path) -> None:
    store = RecordStore(tmp_path / "records.db")
    try:
        first = store.create_record("widget", {"n": 1})
        store.create_record("gadget", {"n": 2})
        store.update_record(first.record_id, {"n": 3}, state="closed")

        assert [r.record_id for r in store.list_records(record_type="widget")] == [first.record_id]
        assert [r.doc for r in store.list_records(state="closed")] == [{"n": 3}]
        assert len(store.list_records(limit=1)) == 1
        with pytest.raises(ValueError):
            store.list_records(limit=0)
        with pytest.raises(ValueError):
            store.list_records(offset=-1)
        assert store.record_ids()[0] == first.record_id
    finally:
        store.close()


def test_foreign_record_operations_raise(tmp_path: Path) -> None:
    store = RecordStore(tmp_path / "records.db")
    try:
        assert store.get_record("missing") is None
        with pytest.raises(KeyError):
            store.update_record("missing", {})
        with pytest.raises(StorageError):
            store.create_record("widget", {}, record_id="")
    finally:
        store.close()
