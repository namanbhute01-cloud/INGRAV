"""Core schema migration: old databases gain detection metadata in place."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from ingrav.foundation.storage.database.migrations import apply_migrations
from ingrav.foundation.storage.database.records import RecordStore
from ingrav.foundation.storage.database.schema import CORE_MIGRATIONS


def test_v1_database_is_upgraded_without_losing_rows(tmp_path: Path) -> None:
    path = tmp_path / "old.db"
    connection = sqlite3.connect(path, isolation_level=None)
    try:
        apply_migrations(connection, (CORE_MIGRATIONS[0],), namespace="core")
        connection.execute(
            """
            INSERT INTO detections (
              camera_id, frame_id, captured_at, class_name, confidence,
              x1, y1, x2, y2, model_run_id, record_id
            ) VALUES ('CAM_01', 7, '2026-06-01T12:00:00Z', 'truck', 0.9,
                      1, 2, 30, 40, 'MR-old', 'INV-1')
            """
        )
        connection.execute(
            """
            INSERT INTO evidence_files (
              evidence_id, record_id, camera_id, role, kind, rel_path,
              status, captured_at, created_at
            ) VALUES ('EV-old', 'INV-1', 'CAM_01', 'entry', 'first',
                      '2026/06/01/INV-1/entry/old.jpg', 'stored',
                      '2026-06-01T12:00:00Z', '2026-06-01T12:00:01Z')
            """
        )
    finally:
        connection.close()

    store = RecordStore(path)
    try:
        versions = {
            int(row[0])
            for row in store.connection.execute(
                "SELECT version FROM schema_migrations WHERE namespace = 'core'"
            )
        }
        assert {1, 2} <= versions

        detection_columns = {
            str(row[1]) for row in store.connection.execute("PRAGMA table_info(detections)")
        }
        assert {
            "track_id",
            "original_class_name",
            "model_id",
            "model_version",
            "backend",
            "evidence_id",
            "evidence_path",
            "evidence_status",
        } <= detection_columns
        evidence_columns = {
            str(row[1]) for row in store.connection.execute("PRAGMA table_info(evidence_files)")
        }
        assert {"detection_id", "class_name"} <= evidence_columns

        row = store.connection.execute("SELECT * FROM detections").fetchone()
        assert row["class_name"] == "truck"
        assert row["record_id"] == "INV-1"
        assert row["track_id"] is None
        assert row["evidence_status"] is None

        evidence = store.connection.execute("SELECT * FROM evidence_files").fetchone()
        assert evidence["rel_path"].endswith("old.jpg")
        assert evidence["detection_id"] is None
        assert evidence["class_name"] is None
    finally:
        store.close()
