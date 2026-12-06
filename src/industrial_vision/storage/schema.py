"""Numbered SQLite migrations for INGRAV."""

from __future__ import annotations

from industrial_vision.storage.migrations import Migration

# New tables are appended here with a new version.  Existing ROI tables remain
# created by ROIStore for behaviour compatibility.
MIGRATIONS: tuple[Migration, ...] = (
    Migration(
        1,
        "create_plate_registry",
        (
            """
            CREATE TABLE IF NOT EXISTS plate_records (
              plate_id INTEGER PRIMARY KEY AUTOINCREMENT,
              camera_id TEXT NOT NULL,
              text_auto TEXT,
              text_final TEXT,
              status TEXT NOT NULL CHECK (status IN
                ('confirmed', 'provisional', 'unreadable', 'manual')),
              valid_format TEXT,
              confidence REAL,
              sightings INTEGER NOT NULL DEFAULT 1,
              track_ids_json TEXT NOT NULL,
              first_seen TEXT NOT NULL,
              last_seen TEXT NOT NULL,
              vehicle_class TEXT,
              event_id INTEGER,
              alternatives_json TEXT,
              best_plate_crop TEXT,
              best_vehicle_crop TEXT,
              sha256_plate TEXT,
              possible_duplicate_of INTEGER REFERENCES plate_records(plate_id),
              corrected_by TEXT,
              corrected_at TEXT,
              model_info_json TEXT,
              merged_into INTEGER REFERENCES plate_records(plate_id),
              created_at TEXT NOT NULL,
              updated_at TEXT NOT NULL
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_plate_text ON plate_records(text_final)",
            """
            CREATE INDEX IF NOT EXISTS idx_plate_time
              ON plate_records(camera_id, first_seen)
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_plate_merged
              ON plate_records(merged_into)
            """,
            """
            CREATE TABLE IF NOT EXISTS plate_audit (
              audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
              plate_id INTEGER NOT NULL REFERENCES plate_records(plate_id),
              action TEXT NOT NULL,
              old_value TEXT,
              new_value TEXT,
              actor TEXT,
              ts TEXT NOT NULL
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_plate_audit_plate
              ON plate_audit(plate_id, audit_id)
            """,
        ),
    ),
)
