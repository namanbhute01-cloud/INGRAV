"""Numbered SQLite migrations for INGRAV.

``CORE_MIGRATIONS`` are generic records/evidence/log tables owned by Module 03.
``PLATE_MIGRATIONS`` keep the original ANPR registry tables and their existing
names so live databases need no copy step.
"""

from __future__ import annotations

from ingrav.foundation.storage.database.migrations import Migration

CORE_MIGRATIONS: tuple[Migration, ...] = (
    Migration(
        1,
        "create_core_records",
        (
            """
            CREATE TABLE IF NOT EXISTS records (
              record_id TEXT PRIMARY KEY,
              record_type TEXT NOT NULL,
              state TEXT NOT NULL,
              status TEXT,
              doc_json TEXT NOT NULL,
              version INTEGER NOT NULL DEFAULT 1,
              tags_json TEXT,
              created_at TEXT NOT NULL,
              updated_at TEXT NOT NULL,
              closed_at TEXT
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_records_type_state
              ON records(record_type, state, updated_at)
            """,
            """
            CREATE TABLE IF NOT EXISTS record_log (
              seq INTEGER PRIMARY KEY AUTOINCREMENT,
              record_id TEXT,
              message_id TEXT NOT NULL UNIQUE,
              kind TEXT NOT NULL,
              source TEXT NOT NULL,
              observed_at TEXT NOT NULL,
              received_at TEXT NOT NULL,
              camera_id TEXT,
              keys_json TEXT,
              payload_json TEXT,
              link_decision TEXT,
              link_confidence REAL
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_record_log_record
              ON record_log(record_id, seq)
            """,
            """
            CREATE TABLE IF NOT EXISTS record_snapshots (
              record_id TEXT NOT NULL,
              version INTEGER NOT NULL,
              doc_json TEXT NOT NULL,
              sha256 TEXT NOT NULL,
              prev_hash TEXT,
              reason TEXT,
              actor TEXT,
              created_at TEXT NOT NULL,
              PRIMARY KEY (record_id, version)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS evidence_files (
              evidence_id TEXT PRIMARY KEY,
              record_id TEXT,
              camera_id TEXT,
              role TEXT NOT NULL,
              kind TEXT NOT NULL,
              rel_path TEXT NOT NULL,
              status TEXT NOT NULL CHECK (status IN
                ('pending', 'stored', 'failed', 'orphan')),
              sha256 TEXT,
              size INTEGER,
              width INTEGER,
              height INTEGER,
              captured_at TEXT,
              created_at TEXT NOT NULL,
              error TEXT,
              meta_json TEXT
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_evidence_record
              ON evidence_files(record_id, role, status)
            """,
            """
            CREATE TABLE IF NOT EXISTS detections (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              camera_id TEXT,
              frame_id INTEGER,
              captured_at TEXT,
              class_name TEXT,
              confidence REAL,
              x1 REAL,
              y1 REAL,
              x2 REAL,
              y2 REAL,
              model_run_id TEXT,
              record_id TEXT
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_detections_record
              ON detections(record_id, captured_at)
            """,
            """
            CREATE TABLE IF NOT EXISTS model_runs (
              model_run_id TEXT PRIMARY KEY,
              model_id TEXT NOT NULL,
              backend TEXT NOT NULL,
              version TEXT,
              sha256 TEXT,
              device TEXT,
              imgsz INTEGER,
              started_at TEXT NOT NULL,
              ended_at TEXT,
              config_json TEXT
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS audit (
              audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
              entity TEXT NOT NULL,
              entity_id TEXT NOT NULL,
              action TEXT NOT NULL,
              old_json TEXT,
              new_json TEXT,
              reason TEXT,
              actor TEXT,
              ts TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS counters (
              namespace TEXT NOT NULL,
              period TEXT NOT NULL,
              last_seq INTEGER NOT NULL,
              PRIMARY KEY (namespace, period)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS outbox (
              outbox_id INTEGER PRIMARY KEY AUTOINCREMENT,
              kind TEXT NOT NULL,
              ref TEXT NOT NULL,
              target TEXT NOT NULL,
              status TEXT NOT NULL DEFAULT 'pending',
              attempts INTEGER NOT NULL DEFAULT 0,
              last_error TEXT,
              updated_at TEXT NOT NULL
            )
            """,
        ),
    ),
    Migration(
        2,
        "extend_detection_and_evidence_metadata",
        (
            "ALTER TABLE detections ADD COLUMN track_id INTEGER",
            "ALTER TABLE detections ADD COLUMN original_class_name TEXT",
            "ALTER TABLE detections ADD COLUMN model_id TEXT",
            "ALTER TABLE detections ADD COLUMN model_version TEXT",
            "ALTER TABLE detections ADD COLUMN backend TEXT",
            "ALTER TABLE detections ADD COLUMN evidence_id TEXT",
            "ALTER TABLE detections ADD COLUMN evidence_path TEXT",
            "ALTER TABLE detections ADD COLUMN evidence_status TEXT",
            "ALTER TABLE evidence_files ADD COLUMN detection_id INTEGER",
            "ALTER TABLE evidence_files ADD COLUMN class_name TEXT",
            "CREATE INDEX IF NOT EXISTS idx_detections_camera_time ON detections(camera_id, id)",
            "CREATE INDEX IF NOT EXISTS idx_detections_class ON detections(class_name, id)",
            "CREATE INDEX IF NOT EXISTS idx_evidence_detection "
            "ON evidence_files(detection_id, status)",
        ),
    ),
    Migration(
        3,
        "create_tracklets",
        (
            """
            CREATE TABLE IF NOT EXISTS tracklets (
              tracklet_id TEXT PRIMARY KEY,
              camera_id TEXT NOT NULL,
              local_track_id INTEGER NOT NULL,
              vehicle_class TEXT NOT NULL,
              class_confidence REAL,
              first_seen TEXT NOT NULL,
              last_seen TEXT NOT NULL,
              zone_id TEXT,
              direction TEXT,
              plate_text TEXT,
              plate_confidence REAL,
              created_at TEXT NOT NULL
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_tracklets_camera_time
              ON tracklets(camera_id, last_seen)
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_tracklets_last_seen
              ON tracklets(last_seen)
            """,
        ),
    ),
    Migration(
        4,
        "create_visits_and_association_candidates",
        (
            """
            CREATE TABLE IF NOT EXISTS vehicle_visits (
              visit_id TEXT PRIMARY KEY,
              record_id TEXT NOT NULL UNIQUE,
              entry_tracklet_id TEXT NOT NULL UNIQUE,
              gate_camera_id TEXT NOT NULL,
              entry_at TEXT NOT NULL,
              last_seen TEXT NOT NULL,
              status TEXT NOT NULL CHECK (status IN ('open', 'closed')),
              created_at TEXT NOT NULL,
              updated_at TEXT NOT NULL
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_visits_status
              ON vehicle_visits(status, last_seen)
            """,
            """
            CREATE TABLE IF NOT EXISTS visit_tracklets (
              tracklet_id TEXT PRIMARY KEY,
              visit_id TEXT NOT NULL REFERENCES vehicle_visits(visit_id),
              camera_id TEXT NOT NULL,
              link_status TEXT NOT NULL CHECK (link_status IN
                ('entry', 'auto', 'accepted')),
              linked_at TEXT NOT NULL
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_visit_tracklets_visit
              ON visit_tracklets(visit_id, linked_at)
            """,
            """
            CREATE TABLE IF NOT EXISTS association_candidates (
              candidate_id INTEGER PRIMARY KEY AUTOINCREMENT,
              new_tracklet_id TEXT NOT NULL,
              prior_tracklet_id TEXT NOT NULL,
              prior_visit_id TEXT,
              score REAL NOT NULL,
              travel_s REAL,
              reasons_json TEXT NOT NULL,
              ambiguous INTEGER NOT NULL DEFAULT 0,
              auto_linked INTEGER NOT NULL DEFAULT 0,
              status TEXT NOT NULL CHECK (status IN
                ('pending', 'accepted', 'rejected', 'auto')),
              created_at TEXT NOT NULL,
              decided_at TEXT,
              decided_by TEXT,
              UNIQUE (new_tracklet_id, prior_tracklet_id)
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_candidates_new
              ON association_candidates(new_tracklet_id, status)
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_candidates_prior
              ON association_candidates(prior_tracklet_id, status)
            """,
        ),
    ),
    Migration(
        5,
        "create_archive_outbox",
        (
            """
            CREATE TABLE IF NOT EXISTS archive_outbox (
              archive_id INTEGER PRIMARY KEY AUTOINCREMENT,
              evidence_id TEXT NOT NULL UNIQUE,
              state TEXT NOT NULL CHECK (state IN
                ('pending', 'uploading', 'retry', 'verified', 'local_deleted', 'failed')),
              attempts INTEGER NOT NULL DEFAULT 0,
              next_attempt_at TEXT NOT NULL,
              lease_until TEXT,
              drive_file_id TEXT,
              drive_parent_id TEXT,
              drive_name TEXT,
              remote_size INTEGER,
              remote_md5 TEXT,
              last_error TEXT,
              created_at TEXT NOT NULL,
              updated_at TEXT NOT NULL,
              verified_at TEXT,
              local_deleted_at TEXT
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_archive_due
              ON archive_outbox(state, next_attempt_at)
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_archive_drive_file
              ON archive_outbox(drive_file_id)
            """,
        ),
    ),
)

PLATE_MIGRATIONS: tuple[Migration, ...] = (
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

# Backwards-compatible name for callers that only know the old constant.
MIGRATIONS = PLATE_MIGRATIONS

__all__ = ["CORE_MIGRATIONS", "MIGRATIONS", "PLATE_MIGRATIONS"]
