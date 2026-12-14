"""SQLite connection, migrations, schema and repositories.

This package is the Module 03 database layer.  The old flat
``storage.database``/``storage.records``/``storage.detections`` paths keep
working through re-exports and shims.
"""

from __future__ import annotations

from ingrav.foundation.storage.database.detections import (
    DetectionRepository,
    DetectionRow,
    ModelRun,
    ModelRunRepository,
)
from ingrav.foundation.storage.database.migrations import Migration, apply_migrations
from ingrav.foundation.storage.database.records import RecordStore, StorageError, to_json, utc_now
from ingrav.foundation.storage.database.schema import CORE_MIGRATIONS, MIGRATIONS, PLATE_MIGRATIONS
from ingrav.foundation.storage.database.sqlite import (
    DATABASE_FILENAME,
    apply_app_migrations,
    connect_database,
)
from ingrav.foundation.storage.database.tracklets import TrackletRepository, TrackletRow
from ingrav.foundation.storage.database.visits import (
    AssociationCandidateRepository,
    AssociationCandidateRow,
    VisitRepository,
    VisitRow,
    VisitTrackletRow,
)

__all__ = [
    "CORE_MIGRATIONS",
    "DATABASE_FILENAME",
    "MIGRATIONS",
    "PLATE_MIGRATIONS",
    "AssociationCandidateRepository",
    "AssociationCandidateRow",
    "DetectionRepository",
    "DetectionRow",
    "Migration",
    "ModelRun",
    "ModelRunRepository",
    "RecordStore",
    "StorageError",
    "TrackletRepository",
    "TrackletRow",
    "VisitRepository",
    "VisitRow",
    "VisitTrackletRow",
    "apply_app_migrations",
    "apply_migrations",
    "connect_database",
    "to_json",
    "utc_now",
]
