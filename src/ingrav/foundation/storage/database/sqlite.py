"""Shared SQLite connection helpers for application-owned stores."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from ingrav.foundation.storage.database.migrations import apply_migrations
from ingrav.foundation.storage.database.schema import CORE_MIGRATIONS, PLATE_MIGRATIONS

# The filename every existing INGRAV install already uses.  Changing it would
# silently point a running site at an empty database.
DATABASE_FILENAME = "industrial_vision.db"


def connect_database(path: str | Path, *, read_only: bool = False) -> sqlite3.Connection:
    """Open one WAL SQLite connection with the application pragmas."""
    if str(path) != ":memory:":
        Path(path).expanduser().parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(
        str(path),
        check_same_thread=False,
        isolation_level=None,
        timeout=10.0,
    )
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute("PRAGMA busy_timeout=10000")
    if read_only:
        connection.execute("PRAGMA query_only=ON")
    else:
        connection.execute("PRAGMA journal_mode=WAL")
    return connection


def apply_app_migrations(path: str | Path) -> tuple[int, ...]:
    """Create the shared core tables and the plate-registry extensions."""
    connection = connect_database(path)
    try:
        applied = apply_migrations(connection, CORE_MIGRATIONS, namespace="core")
        applied += apply_migrations(connection, PLATE_MIGRATIONS, namespace="app")
        return applied
    finally:
        connection.close()
