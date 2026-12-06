"""Shared SQLite connection helpers for application-owned stores."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from industrial_vision.storage.migrations import apply_migrations
from industrial_vision.storage.schema import MIGRATIONS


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
    """Create the plate registry tables if they are not present yet."""
    connection = connect_database(path)
    try:
        return apply_migrations(connection, MIGRATIONS)
    finally:
        connection.close()
