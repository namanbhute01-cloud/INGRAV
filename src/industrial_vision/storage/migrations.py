"""Small numbered SQLite migration runner.

The application historically created its schema with ``CREATE TABLE IF NOT
EXISTS``.  New modules add numbered migrations here so a database upgrade is
explicit and idempotent.  Each migration runs in one transaction and is
recorded in ``schema_migrations``.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True, slots=True)
class Migration:
    """One ordered, named schema change."""

    version: int
    name: str
    statements: tuple[str, ...]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def apply_migrations(
    connection: sqlite3.Connection,
    migrations: tuple[Migration, ...] = (),
) -> tuple[int, ...]:
    """Apply pending migrations and return their versions.

    The connection must be opened with ``isolation_level=None`` (autocommit).
    Migrations are idempotent from the caller's point of view: already-applied
    versions are skipped.
    """
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
          version INTEGER PRIMARY KEY,
          name TEXT NOT NULL,
          applied_at TEXT NOT NULL
        )
        """
    )
    applied = {
        int(row[0])
        for row in connection.execute("SELECT version FROM schema_migrations").fetchall()
    }
    newly_applied: list[int] = []
    for migration in sorted(migrations, key=lambda item: item.version):
        if migration.version in applied:
            continue
        if migration.version <= 0:
            raise ValueError("migration versions must be positive")
        connection.execute("BEGIN IMMEDIATE")
        try:
            for statement in migration.statements:
                connection.execute(statement)
            connection.execute(
                "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?)",
                (migration.version, migration.name, _utc_now_iso()),
            )
            connection.execute("COMMIT")
        except Exception:
            connection.execute("ROLLBACK")
            raise
        newly_applied.append(migration.version)
    return tuple(newly_applied)
