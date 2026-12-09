"""Namespaced SQLite migration runner.

Each module/use case owns a namespace (``core``, ``app``, ``anpr``,
``inbound_goods``).  Versions are scoped by namespace, so two teams can add
migration 7 without coordinating numbers.

Existing databases created before namespaces are upgraded in place: their
single-column ``schema_migrations`` rows become namespace ``app`` rows, which
keeps the original plate-registry migration marked as applied.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone

DEFAULT_NAMESPACE = "app"


@dataclass(frozen=True, slots=True)
class Migration:
    """One ordered, named schema change inside a namespace."""

    version: int
    name: str
    statements: tuple[str, ...]

    def qualified_name(self, namespace: str) -> str:
        """Stable name recorded in ``schema_migrations``."""
        return self.name


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _ensure_registry(connection: sqlite3.Connection) -> None:
    row = connection.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='schema_migrations'"
    ).fetchone()
    if row is None:
        _create_registry(connection)
        return
    columns = {
        str(column[1]) for column in connection.execute("PRAGMA table_info(schema_migrations)")
    }
    if "namespace" in columns:
        return
    connection.execute("ALTER TABLE schema_migrations RENAME TO schema_migrations_legacy")
    _create_registry(connection)
    connection.execute(
        """
        INSERT INTO schema_migrations (namespace, version, name, applied_at)
        SELECT ?, version, name, applied_at FROM schema_migrations_legacy
        """,
        (DEFAULT_NAMESPACE,),
    )
    connection.execute("DROP TABLE schema_migrations_legacy")


def _create_registry(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
          namespace TEXT NOT NULL,
          version INTEGER NOT NULL,
          name TEXT NOT NULL,
          applied_at TEXT NOT NULL,
          PRIMARY KEY (namespace, version)
        )
        """
    )


def apply_migrations(
    connection: sqlite3.Connection,
    migrations: tuple[Migration, ...] = (),
    *,
    namespace: str = DEFAULT_NAMESPACE,
) -> tuple[int, ...]:
    """Apply pending migrations for *namespace* and return their versions.

    The connection must be opened with ``isolation_level=None`` (autocommit).
    Already-applied versions are skipped, so the call is idempotent.
    """
    if not namespace.strip():
        raise ValueError("migration namespace must not be blank")
    _ensure_registry(connection)
    applied = {
        int(row[0])
        for row in connection.execute(
            "SELECT version FROM schema_migrations WHERE namespace = ?",
            (namespace,),
        ).fetchall()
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
                """
                INSERT INTO schema_migrations (namespace, version, name, applied_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    namespace,
                    migration.version,
                    migration.qualified_name(namespace),
                    _utc_now_iso(),
                ),
            )
            connection.execute("COMMIT")
        except Exception:
            connection.execute("ROLLBACK")
            raise
        newly_applied.append(migration.version)
    return tuple(newly_applied)


__all__ = ["DEFAULT_NAMESPACE", "Migration", "apply_migrations"]
