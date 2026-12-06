"""Tests for the numbered migration runner."""

from __future__ import annotations

import sqlite3

import pytest

from industrial_vision.storage.migrations import Migration, apply_migrations


def test_apply_migrations_records_versions_and_is_idempotent() -> None:
    connection = sqlite3.connect(":memory:", isolation_level=None)
    try:
        migrations = (
            Migration(1, "create_widgets", ("CREATE TABLE widgets (id INTEGER PRIMARY KEY)",)),
            Migration(2, "add_widget_name", ("ALTER TABLE widgets ADD COLUMN name TEXT",)),
        )
        assert apply_migrations(connection, migrations) == (1, 2)
        assert apply_migrations(connection, migrations) == ()
        rows = connection.execute(
            "SELECT version, name FROM schema_migrations ORDER BY version"
        ).fetchall()
        assert rows == [(1, "create_widgets"), (2, "add_widget_name")]
        assert connection.execute("PRAGMA table_info(widgets)").fetchall()
    finally:
        connection.close()


def test_failed_migration_rolls_back_and_is_not_recorded() -> None:
    connection = sqlite3.connect(":memory:", isolation_level=None)
    try:
        broken = (
            Migration(
                1,
                "broken",
                (
                    "CREATE TABLE ok (id INTEGER PRIMARY KEY)",
                    "CREATE TABLE bad (id INTEGER PRIMARY KEY, )",
                ),
            ),
        )
        with pytest.raises(sqlite3.Error):
            apply_migrations(connection, broken)
        assert connection.execute("SELECT version FROM schema_migrations").fetchall() == []
        assert (
            connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='ok'"
            ).fetchone()
            is None
        )
    finally:
        connection.close()
