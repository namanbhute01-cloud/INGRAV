"""CSV / JSONL export for the plate registry.

The exporter is read-only: it selects the documented export columns and never
writes to SQLite.  P1.F owns the registry schema and UI; this module gives the
standalone CLI and the future API one shared serialiser.
"""

from __future__ import annotations

import csv
import io
import json
import sqlite3
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

EXPORT_COLUMNS = (
    "plate_id",
    "text_final",
    "status",
    "confidence",
    "first_seen",
    "last_seen",
    "camera_id",
    "vehicle_class",
    "sightings",
    "plate_crop_path",
)

_SQL_COLUMNS = tuple(
    "best_plate_crop AS plate_crop_path" if column == "plate_crop_path" else column
    for column in EXPORT_COLUMNS
)


def _row_mapping(row: Mapping[str, object]) -> dict[str, object]:
    return {column: row.get(column) for column in EXPORT_COLUMNS}


def export_rows(rows: Sequence[Mapping[str, object]], *, fmt: str) -> str:
    """Serialise registry rows as ``csv`` or ``jsonl``."""
    normalised = fmt.strip().lower()
    if normalised not in {"csv", "jsonl"}:
        raise ValueError("export format must be 'csv' or 'jsonl'")
    if normalised == "csv":
        buffer = io.StringIO()
        writer = csv.DictWriter(
            buffer,
            fieldnames=list(EXPORT_COLUMNS),
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    column: "" if value is None else value
                    for column, value in _row_mapping(row).items()
                }
            )
        return buffer.getvalue()

    lines = [
        json.dumps(
            {column: _json_value(value) for column, value in _row_mapping(row).items()},
            ensure_ascii=False,
        )
        for row in rows
    ]
    return "\n".join(lines) + ("\n" if lines else "")


def _json_value(value: object) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _read_connection(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise FileNotFoundError(f"database not found: {path}")
    connection = sqlite3.connect(str(path))
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only = ON")
    exists = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'plate_records'"
    ).fetchone()
    if exists is None:
        connection.close()
        raise ValueError(f"{path}: no plate_records table; the plate registry is not initialised")
    return connection


def read_plate_rows(db_path: str | Path) -> list[dict[str, object]]:
    """Read the export columns from ``plate_records`` without writing."""
    connection = _read_connection(Path(db_path).expanduser())
    try:
        query = f"SELECT {', '.join(_SQL_COLUMNS)} FROM plate_records ORDER BY first_seen, plate_id"
        try:
            rows = connection.execute(query).fetchall()
        except sqlite3.OperationalError as exc:
            raise ValueError(f"plate_records schema is not exportable: {exc}") from exc
    finally:
        connection.close()
    return [{column: row[column] for column in EXPORT_COLUMNS} for row in rows]


def list_plate_rows(
    db_path: str | Path,
    *,
    statuses: tuple[str, ...] = (),
    text_query: str | None = None,
    camera_id: str | None = None,
    from_ts: str | None = None,
    to_ts: str | None = None,
    limit: int = 50,
    before_plate_id: int | None = None,
) -> tuple[list[dict[str, object]], int | None]:
    """Read one filtered page of registry rows, newest first, without writing.

    Returns ``(rows, next_before_plate_id)``; the cursor is only set when a
    full page was returned, matching the live query semantics.
    """
    if not 1 <= limit <= 500:
        raise ValueError("limit must be in [1, 500]")
    connection = _read_connection(Path(db_path).expanduser())
    columns = {str(row["name"]) for row in connection.execute("PRAGMA table_info(plate_records)")}
    clauses = ["merged_into IS NULL"] if "merged_into" in columns else []
    params: list[object] = []
    if statuses:
        placeholders = ",".join("?" for _ in statuses)
        clauses.append(f"status IN ({placeholders})")
        params.extend(statuses)
    if text_query and text_query.strip():
        clauses.append("lower(text_final) LIKE lower(? || '%')")
        params.append(text_query.strip())
    if camera_id:
        clauses.append("camera_id = ?")
        params.append(camera_id)
    if from_ts:
        clauses.append("last_seen >= ?")
        params.append(from_ts)
    if to_ts:
        clauses.append("first_seen <= ?")
        params.append(to_ts)
    if before_plate_id is not None:
        clauses.append("plate_id < ?")
        params.append(before_plate_id)
    where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    query = (
        f"SELECT {', '.join(_SQL_COLUMNS)} FROM plate_records{where} ORDER BY plate_id DESC LIMIT ?"
    )
    try:
        rows = connection.execute(query, (*params, limit)).fetchall()
    except sqlite3.OperationalError as exc:
        raise ValueError(f"plate_records schema is not listable: {exc}") from exc
    finally:
        connection.close()
    payload = [{column: row[column] for column in EXPORT_COLUMNS} for row in rows]
    next_cursor = int(rows[-1]["plate_id"]) if len(rows) == limit and rows else None
    return payload, next_cursor


def export_plate_records(db_path: str | Path, *, fmt: str) -> str:
    """Read the registry and return a serialised export."""
    return export_rows(read_plate_rows(db_path), fmt=fmt)
