"""Generic export writers.

Storage knows how to quote and rotate a CSV; the use case owns the ordered
columns and the JSON paths they read.  Files are generated from the database,
never edited by hand.
"""

from __future__ import annotations

import csv
import json
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

try:  # pragma: no cover - platform branch
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]


@dataclass(frozen=True, slots=True)
class Column:
    """One CSV column: name plus a dot-path or JSON pointer into the record."""

    name: str
    path: str
    default: str = ""
    format: str | None = None

    def value(self, document: Mapping[str, Any]) -> str:
        """Resolve the column value and render it as a cell string."""
        raw = resolve_path(document, self.path)
        if raw is None:
            return self.default
        if self.format == "json":
            return json.dumps(raw, ensure_ascii=False, sort_keys=True)
        if isinstance(raw, bool):
            return "true" if raw else "false"
        return str(raw)


def resolve_path(document: Mapping[str, Any], path: str) -> Any:
    """Read ``a.b.c`` or ``/a/b/0`` from a nested mapping/list."""
    if not path:
        return document
    parts = (
        [part for part in path.strip("/").split("/")]
        if path.startswith("/") or "/" in path
        else path.split(".")
    )
    value: Any = document
    for part in parts:
        if part == "":
            continue
        if isinstance(value, Mapping):
            if part not in value:
                return None
            value = value[part]
        elif isinstance(value, (list, tuple)) and part.isdigit():
            index = int(part)
            if index >= len(value):
                return None
            value = value[index]
        else:
            return None
    return value


def _guard(cell: str) -> str:
    """Prevent spreadsheet formula injection for user-controlled text."""
    if cell and cell[0] in {"=", "+", "-", "@"}:
        return "'" + cell
    return cell


def _write(handle: TextIO, columns: Sequence[Column], rows: Iterable[Mapping[str, Any]]) -> None:
    writer = csv.writer(handle, lineterminator="\r\n", quoting=csv.QUOTE_MINIMAL)
    if handle.tell() == 0:
        writer.writerow([column.name for column in columns])
    for row in rows:
        writer.writerow([_guard(column.value(row)) for column in columns])


def write_csv(
    path: str | Path,
    columns: Sequence[Column],
    rows: Iterable[Mapping[str, Any]],
    *,
    bom: bool = False,
) -> Path:
    """Replace *path* with a complete, UTF-8 CSV export."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    encoding = "utf-8-sig" if bom else "utf-8"
    with partial.open("w", encoding=encoding, newline="") as handle:
        _write(handle, columns, rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(partial, target)
    return target


def append_csv(
    path: str | Path,
    columns: Sequence[Column],
    rows: Iterable[Mapping[str, Any]],
) -> Path:
    """Append rows under an exclusive lock, writing the header once."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a+", encoding="utf-8", newline="") as handle:
        if fcntl is not None:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            handle.seek(0, os.SEEK_END)
            _write(handle, columns, rows)
            handle.flush()
            os.fsync(handle.fileno())
        finally:
            if fcntl is not None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    return target


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> Path:
    """Write one canonical JSON object per line, atomically."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    with partial.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(partial, target)
    return target


__all__ = ["Column", "append_csv", "resolve_path", "write_csv", "write_jsonl"]
