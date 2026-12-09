"""SQLite plate-registry store with a single application writer thread."""

from __future__ import annotations

import hashlib
import json
import logging
import queue
import sqlite3
import threading
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

from ingrav.capabilities.anpr.registry.export import export_plate_records
from ingrav.capabilities.anpr.registry.merge import apply_manual_correction, decide_merge
from ingrav.capabilities.anpr.types import MergeAction, PlateAuditEntry
from ingrav.contracts.types import PlateReading, PlateRecord, PlateStatus
from ingrav.foundation.storage.database import (
    DATABASE_FILENAME as DATABASE_FILENAME,
)
from ingrav.foundation.storage.database import connect_database

LOGGER = logging.getLogger(__name__)

_T = TypeVar("_T")


class PlateStoreError(RuntimeError):
    """The plate registry could not be read or written."""


@dataclass(frozen=True, slots=True)
class PlateListFilters:
    """Read filters for the plate list."""

    status: tuple[PlateStatus, ...] = ()
    text_query: str | None = None
    camera_id: str | None = None
    from_ts: datetime | None = None
    to_ts: datetime | None = None
    limit: int = 50
    before_plate_id: int | None = None

    def __post_init__(self) -> None:
        if self.limit < 1 or self.limit > 500:
            raise ValueError("plate list limit must be in [1, 500]")


@dataclass(frozen=True, slots=True)
class PlateQueryResult:
    """One page of plate rows plus the cursor for the next page."""

    rows: tuple[PlateRecord, ...]
    next_before_plate_id: int | None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("plate timestamps must be timezone-aware")
    return value.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _from_iso(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("plate timestamps must be timezone-aware")
    return parsed.astimezone(timezone.utc)


def _json(value: object) -> str:
    return json.dumps(value, separators=(",", ":"))


def _tuple_of_ints(value: str | None) -> tuple[int, ...]:
    if not value:
        return ()
    raw = json.loads(value)
    return tuple(int(item) for item in raw)


def _tuple_of_alternatives(value: str | None) -> tuple[tuple[str, float], ...]:
    if not value:
        return ()
    raw = json.loads(value)
    return tuple((str(item["text"]), float(item["confidence"])) for item in raw)


@dataclass(frozen=True, slots=True)
class _PlateRow:
    """Internal row view between SQLite and the contract objects."""

    plate_id: int
    camera_id: str
    text_auto: str | None
    text_final: str | None
    status: PlateStatus
    valid_format: str
    confidence: float
    sightings: int
    track_ids: tuple[int, ...]
    first_seen: datetime
    last_seen: datetime
    vehicle_class: str | None
    event_id: int | None
    alternatives: tuple[tuple[str, float], ...]
    best_plate_crop: str | None
    best_vehicle_crop: str | None
    possible_duplicate_of: int | None
    corrected_by: str | None
    corrected_at: datetime | None
    merged_into: int | None
    sha256_plate: str | None = None
    model_info_json: str | None = None


def _row_to_row(row: sqlite3.Row) -> _PlateRow:
    return _PlateRow(
        plate_id=int(row["plate_id"]),
        camera_id=str(row["camera_id"]),
        text_auto=row["text_auto"],
        text_final=row["text_final"],
        status=PlateStatus(str(row["status"])),
        valid_format=str(row["valid_format"] or "none"),
        confidence=float(row["confidence"] or 0.0),
        sightings=int(row["sightings"] or 1),
        track_ids=_tuple_of_ints(row["track_ids_json"]),
        first_seen=_from_iso(str(row["first_seen"])),
        last_seen=_from_iso(str(row["last_seen"])),
        vehicle_class=row["vehicle_class"],
        event_id=row["event_id"],
        alternatives=_tuple_of_alternatives(row["alternatives_json"]),
        best_plate_crop=row["best_plate_crop"],
        best_vehicle_crop=row["best_vehicle_crop"],
        possible_duplicate_of=row["possible_duplicate_of"],
        corrected_by=row["corrected_by"],
        corrected_at=_from_iso(str(row["corrected_at"]))
        if row["corrected_at"] is not None
        else None,
        merged_into=row["merged_into"],
        sha256_plate=row["sha256_plate"],
        model_info_json=row["model_info_json"],
    )


def _record_from_row(row: _PlateRow) -> PlateRecord:
    return PlateRecord(
        plate_id=row.plate_id,
        camera_id=row.camera_id,
        text_auto=row.text_auto,
        text_final=row.text_final,
        status=row.status,
        confidence=row.confidence,
        sightings=row.sightings,
        track_ids=row.track_ids,
        first_seen=row.first_seen,
        last_seen=row.last_seen,
        vehicle_class=row.vehicle_class,
        event_id=row.event_id,
        alternatives=row.alternatives,
        best_plate_crop=row.best_plate_crop,
        best_vehicle_crop=row.best_vehicle_crop,
        possible_duplicate_of=row.possible_duplicate_of,
        corrected_by=row.corrected_by,
        corrected_at=row.corrected_at,
        merged_into=row.merged_into,
    )


_INSERT_SQL = """
INSERT INTO plate_records (
  camera_id, text_auto, text_final, status, valid_format, confidence, sightings,
  track_ids_json, first_seen, last_seen, vehicle_class, event_id, alternatives_json,
  best_plate_crop, best_vehicle_crop, sha256_plate, possible_duplicate_of,
  corrected_by, corrected_at, model_info_json, merged_into, created_at, updated_at
) VALUES (
  :camera_id, :text_auto, :text_final, :status, :valid_format, :confidence, :sightings,
  :track_ids_json, :first_seen, :last_seen, :vehicle_class, :event_id, :alternatives_json,
  :best_plate_crop, :best_vehicle_crop, :sha256_plate, :possible_duplicate_of,
  :corrected_by, :corrected_at, :model_info_json, :merged_into, :created_at, :updated_at
)
"""

_UPDATE_SQL = """
UPDATE plate_records SET
  camera_id = :camera_id, text_auto = :text_auto, text_final = :text_final,
  status = :status, valid_format = :valid_format, confidence = :confidence,
  sightings = :sightings, track_ids_json = :track_ids_json, first_seen = :first_seen,
  last_seen = :last_seen, vehicle_class = :vehicle_class, event_id = :event_id,
  alternatives_json = :alternatives_json, best_plate_crop = :best_plate_crop,
  best_vehicle_crop = :best_vehicle_crop, sha256_plate = :sha256_plate,
  possible_duplicate_of = :possible_duplicate_of, corrected_by = :corrected_by,
  corrected_at = :corrected_at, model_info_json = :model_info_json,
  merged_into = :merged_into, updated_at = :updated_at
WHERE plate_id = :plate_id
"""

_INSERT_AUDIT_SQL = """
INSERT INTO plate_audit (plate_id, action, old_value, new_value, actor, ts)
VALUES (?, ?, ?, ?, ?, ?)
"""


class PlateStore:
    """Plate registry backed by SQLite with one writer thread."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        dedupe_window_s: float = 900.0,
        flag_edit_distance: int = 1,
        retention_days: int = 90,
    ) -> None:
        self._path = Path(db_path)
        self._lock = threading.Lock()
        self._jobs: queue.Queue[tuple[Future[Any], Callable[[], Any]] | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._writer_error: BaseException | None = None
        self._writes = 0
        self._write_errors = 0
        self._retention_days = retention_days
        self._connection: sqlite3.Connection | None = connect_database(self._path)
        self._track_index: dict[tuple[str, int], int] = {}
        self._dedupe_window_s = dedupe_window_s
        self._flag_edit_distance = flag_edit_distance
        self._rebuild_track_index()
        self._start_writer()

    # ---------------------------------------------------------------- lifecycle
    def close(self) -> None:
        """Stop the writer thread and close the database connection."""
        self._jobs.put(None)
        thread = self._thread
        if thread is not None:
            thread.join(timeout=5.0)
        self._thread = None
        connection, self._connection = self._connection, None
        if connection is not None:
            connection.close()

    def _start_writer(self) -> None:
        thread = threading.Thread(
            target=self._run_writer,
            name="anpr-plate-writer",
            daemon=True,
        )
        thread.start()
        self._thread = thread

    def _run_writer(self) -> None:
        while True:
            item = self._jobs.get()
            if item is None:
                break
            future, operation = item
            try:
                result = operation()
            except BaseException as exc:  # fail soft, reported through health
                self._writer_error = exc
                self._write_errors += 1
                LOGGER.error("Plate registry write failed: %s", exc)
                future.set_exception(exc)
            else:
                future.set_result(result)

    def _run(self, operation: Callable[[], _T]) -> _T:
        future: Future[_T] = Future()
        self._jobs.put((future, operation))
        return future.result(10.0)

    # ---------------------------------------------------------------- writes
    def write_reading(
        self,
        camera_id: str,
        reading: PlateReading,
        *,
        vehicle_class: str | None = None,
        event_id: int | None = None,
        plate_crop_path: str | None = None,
        vehicle_crop_path: str | None = None,
        sha256_plate: str | None = None,
        model_info_json: str | None = None,
        dedupe_window_s: float | None = None,
        flag_edit_distance: int | None = None,
    ) -> PlateRecord:
        """Persist one live or finalised reading and return the final row."""

        def operation() -> PlateRecord:
            connection = self._connection
            if connection is None:
                raise PlateStoreError("plate registry database is closed")
            final = self._upsert_reading(
                connection,
                camera_id,
                reading,
                vehicle_class=vehicle_class,
                event_id=event_id,
                plate_crop_path=plate_crop_path,
                vehicle_crop_path=vehicle_crop_path,
                sha256_plate=sha256_plate,
                model_info_json=model_info_json,
                dedupe_window_s=dedupe_window_s
                if dedupe_window_s is not None
                else self._dedupe_window_s,
                flag_edit_distance=flag_edit_distance
                if flag_edit_distance is not None
                else self._flag_edit_distance,
            )
            self._writes += 1
            return _record_from_row(final)

        final_record: PlateRecord = self._run(operation)
        assert final_record is not None
        return final_record

    def _upsert_reading(
        self,
        connection: sqlite3.Connection,
        camera_id: str,
        reading: PlateReading,
        *,
        vehicle_class: str | None,
        event_id: int | None,
        plate_crop_path: str | None,
        vehicle_crop_path: str | None,
        sha256_plate: str | None,
        model_info_json: str | None,
        dedupe_window_s: float = 900.0,
        flag_edit_distance: int = 1,
    ) -> _PlateRow:
        source_id = self._track_index.get((camera_id, reading.track_id))
        source_row: _PlateRow | None = self._load_row(source_id) if source_id is not None else None
        final_row: _PlateRow
        if source_row is None:
            final_row = self._insert_reading(
                connection,
                camera_id,
                reading,
                vehicle_class=vehicle_class,
                event_id=event_id,
                plate_crop_path=plate_crop_path,
                vehicle_crop_path=vehicle_crop_path,
                sha256_plate=sha256_plate,
                model_info_json=model_info_json,
            )
            source_row = final_row
        else:
            final_row = self._update_reading(
                connection,
                source_row,
                reading,
                vehicle_class=vehicle_class,
                event_id=event_id,
                plate_crop_path=plate_crop_path,
                vehicle_crop_path=vehicle_crop_path,
                sha256_plate=sha256_plate,
                model_info_json=model_info_json,
            )
        self._track_index[(camera_id, reading.track_id)] = final_row.plate_id

        if final_row.status is PlateStatus.MANUAL or final_row.status is PlateStatus.UNREADABLE:
            return final_row
        existing = self._existing_for_merge(
            camera_id=camera_id, exclude_plate_id=final_row.plate_id
        )
        decision = decide_merge(
            reading,
            camera_id,
            existing,
            dedupe_window_s=dedupe_window_s,
            flag_edit_distance=flag_edit_distance,
        )
        if decision.action is MergeAction.MERGE and decision.target_plate_id is not None:
            target_id = decision.target_plate_id
            target = self._load_row(target_id) if target_id is not None else None
            if target is None:
                raise PlateStoreError(f"merge target {target_id} disappeared")
            assert source_row is not None
            final_row = self._mark_merged(connection, source_row, target)
            self._track_index[(camera_id, reading.track_id)] = final_row.plate_id
        elif decision.possible_duplicate_of is not None and final_row.possible_duplicate_of is None:
            # Near matches are flagged for the reviewer, never auto-merged.
            flagged = replace(final_row, possible_duplicate_of=decision.possible_duplicate_of)
            connection.execute(_UPDATE_SQL, self._values(flagged, now=_utc_now_iso()))
            final_row = self._load_row(final_row.plate_id)
        return final_row

    def _insert_reading(
        self,
        connection: sqlite3.Connection,
        camera_id: str,
        reading: PlateReading,
        *,
        vehicle_class: str | None,
        event_id: int | None,
        plate_crop_path: str | None,
        vehicle_crop_path: str | None,
        sha256_plate: str | None,
        model_info_json: str | None,
    ) -> _PlateRow:
        now = _utc_now_iso()
        row = _PlateRow(
            plate_id=0,
            camera_id=camera_id,
            text_auto=reading.text_final,
            text_final=reading.text_final,
            status=PlateStatus.UNREADABLE if reading.text_final is None else reading.status,
            valid_format=reading.valid_format,
            confidence=0.0 if reading.text_final is None else reading.confidence,
            sightings=1,
            track_ids=(reading.track_id,),
            first_seen=reading.first_seen or reading.last_seen or datetime.now(timezone.utc),
            last_seen=reading.last_seen or reading.first_seen or datetime.now(timezone.utc),
            vehicle_class=vehicle_class,
            event_id=event_id,
            alternatives=reading.alternatives,
            best_plate_crop=plate_crop_path,
            best_vehicle_crop=vehicle_crop_path,
            possible_duplicate_of=None,
            corrected_by=None,
            corrected_at=None,
            merged_into=None,
            sha256_plate=sha256_plate,
            model_info_json=model_info_json,
        )
        cursor = connection.execute(_INSERT_SQL, self._values(row, now=now))
        plate_id = int(cursor.lastrowid or 0)
        return self._load_row(plate_id)

    def _update_reading(
        self,
        connection: sqlite3.Connection,
        source: _PlateRow,
        reading: PlateReading,
        *,
        vehicle_class: str | None,
        event_id: int | None,
        plate_crop_path: str | None,
        vehicle_crop_path: str | None,
        sha256_plate: str | None,
        model_info_json: str | None,
    ) -> _PlateRow:
        unreadable = reading.status is PlateStatus.UNREADABLE or reading.text_final is None
        updated = replace(
            source,
            text_final=None if unreadable else reading.text_final,
            status=PlateStatus.UNREADABLE if unreadable else reading.status,
            valid_format=reading.valid_format,
            confidence=0.0 if unreadable else reading.confidence,
            sightings=source.sightings + 1,
            last_seen=reading.last_seen or source.last_seen,
            alternatives=reading.alternatives,
            best_plate_crop=plate_crop_path or source.best_plate_crop,
            best_vehicle_crop=vehicle_crop_path or source.best_vehicle_crop,
            vehicle_class=vehicle_class or source.vehicle_class,
            event_id=event_id or source.event_id,
            sha256_plate=sha256_plate or source.sha256_plate,
            model_info_json=model_info_json or source.model_info_json,
        )
        return self._save(updated)

    def _mark_merged(
        self,
        connection: sqlite3.Connection,
        source: _PlateRow | None,
        target: _PlateRow,
    ) -> _PlateRow:
        assert source is not None
        merged = replace(
            target,
            sightings=target.sightings + source.sightings,
            track_ids=tuple(dict.fromkeys((*target.track_ids, *source.track_ids))),
            last_seen=max(target.last_seen, source.last_seen),
            first_seen=min(target.first_seen, source.first_seen),
            alternatives=target.alternatives or source.alternatives,
            best_plate_crop=target.best_plate_crop or source.best_plate_crop,
            best_vehicle_crop=target.best_vehicle_crop or source.best_vehicle_crop,
            text_final=target.text_final or source.text_final,
            status=target.status if target.text_final else source.status,
            confidence=max(source.confidence, target.confidence),
            possible_duplicate_of=target.possible_duplicate_of,
            merged_into=None,
        )
        source_hidden = replace(source, merged_into=target.plate_id)
        connection.execute("BEGIN IMMEDIATE")
        try:
            connection.execute(_UPDATE_SQL, self._values(source_hidden, now=_utc_now_iso()))
            connection.execute(_UPDATE_SQL, self._values(merged, now=_utc_now_iso()))
            connection.execute(
                _INSERT_AUDIT_SQL,
                (
                    source.plate_id,
                    "merge",
                    str(source.plate_id),
                    str(target.plate_id),
                    "operator",
                    _utc_now_iso(),
                ),
            )
            connection.execute("COMMIT")
        except BaseException:
            connection.execute("ROLLBACK")
            raise
        for track_id in source.track_ids:
            self._track_index[(source.camera_id, track_id)] = target.plate_id
        return merged

    def _save(self, row: _PlateRow) -> _PlateRow:
        connection = self._connection
        if connection is None:
            raise PlateStoreError("plate registry database is closed")
        connection.execute(_UPDATE_SQL, self._values(row, now=_utc_now_iso()))
        return row

    def _values(self, row: _PlateRow, *, now: str) -> dict[str, object]:
        return {
            "camera_id": row.camera_id,
            "text_auto": row.text_auto,
            "text_final": row.text_final,
            "status": row.status.value,
            "valid_format": row.valid_format,
            "confidence": row.confidence,
            "sightings": row.sightings,
            "track_ids_json": _json(list(row.track_ids)),
            "first_seen": _iso(row.first_seen) or now,
            "last_seen": _iso(row.last_seen) or now,
            "vehicle_class": row.vehicle_class,
            "event_id": row.event_id,
            "alternatives_json": _json(
                [{"text": text, "confidence": confidence} for text, confidence in row.alternatives],
            ),
            "best_plate_crop": row.best_plate_crop,
            "best_vehicle_crop": row.best_vehicle_crop,
            "sha256_plate": row.sha256_plate
            if row.sha256_plate is not None
            else _sha256_of(row.best_plate_crop),
            "possible_duplicate_of": row.possible_duplicate_of,
            "corrected_by": row.corrected_by,
            "corrected_at": _iso(row.corrected_at),
            "model_info_json": row.model_info_json,
            "merged_into": row.merged_into,
            "created_at": now,
            "updated_at": now,
            "plate_id": row.plate_id,
        }

    def _load_row(self, plate_id: int) -> _PlateRow:
        connection = self._connection
        if connection is None:
            raise PlateStoreError("plate registry database is closed")
        row = connection.execute(
            "SELECT * FROM plate_records WHERE plate_id = ?",
            (plate_id,),
        ).fetchone()
        if row is None:
            raise PlateStoreError(f"plate record {plate_id} not found")
        return _row_to_row(row)

    def _existing_for_merge(self, *, camera_id: str, exclude_plate_id: int) -> list[PlateRecord]:
        connection = self._connection
        if connection is None:
            raise PlateStoreError("plate registry database is closed")
        rows = connection.execute(
            """
            SELECT * FROM plate_records
            WHERE camera_id = ? AND merged_into IS NULL
            ORDER BY plate_id
            """,
            (camera_id,),
        ).fetchall()
        return [
            _record_from_row(_row_to_row(row))
            for row in rows
            if int(row["plate_id"]) != exclude_plate_id
        ]

    # ---------------------------------------------------------------- reads
    def list_plates(self, filters: PlateListFilters) -> PlateQueryResult:
        def operation() -> PlateQueryResult:
            connection = self._connection
            if connection is None:
                raise PlateStoreError("plate registry database is closed")
            clauses: list[str] = ["merged_into IS NULL"]
            params: list[object] = []
            if filters.camera_id is not None:
                clauses.append("camera_id = ?")
                params.append(filters.camera_id)
            if filters.status:
                placeholders = ",".join("?" for _ in filters.status)
                clauses.append(f"status IN ({placeholders})")
                params.extend([status.value for status in filters.status])
            if filters.text_query:
                clauses.append("lower(text_final) LIKE lower(? || '%')")
                params.append(filters.text_query.strip().lower())
            if filters.from_ts is not None:
                clauses.append("last_seen >= ?")
                params.append(_iso(filters.from_ts))
            if filters.to_ts is not None:
                clauses.append("first_seen <= ?")
                params.append(_iso(filters.to_ts))
            if filters.before_plate_id is not None:
                clauses.append("plate_id < ?")
                params.append(filters.before_plate_id)
            where = " AND ".join(clauses)
            sql = f"SELECT * FROM plate_records WHERE {where} ORDER BY plate_id DESC LIMIT ?"
            rows = connection.execute(sql, (*params, filters.limit)).fetchall()
            return PlateQueryResult(
                rows=tuple(_record_from_row(_row_to_row(row)) for row in rows),
                next_before_plate_id=rows[-1]["plate_id"] if len(rows) == filters.limit else None,
            )

        return self._run(operation)

    def get_plate(self, plate_id: int) -> PlateRecord | None:
        def operation() -> PlateRecord | None:
            connection = self._connection
            if connection is None:
                raise PlateStoreError("plate registry database is closed")
            row = connection.execute(
                "SELECT * FROM plate_records WHERE plate_id = ?",
                (plate_id,),
            ).fetchone()
            if row is None:
                return None
            return _record_from_row(_row_to_row(row))

        return self._run(operation)

    def audit_plates(self, plate_id: int) -> tuple[PlateAuditEntry, ...]:
        def operation() -> tuple[PlateAuditEntry, ...]:
            connection = self._connection
            if connection is None:
                raise PlateStoreError("plate registry database is closed")
            rows = connection.execute(
                """
                SELECT plate_id, action, old_value, new_value, actor, ts
                FROM plate_audit WHERE plate_id = ? ORDER BY audit_id
                """,
                (plate_id,),
            ).fetchall()
            return tuple(
                PlateAuditEntry(
                    plate_id=int(row["plate_id"]),
                    action=str(row["action"]),
                    old_value=row["old_value"],
                    new_value=row["new_value"],
                    actor=str(row["actor"] or "operator"),
                    ts=_from_iso(str(row["ts"])),
                )
                for row in rows
            )

        return self._run(operation)

    def export(self, fmt: str) -> str:
        def operation() -> str:
            return export_plate_records(self._path, fmt=fmt)

        return self._run(operation)

    def manual_correction(
        self,
        plate_id: int,
        new_text: str,
        *,
        actor: str,
        ts: datetime,
    ) -> PlateRecord:
        def operation() -> PlateRecord:
            connection = self._connection
            if connection is None:
                raise PlateStoreError("plate registry database is closed")
            source = self._load_row(plate_id)
            corrected, audit = apply_manual_correction(
                _record_from_row(source), new_text, actor=actor, ts=ts
            )
            corrected_row = replace(
                source,
                text_final=corrected.text_final,
                status=corrected.status,
                confidence=corrected.confidence,
                corrected_by=corrected.corrected_by,
                corrected_at=corrected.corrected_at,
            )
            self._save(corrected_row)
            connection.execute(
                _INSERT_AUDIT_SQL,
                (plate_id, audit.action, audit.old_value, audit.new_value, actor, _iso(ts)),
            )
            return _record_from_row(corrected_row)

        return self._run(operation)

    def unmerge(self, plate_id: int) -> PlateRecord:
        def operation() -> PlateRecord:
            connection = self._connection
            if connection is None:
                raise PlateStoreError("plate registry database is closed")
            source = self._load_row(plate_id)
            if source.merged_into is None:
                raise PlateStoreError(f"plate record {plate_id} is not merged")
            target_id = source.merged_into
            target = self._load_row(target_id)
            restored_source = replace(source, merged_into=None)
            self._save(restored_source)
            self._save(
                replace(
                    target,
                    sightings=max(1, target.sightings - source.sightings),
                    track_ids=tuple(
                        track for track in target.track_ids if track not in source.track_ids
                    ),
                ),
            )
            connection.execute(
                _INSERT_AUDIT_SQL,
                (plate_id, "unmerge", str(target_id), str(plate_id), "operator", _utc_now_iso()),
            )
            for track_id in source.track_ids:
                self._track_index[(source.camera_id, track_id)] = source.plate_id
            return _record_from_row(restored_source)

        return self._run(operation)

    def merge_plates(
        self, source_plate_id: int, target_plate_id: int, *, actor: str
    ) -> PlateRecord:
        def operation() -> PlateRecord:
            connection = self._connection
            if connection is None:
                raise PlateStoreError("plate registry database is closed")
            source = self._load_row(source_plate_id)
            target = self._load_row(target_plate_id)
            if source.merged_into is not None:
                raise PlateStoreError(f"plate record {source_plate_id} is already merged")
            if target.merged_into is not None:
                raise PlateStoreError(f"merge target {target_plate_id} is already merged")
            if target.plate_id == source.plate_id:
                raise PlateStoreError("a plate cannot merge into itself")
            connection.execute("BEGIN IMMEDIATE")
            try:
                source_hidden = replace(source, merged_into=target.plate_id)
                connection.execute(_UPDATE_SQL, self._values(source_hidden, now=_utc_now_iso()))
                merged = replace(
                    target,
                    sightings=target.sightings + source.sightings,
                    track_ids=tuple(dict.fromkeys((*target.track_ids, *source.track_ids))),
                    last_seen=max(target.last_seen, source.last_seen),
                    first_seen=min(target.first_seen, source.first_seen),
                    alternatives=target.alternatives or source.alternatives,
                    best_plate_crop=target.best_plate_crop or source.best_plate_crop,
                    best_vehicle_crop=target.best_vehicle_crop or source.best_vehicle_crop,
                    text_final=target.text_final or source.text_final,
                    status=target.status if target.text_final else source.status,
                    confidence=max(source.confidence, target.confidence),
                    possible_duplicate_of=target.possible_duplicate_of,
                    merged_into=None,
                )
                connection.execute(_UPDATE_SQL, self._values(merged, now=_utc_now_iso()))
                connection.execute(
                    _INSERT_AUDIT_SQL,
                    (
                        source.plate_id,
                        "merge",
                        str(source.plate_id),
                        str(target.plate_id),
                        actor,
                        _utc_now_iso(),
                    ),
                )
                connection.execute("COMMIT")
            except BaseException:
                connection.execute("ROLLBACK")
                raise
            for track_id in source.track_ids:
                self._track_index[(source.camera_id, track_id)] = target.plate_id
            return _record_from_row(merged)

        return self._run(operation)

    def purge_expired(self, retention_days: int) -> list[str]:
        def operation() -> list[str]:
            connection = self._connection
            if connection is None:
                raise PlateStoreError("plate registry database is closed")
            rows = connection.execute(
                """
                SELECT plate_id, best_plate_crop, best_vehicle_crop FROM plate_records
                WHERE datetime(last_seen) < datetime('now', ?)
                """,
                (f"-{retention_days} days",),
            ).fetchall()
            plate_ids = [int(row["plate_id"]) for row in rows]
            if not plate_ids:
                return []
            expired = set(plate_ids)
            connection.execute("BEGIN IMMEDIATE")
            try:
                for plate_id in plate_ids:
                    # References from other expired rows must be cleared before
                    # the parent delete; otherwise foreign keys block retention.
                    connection.execute(
                        "UPDATE plate_records SET possible_duplicate_of = NULL "
                        "WHERE possible_duplicate_of = ?",
                        (plate_id,),
                    )
                    references = connection.execute(
                        "SELECT plate_id FROM plate_records WHERE merged_into = ?",
                        (plate_id,),
                    ).fetchall()
                    if any(int(row["plate_id"]) not in expired for row in references):
                        raise PlateStoreError(
                            f"plate record {plate_id} is still referenced by a retained merge"
                        )
                    connection.execute(
                        "UPDATE plate_records SET merged_into = NULL WHERE merged_into = ?",
                        (plate_id,),
                    )
                    connection.execute("DELETE FROM plate_audit WHERE plate_id = ?", (plate_id,))
                    connection.execute("DELETE FROM plate_records WHERE plate_id = ?", (plate_id,))
                connection.execute("COMMIT")
            except BaseException:
                connection.execute("ROLLBACK")
                raise

            self._track_index = {
                key: value for key, value in self._track_index.items() if value not in expired
            }
            deleted: list[str] = []
            root = self._path.parent.resolve()
            for row in rows:
                for column in ("best_plate_crop", "best_vehicle_crop"):
                    raw = row[column]
                    if not raw:
                        continue
                    path = Path(str(raw))
                    try:
                        resolved = path.resolve()
                        if resolved.is_relative_to(root) and resolved.is_file():
                            resolved.unlink()
                            deleted.append(str(resolved))
                    except OSError as exc:
                        LOGGER.warning("Expired plate evidence could not be removed: %s", exc)
            return deleted

        return self._run(operation)

    # ---------------------------------------------------------------- internals
    def _rebuild_track_index(self) -> None:
        if self._connection is None:
            return
        rows = self._connection.execute(
            "SELECT plate_id, camera_id, track_ids_json, merged_into FROM plate_records",
        ).fetchall()
        for row in rows:
            camera_id = str(row["camera_id"])
            if row["merged_into"] is not None:
                continue
            for track_id in _tuple_of_ints(row["track_ids_json"]):
                self._track_index[(camera_id, track_id)] = int(row["plate_id"])

    def health(self) -> dict[str, object]:
        """Writer liveness counters for the ANPR health endpoint."""
        with self._lock:
            writer_error = self._writer_error
            writes = self._writes
            write_errors = self._write_errors
        return {
            "database": str(self._path),
            "retention_days": self._retention_days,
            "writer_ok": self._thread is not None and self._thread.is_alive(),
            "writer_error": type(writer_error).__name__ if writer_error is not None else None,
            "writes": writes,
            "write_errors": write_errors,
        }


def _sha256_of(path: str | None) -> str | None:
    if not path:
        return None
    digest = hashlib.sha256()
    try:
        with Path(path).open("rb") as handle:
            for block in iter(lambda: handle.read(65536), b""):
                digest.update(block)
    except OSError:
        return None
    return digest.hexdigest()
