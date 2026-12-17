"""Detection and model-run persistence.

Storage receives already-made decisions: a class name, a confidence and a box
in full-frame coordinates.  It never runs a model and never invents a value.
Rows may be linked to a use-case record; unlinked rows are retained according
to the configured policy.
"""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from ingrav.contracts.records import require_aware
from ingrav.contracts.types import Box
from ingrav.foundation.storage.database.records import RecordStore, StorageError, to_json, utc_now


@dataclass(frozen=True, slots=True)
class DetectionRow:
    """One persisted detector output."""

    detection_id: int
    class_name: str
    confidence: float | None
    box: Box | None
    camera_id: str | None = None
    frame_id: int | None = None
    captured_at: datetime | None = None
    model_run_id: str | None = None
    record_id: str | None = None
    track_id: int | None = None
    original_class_name: str | None = None
    model_id: str | None = None
    model_version: str | None = None
    backend: str | None = None
    evidence_id: str | None = None
    evidence_path: str | None = None
    evidence_status: str | None = None


@dataclass(frozen=True, slots=True)
class ModelRun:
    """One backend invocation set, identified for reproducibility."""

    model_run_id: str
    model_id: str
    backend: str
    version: str | None = None
    sha256: str | None = None
    device: str | None = None
    imgsz: int | None = None
    started_at: datetime | None = None
    ended_at: datetime | None = None
    config: Mapping[str, Any] | None = None


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _parse(value: object) -> datetime | None:
    if value is None:
        return None
    return datetime.fromisoformat(str(value).replace("Z", "+00:00")).astimezone(timezone.utc)


def _model_run_from_row(row: sqlite3.Row) -> ModelRun:
    return ModelRun(
        model_run_id=str(row["model_run_id"]),
        model_id=str(row["model_id"]),
        backend=str(row["backend"]),
        version=str(row["version"]) if row["version"] is not None else None,
        sha256=str(row["sha256"]) if row["sha256"] is not None else None,
        device=str(row["device"]) if row["device"] is not None else None,
        imgsz=int(row["imgsz"]) if row["imgsz"] is not None else None,
        started_at=_parse(row["started_at"]),
        ended_at=_parse(row["ended_at"]),
        config=__import__("json").loads(str(row["config_json"] or "{}")),
    )


def _detection_filters(
    *,
    camera_id: str | None = None,
    record_id: str | None = None,
    class_name: str | None = None,
    q: str | None = None,
) -> tuple[str, list[object]]:
    clauses: list[str] = []
    params: list[object] = []
    if camera_id is not None:
        clauses.append("camera_id = ?")
        params.append(camera_id)
    if record_id is not None:
        clauses.append("record_id = ?")
        params.append(record_id)
    if class_name is not None:
        clauses.append("class_name = ?")
        params.append(class_name)
    if q is not None and q.strip():
        like = f"%{q.strip()}%"
        clauses.append(
            "(camera_id LIKE ? OR class_name LIKE ? OR CAST(track_id AS TEXT) LIKE ? "
            "OR CAST(id AS TEXT) LIKE ?)"
        )
        params.extend([like, like, like, like])
    where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    return where, params


def _row(row: sqlite3.Row) -> DetectionRow:
    box = None
    if row["x1"] is not None:
        box = Box(
            x0=float(row["x1"]),
            y0=float(row["y1"]),
            x1=float(row["x2"]),
            y1=float(row["y2"]),
        )
    return DetectionRow(
        detection_id=int(row["id"]),
        class_name=str(row["class_name"]),
        confidence=float(row["confidence"]) if row["confidence"] is not None else None,
        box=box,
        camera_id=str(row["camera_id"]) if row["camera_id"] is not None else None,
        frame_id=int(row["frame_id"]) if row["frame_id"] is not None else None,
        captured_at=_parse(row["captured_at"]),
        model_run_id=str(row["model_run_id"]) if row["model_run_id"] is not None else None,
        record_id=str(row["record_id"]) if row["record_id"] is not None else None,
        track_id=int(row["track_id"]) if row["track_id"] is not None else None,
        original_class_name=(
            str(row["original_class_name"]) if row["original_class_name"] is not None else None
        ),
        model_id=str(row["model_id"]) if row["model_id"] is not None else None,
        model_version=str(row["model_version"]) if row["model_version"] is not None else None,
        backend=str(row["backend"]) if row["backend"] is not None else None,
        evidence_id=str(row["evidence_id"]) if row["evidence_id"] is not None else None,
        evidence_path=str(row["evidence_path"]) if row["evidence_path"] is not None else None,
        evidence_status=(
            str(row["evidence_status"]) if row["evidence_status"] is not None else None
        ),
    )


class DetectionRepository:
    """Append-only detection rows on the shared record-store connection."""

    def __init__(self, store: RecordStore) -> None:
        self.store = store

    def append(
        self,
        *,
        class_name: str,
        camera_id: str | None = None,
        frame_id: int | None = None,
        captured_at: datetime | None = None,
        confidence: float | None = None,
        box: Box | None = None,
        model_run_id: str | None = None,
        record_id: str | None = None,
        track_id: int | None = None,
        original_class_name: str | None = None,
        model_id: str | None = None,
        model_version: str | None = None,
        backend: str | None = None,
        evidence_id: str | None = None,
        evidence_path: str | None = None,
        evidence_status: str | None = None,
    ) -> DetectionRow:
        """Insert one row and return the stored shape."""
        if not class_name.strip():
            raise ValueError("class_name must not be empty")
        if confidence is not None and not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        if track_id is not None and track_id < 0:
            raise ValueError("track_id must be >= 0")
        when = captured_at or utc_now()
        require_aware(when, "DetectionRow.captured_at")
        with self.store._lock:
            cursor = self.store.connection.execute(
                """
                INSERT INTO detections (
                  camera_id, frame_id, captured_at, class_name, confidence,
                  x1, y1, x2, y2, model_run_id, record_id, track_id,
                  original_class_name, model_id, model_version, backend,
                  evidence_id, evidence_path, evidence_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    camera_id,
                    frame_id,
                    _iso(when),
                    class_name,
                    confidence,
                    box.x0 if box else None,
                    box.y0 if box else None,
                    box.x1 if box else None,
                    box.y1 if box else None,
                    model_run_id,
                    record_id,
                    track_id,
                    original_class_name,
                    model_id,
                    model_version,
                    backend,
                    evidence_id,
                    evidence_path,
                    evidence_status,
                ),
            )
            new_id = cursor.lastrowid
            if new_id is None:  # pragma: no cover - SQLite always returns one
                raise StorageError("detection insert returned no row id")
            row = self.store.connection.execute(
                "SELECT * FROM detections WHERE id = ?", (int(new_id),)
            ).fetchone()
        if row is None:  # pragma: no cover
            raise StorageError("detection row disappeared after insert")
        return _row(row)

    def list_for_record(self, record_id: str, *, limit: int = 10_000) -> list[DetectionRow]:
        """Return a record's detections oldest first."""
        with self.store._lock:
            rows = self.store.connection.execute(
                "SELECT * FROM detections WHERE record_id = ? ORDER BY id LIMIT ?",
                (record_id, limit),
            ).fetchall()
        return [_row(row) for row in rows]

    def list_for_camera(self, camera_id: str, *, limit: int = 100) -> list[DetectionRow]:
        """Return the newest detections for one camera."""
        with self.store._lock:
            rows = self.store.connection.execute(
                "SELECT * FROM detections WHERE camera_id = ? ORDER BY id DESC LIMIT ?",
                (camera_id, limit),
            ).fetchall()
        return [_row(row) for row in rows]

    def query(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        camera_id: str | None = None,
        record_id: str | None = None,
        class_name: str | None = None,
        q: str | None = None,
    ) -> list[DetectionRow]:
        """Return filtered detections newest first, for the operator dashboard."""
        if limit <= 0:
            raise ValueError("limit must be > 0")
        if offset < 0:
            raise ValueError("offset must be >= 0")
        where, params = _detection_filters(
            camera_id=camera_id,
            record_id=record_id,
            class_name=class_name,
            q=q,
        )
        with self.store._lock:
            rows = self.store.connection.execute(
                f"SELECT * FROM detections{where} ORDER BY id DESC LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()
        return [_row(row) for row in rows]

    def list_all(self, *, limit: int = 1_000_000, after_id: int = 0) -> list[DetectionRow]:
        """Return detections oldest first, for CSV regeneration."""
        with self.store._lock:
            rows = self.store.connection.execute(
                "SELECT * FROM detections WHERE id > ? ORDER BY id LIMIT ?",
                (after_id, limit),
            ).fetchall()
        return [_row(row) for row in rows]

    def get(self, detection_id: int) -> DetectionRow | None:
        """Return one detection row or ``None``."""
        with self.store._lock:
            row = self.store.connection.execute(
                "SELECT * FROM detections WHERE id = ?", (detection_id,)
            ).fetchone()
        return _row(row) if row else None

    def set_evidence(
        self,
        detection_id: int,
        *,
        evidence_id: str,
        evidence_path: str | None,
        evidence_status: str,
    ) -> None:
        """Attach the outcome of one evidence write to a detection row."""
        with self.store._lock:
            self.store.connection.execute(
                """
                UPDATE detections
                SET evidence_id = ?, evidence_path = ?, evidence_status = ?
                WHERE id = ?
                """,
                (evidence_id, evidence_path, evidence_status, detection_id),
            )

    def attach(self, detection_ids: Sequence[int], record_id: str) -> int:
        """Link unassigned detections to a record in one transaction."""
        if not detection_ids:
            return 0
        unique = sorted(set(int(value) for value in detection_ids))
        with self.store._lock:
            connection = self.store.connection
            connection.execute("BEGIN IMMEDIATE")
            try:
                cursor = connection.executemany(
                    "UPDATE detections SET record_id = ? WHERE id = ?",
                    [(record_id, value) for value in unique],
                )
                connection.execute("COMMIT")
            except Exception:
                connection.execute("ROLLBACK")
                raise
        return int(cursor.rowcount)

    def count(
        self,
        *,
        record_id: str | None = None,
        camera_id: str | None = None,
        class_name: str | None = None,
        q: str | None = None,
    ) -> int:
        """Count stored detections matching the filters."""
        where, params = _detection_filters(
            camera_id=camera_id,
            record_id=record_id,
            class_name=class_name,
            q=q,
        )
        with self.store._lock:
            row = self.store.connection.execute(
                f"SELECT COUNT(*) FROM detections{where}", params
            ).fetchone()
        return int(row[0]) if row else 0

    def class_counts(self) -> dict[str, int]:
        """Count detections per canonical class, largest group first."""
        with self.store._lock:
            rows = self.store.connection.execute(
                "SELECT class_name, COUNT(*) FROM detections "
                "GROUP BY class_name ORDER BY COUNT(*) DESC, class_name"
            ).fetchall()
        return {str(row[0]): int(row[1]) for row in rows}

    def last_captured_at(self) -> datetime | None:
        """Return the newest capture timestamp, or ``None`` with no rows."""
        with self.store._lock:
            row = self.store.connection.execute(
                "SELECT MAX(captured_at) FROM detections"
            ).fetchone()
        return _parse(row[0]) if row and row[0] is not None else None

    def delete_for_records(self, record_ids: Sequence[str]) -> int:
        """Delete detections attached to the given records (retention hook)."""
        if not record_ids:
            return 0
        placeholders = ",".join("?" for _ in record_ids)
        with self.store._lock:
            cursor = self.store.connection.execute(
                f"DELETE FROM detections WHERE record_id IN ({placeholders})",
                list(record_ids),
            )
        return int(cursor.rowcount)


class ModelRunRepository:
    """Start/finish records that make a detection run reproducible."""

    def __init__(self, store: RecordStore) -> None:
        self.store = store

    def start(
        self,
        *,
        model_id: str,
        backend: str,
        version: str | None = None,
        sha256: str | None = None,
        device: str | None = None,
        imgsz: int | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> ModelRun:
        """Insert a started run and return it."""
        if not model_id.strip() or not backend.strip():
            raise ValueError("model_id and backend must not be empty")
        run_id = f"MR-{uuid.uuid4().hex[:16]}"
        now = utc_now()
        with self.store._lock:
            self.store.connection.execute(
                """
                INSERT INTO model_runs (
                  model_run_id, model_id, backend, version, sha256, device,
                  imgsz, started_at, config_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    model_id,
                    backend,
                    version,
                    sha256,
                    device,
                    imgsz,
                    _iso(now),
                    to_json(config or {}),
                ),
            )
        return ModelRun(
            model_run_id=run_id,
            model_id=model_id,
            backend=backend,
            version=version,
            sha256=sha256,
            device=device,
            imgsz=imgsz,
            started_at=now,
            config=config,
        )

    def finish(self, model_run_id: str) -> None:
        """Record the end time; closing twice keeps the first value."""
        with self.store._lock:
            self.store.connection.execute(
                "UPDATE model_runs SET ended_at = COALESCE(ended_at, ?) WHERE model_run_id = ?",
                (_iso(utc_now()), model_run_id),
            )

    def list_all(self, *, limit: int = 100_000) -> list[ModelRun]:
        """Return every model run oldest first, for CSV regeneration."""
        with self.store._lock:
            rows = self.store.connection.execute(
                "SELECT * FROM model_runs ORDER BY started_at, model_run_id LIMIT ?",
                (limit,),
            ).fetchall()
        return [_model_run_from_row(row) for row in rows]

    def list_recent(self, *, limit: int = 20) -> list[ModelRun]:
        """Return the newest model runs first, for the operator dashboard."""
        if limit <= 0:
            raise ValueError("limit must be > 0")
        with self.store._lock:
            rows = self.store.connection.execute(
                "SELECT * FROM model_runs ORDER BY started_at DESC, model_run_id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [_model_run_from_row(row) for row in rows]

    def get(self, model_run_id: str) -> ModelRun | None:
        """Return one run or ``None``."""
        with self.store._lock:
            row = self.store.connection.execute(
                "SELECT * FROM model_runs WHERE model_run_id = ?", (model_run_id,)
            ).fetchone()
        if row is None:
            return None
        return ModelRun(
            model_run_id=str(row["model_run_id"]),
            model_id=str(row["model_id"]),
            backend=str(row["backend"]),
            version=str(row["version"]) if row["version"] is not None else None,
            sha256=str(row["sha256"]) if row["sha256"] is not None else None,
            device=str(row["device"]) if row["device"] is not None else None,
            imgsz=int(row["imgsz"]) if row["imgsz"] is not None else None,
            started_at=_parse(row["started_at"]),
            ended_at=_parse(row["ended_at"]),
            config=__import__("json").loads(str(row["config_json"] or "{}")),
        )


__all__ = ["DetectionRepository", "DetectionRow", "ModelRun", "ModelRunRepository"]
