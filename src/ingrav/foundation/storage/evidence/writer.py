"""Generic evidence storage: paths, staged writes, manifests and sweeping.

The database stores facts and relative pointers; bytes live on the filesystem.
A write is visible only after the file is atomically renamed and the row is
marked ``stored``.  Failures leave a ``failed`` row and never claim that
evidence exists.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ingrav.contracts.records import EvidenceFile, EvidenceStatus
from ingrav.foundation.storage.database.records import (
    RecordStore,
    StorageError,
    to_json,
    utc_now,
)
from ingrav.foundation.storage.evidence.checksum import sha256_bytes
from ingrav.foundation.storage.evidence.path_manager import (
    DEFAULT_PATH_TEMPLATE,
    EvidencePath,
    PathError,
    PathManager,
)

LOGGER = logging.getLogger(__name__)


def _evidence_from_row(row: sqlite3.Row) -> EvidenceFile:
    captured = row["captured_at"]
    created = row["created_at"]
    return EvidenceFile(
        evidence_id=str(row["evidence_id"]),
        record_id=str(row["record_id"]) if row["record_id"] is not None else None,
        camera_id=str(row["camera_id"]) if row["camera_id"] is not None else None,
        role=str(row["role"]),
        kind=str(row["kind"]),
        rel_path=str(row["rel_path"]),
        status=EvidenceStatus(str(row["status"])),
        sha256=str(row["sha256"]) if row["sha256"] is not None else None,
        size=int(row["size"]) if row["size"] is not None else None,
        width=int(row["width"]) if row["width"] is not None else None,
        height=int(row["height"]) if row["height"] is not None else None,
        captured_at=datetime.fromisoformat(str(captured).replace("Z", "+00:00"))
        if captured
        else None,
        created_at=datetime.fromisoformat(str(created).replace("Z", "+00:00")) if created else None,
        error=str(row["error"]) if row["error"] is not None else None,
        meta=__import__("json").loads(str(row["meta_json"] or "{}")),
    )


class EvidenceRepository:
    """CRUD for ``evidence_files`` using the record store's single connection."""

    def __init__(self, store: RecordStore) -> None:
        self.store = store

    def create_pending(
        self,
        *,
        evidence_id: str,
        record_id: str | None,
        camera_id: str | None,
        role: str,
        kind: str,
        rel_path: str,
        captured_at: datetime | None,
        meta: Mapping[str, Any] | None = None,
    ) -> EvidenceFile:
        with self.store._lock:
            connection = self.store.connection
            connection.execute(
                """
                INSERT INTO evidence_files (
                  evidence_id, record_id, camera_id, role, kind, rel_path, status,
                  captured_at, created_at, meta_json
                ) VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?)
                """,
                (
                    evidence_id,
                    record_id,
                    camera_id,
                    role,
                    kind,
                    rel_path,
                    captured_at.astimezone(timezone.utc)
                    .isoformat(timespec="milliseconds")
                    .replace("+00:00", "Z")
                    if captured_at
                    else None,
                    utc_now().isoformat(timespec="milliseconds").replace("+00:00", "Z"),
                    to_json(meta or {}),
                ),
            )
            row = connection.execute(
                "SELECT * FROM evidence_files WHERE evidence_id = ?", (evidence_id,)
            ).fetchone()
            if row is None:  # pragma: no cover
                raise StorageError("evidence row disappeared after insert")
            return _evidence_from_row(row)

    def mark_stored(
        self,
        evidence_id: str,
        *,
        sha256: str,
        size: int,
        width: int | None,
        height: int | None,
    ) -> EvidenceFile:
        with self.store._lock:
            self.store.connection.execute(
                """
                UPDATE evidence_files
                SET status = 'stored', sha256 = ?, size = ?, width = ?, height = ?, error = NULL
                WHERE evidence_id = ?
                """,
                (sha256, size, width, height, evidence_id),
            )
            return self.require(evidence_id)

    def mark_failed(self, evidence_id: str, error: str) -> EvidenceFile:
        with self.store._lock:
            self.store.connection.execute(
                "UPDATE evidence_files SET status = 'failed', error = ? WHERE evidence_id = ?",
                (error[:500], evidence_id),
            )
            return self.require(evidence_id)

    def get(self, evidence_id: str) -> EvidenceFile | None:
        with self.store._lock:
            row = self.store.connection.execute(
                "SELECT * FROM evidence_files WHERE evidence_id = ?", (evidence_id,)
            ).fetchone()
            return _evidence_from_row(row) if row else None

    def require(self, evidence_id: str) -> EvidenceFile:
        value = self.get(evidence_id)
        if value is None:
            raise KeyError(evidence_id)
        return value

    def list_for_record(self, record_id: str) -> list[EvidenceFile]:
        with self.store._lock:
            rows = self.store.connection.execute(
                "SELECT * FROM evidence_files WHERE record_id = ? ORDER BY created_at, evidence_id",
                (record_id,),
            ).fetchall()
            return [_evidence_from_row(row) for row in rows]

    def list_by_status(self, status: EvidenceStatus) -> list[EvidenceFile]:
        with self.store._lock:
            rows = self.store.connection.execute(
                "SELECT * FROM evidence_files WHERE status = ? ORDER BY created_at",
                (status.value,),
            ).fetchall()
            return [_evidence_from_row(row) for row in rows]

    def list_unassigned(
        self, *, camera_id: str | None = None, limit: int = 1_000
    ) -> list[EvidenceFile]:
        """Evidence written before a record existed, newest first."""
        clauses = ["record_id IS NULL"]
        params: list[object] = []
        if camera_id is not None:
            clauses.append("camera_id = ?")
            params.append(camera_id)
        params.append(limit)
        with self.store._lock:
            rows = self.store.connection.execute(
                "SELECT * FROM evidence_files WHERE "
                + " AND ".join(clauses)
                + " ORDER BY created_at DESC LIMIT ?",
                params,
            ).fetchall()
            return [_evidence_from_row(row) for row in rows]


class EvidenceWriter:
    """Encode, stage, atomically publish and mark evidence as stored."""

    def __init__(
        self,
        repository: EvidenceRepository,
        paths: PathManager,
        *,
        jpeg_quality: int = 90,
    ) -> None:
        if not 1 <= jpeg_quality <= 100:
            raise ValueError("jpeg_quality must be in [1, 100]")
        self.repository = repository
        self.paths = paths
        self.jpeg_quality = jpeg_quality

    def capture(
        self,
        *,
        record_id: str | None,
        camera_id: str,
        role: str,
        kind: str,
        image_bgr: Any,
        captured_at: datetime | None = None,
        name: str | None = None,
        meta: Mapping[str, Any] | None = None,
        class_name: str | None = None,
    ) -> EvidenceFile:
        """Write one BGR frame/crop and return its stored or failed row.

        When *class_name* is given, the path gets a class directory before
        the file name.
        """
        from ingrav.foundation.storage.codec import encode_jpeg

        when = captured_at or utc_now()
        data, width, height = encode_jpeg(image_bgr, quality=self.jpeg_quality)
        evidence_id = f"EV-{uuid.uuid4().hex[:16]}"
        filename = name or evidence_id
        if record_id is None:
            destination = self.paths.build_unassigned(
                camera_id=camera_id,
                name=filename,
                captured_at=when,
                class_name=class_name,
            )
        else:
            destination = self.paths.build(
                record_id=record_id,
                role=role,
                name=filename,
                captured_at=when,
                class_name=class_name,
            )
        return self.write_bytes(
            evidence_id=evidence_id,
            record_id=record_id,
            camera_id=camera_id,
            role=role,
            kind=kind,
            destination=destination,
            data=data,
            captured_at=when,
            width=width,
            height=height,
            meta=meta,
        )

    def write_bytes(
        self,
        *,
        evidence_id: str,
        record_id: str | None,
        camera_id: str,
        role: str,
        kind: str,
        destination: EvidencePath,
        data: bytes,
        captured_at: datetime,
        width: int | None = None,
        height: int | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> EvidenceFile:
        """Staged write used by ``capture`` and by tests/tools with encoded bytes."""
        pending = self.repository.create_pending(
            evidence_id=evidence_id,
            record_id=record_id,
            camera_id=camera_id,
            role=role,
            kind=kind,
            rel_path=destination.relative,
            captured_at=captured_at,
            meta=meta,
        )
        final = destination.absolute
        partial = final.with_name(final.name + ".partial")
        try:
            final.parent.mkdir(parents=True, exist_ok=True)
            with partial.open("wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(partial, final)
            self._fsync_directory(final.parent)
            digest = sha256_bytes(data)
            return self.repository.mark_stored(
                pending.evidence_id,
                sha256=digest,
                size=len(data),
                width=width,
                height=height,
            )
        except OSError as exc:
            try:
                partial.unlink(missing_ok=True)
            except OSError:  # pragma: no cover - best effort
                LOGGER.debug("could not remove partial evidence %s", partial)
            LOGGER.warning("evidence write failed: %s", exc)
            return self.repository.mark_failed(pending.evidence_id, f"{type(exc).__name__}: {exc}")

    @staticmethod
    def _fsync_directory(directory: Path) -> None:
        try:
            descriptor = os.open(directory, os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(descriptor)
        except OSError:
            pass
        finally:
            os.close(descriptor)

    def sweep(self, *, stale_minutes: int = 15) -> dict[str, int]:
        """Finalise pending rows whose file exists, fail the rest."""
        from ingrav.foundation.storage.evidence.sweeper import sweep_pending

        return sweep_pending(self.repository, self.paths, stale_minutes=stale_minutes)

    def orphans(self) -> list[str]:
        """Return files under the evidence root that no row points at."""
        from ingrav.foundation.storage.evidence.sweeper import find_orphans

        return find_orphans(self.repository, self.paths.root)

    def manifest(self, record_id: str) -> dict[str, Any]:
        """Build a deterministic manifest for one record."""
        from ingrav.foundation.storage.evidence.manifest import build_manifest

        return build_manifest(record_id, self.repository.list_for_record(record_id))

    def write_manifest(self, record_id: str, *, path: Path | None = None) -> Path:
        """Write ``manifest.json`` atomically inside the record's evidence folder."""
        target = path or (
            self.paths.build(
                record_id=record_id,
                role="_manifest",
                name="manifest",
                ext="json",
            ).absolute
        )
        data = to_json(self.manifest(record_id)).encode()
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".partial")
        with partial.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(partial, target)
        return target


__all__ = [
    "DEFAULT_PATH_TEMPLATE",
    "EvidencePath",
    "EvidenceRepository",
    "EvidenceWriter",
    "PathError",
    "PathManager",
]
