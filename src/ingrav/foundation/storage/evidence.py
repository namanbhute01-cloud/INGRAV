"""Generic evidence storage: paths, staged writes, manifests and sweeping.

The database stores facts and relative pointers; bytes live on the filesystem.
A write is visible only after the file is atomically renamed and the row is
marked ``stored``.  Failures leave a ``failed`` row and never claim that
evidence exists.
"""

from __future__ import annotations

import hashlib
import logging
import os
import sqlite3
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ingrav.contracts.records import EvidenceFile, EvidenceStatus
from ingrav.foundation.storage.records import RecordStore, StorageError, to_json, utc_now

LOGGER = logging.getLogger(__name__)

DEFAULT_PATH_TEMPLATE = "{yyyy}/{mm}/{dd}/{record_id}/{role}/{name}.{ext}"
UNASSIGNED_TEMPLATE = "_unassigned/{yyyy}-{mm}-{dd}/{camera_id}/{name}.{ext}"


class PathError(ValueError):
    """An evidence path escaped its root or contained an unsafe component."""


def _safe_component(value: str, *, field: str) -> str:
    if not value or value in {".", ".."}:
        raise PathError(f"{field} must not be empty or a dot segment")
    cleaned = "".join(
        character if character.isalnum() or character in "._-" else "_"
        for character in value.strip()
    )
    if not cleaned or cleaned in {".", ".."}:
        raise PathError(f"{field} contains no safe characters")
    return cleaned[:120]


@dataclass(frozen=True, slots=True)
class EvidencePath:
    """Absolute destination and the relative path stored in SQLite."""

    relative: str
    absolute: Path


class PathManager:
    """The only component that turns record/role/name into an evidence path."""

    def __init__(self, root: str | Path, *, template: str = DEFAULT_PATH_TEMPLATE) -> None:
        self.root = Path(root).expanduser().resolve()
        self.template = template

    def ensure_root(self) -> None:
        """Create the evidence root if it does not exist."""
        self.root.mkdir(parents=True, exist_ok=True)

    def build(
        self,
        *,
        record_id: str,
        role: str,
        name: str,
        ext: str = "jpg",
        captured_at: datetime | None = None,
    ) -> EvidencePath:
        """Build a record-owned path and reject traversal."""
        when = (captured_at or utc_now()).astimezone(timezone.utc)
        fields = {
            "yyyy": f"{when:%Y}",
            "mm": f"{when:%m}",
            "dd": f"{when:%d}",
            "record_id": _safe_component(record_id, field="record_id"),
            "role": _safe_component(role, field="role"),
            "name": _safe_component(name, field="name"),
            "ext": _safe_component(ext.lstrip("."), field="ext"),
        }
        relative = self.template.format(**fields)
        return self._checked(relative)

    def build_unassigned(
        self,
        *,
        camera_id: str,
        name: str,
        ext: str = "jpg",
        captured_at: datetime | None = None,
    ) -> EvidencePath:
        """Build a path for evidence that has no record yet."""
        when = (captured_at or utc_now()).astimezone(timezone.utc)
        relative = UNASSIGNED_TEMPLATE.format(
            yyyy=f"{when:%Y}",
            mm=f"{when:%m}",
            dd=f"{when:%d}",
            camera_id=_safe_component(camera_id, field="camera_id"),
            name=_safe_component(name, field="name"),
            ext=_safe_component(ext.lstrip("."), field="ext"),
        )
        return self._checked(relative)

    def _checked(self, relative: str) -> EvidencePath:
        candidate = (self.root / relative).resolve()
        if not candidate.is_relative_to(self.root):
            raise PathError(f"evidence path escapes root: {relative!r}")
        return EvidencePath(relative=Path(relative).as_posix(), absolute=candidate)

    def resolve(self, relative: str) -> Path:
        """Resolve a stored relative path, rejecting absolute/traversal input."""
        path = Path(relative)
        if path.is_absolute():
            raise PathError("evidence path must be relative")
        return self._checked(path.as_posix()).absolute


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
    ) -> EvidenceFile:
        """Write one BGR frame/crop and return its stored or failed row."""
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
            )
        else:
            destination = self.paths.build(
                record_id=record_id,
                role=role,
                name=filename,
                captured_at=when,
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
            digest = hashlib.sha256(data).hexdigest()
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
        cutoff = utc_now() - timedelta(minutes=stale_minutes)
        finalised = failed = skipped = 0
        for evidence in self.repository.list_by_status(EvidenceStatus.PENDING):
            created = evidence.created_at or utc_now()
            if created > cutoff:
                skipped += 1
                continue
            try:
                absolute = self.paths.resolve(evidence.rel_path)
            except PathError:
                self.repository.mark_failed(evidence.evidence_id, "invalid relative path")
                failed += 1
                continue
            if not absolute.is_file():
                self.repository.mark_failed(
                    evidence.evidence_id, "file missing after pending write"
                )
                failed += 1
                continue
            data = absolute.read_bytes()
            self.repository.mark_stored(
                evidence.evidence_id,
                sha256=hashlib.sha256(data).hexdigest(),
                size=len(data),
                width=None,
                height=None,
            )
            finalised += 1
        return {"finalised": finalised, "failed": failed, "skipped": skipped}

    def orphans(self) -> list[str]:
        """Return files under the evidence root that no row points at."""
        known = {
            evidence.rel_path
            for status in EvidenceStatus
            for evidence in self.repository.list_by_status(status)
        }
        found: list[str] = []
        if not self.paths.root.is_dir():
            return found
        for path in sorted(self.paths.root.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(self.paths.root).as_posix()
            if relative in known or relative.endswith(".partial"):
                continue
            # The manifest is generated from the rows and is not evidence.
            if path.name == "manifest.json":
                continue
            found.append(relative)
        return found

    def manifest(self, record_id: str) -> dict[str, Any]:
        """Build a deterministic manifest for one record."""
        files = self.repository.list_for_record(record_id)
        return {
            "record_id": record_id,
            "generated_at": utc_now().isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "files": [
                {
                    "evidence_id": item.evidence_id,
                    "role": item.role,
                    "kind": item.kind,
                    "camera_id": item.camera_id,
                    "captured_at": item.captured_at.isoformat() if item.captured_at else None,
                    "width": item.width,
                    "height": item.height,
                    "sha256": item.sha256,
                    "rel_path": item.rel_path,
                    "status": item.status.value,
                }
                for item in files
            ],
        }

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
