"""Archive stored detection evidence to Google Drive.

The service is deliberately small and synchronous: the background worker owns
the loop, leases and backoff, while this module owns the per-file protocol.

Order of operations (never reordered):

1. read the evidence row and resolve its local path;
2. verify the local bytes against the SHA-256/size recorded in SQLite;
3. find or create the class folder on Drive;
4. find an existing remote copy by the reserved Drive id or stable evidence id;
5. upload with a pre-generated Drive id and the evidence id in ``appProperties``;
6. verify remote id, parent, name, size, MD5 and the recorded SHA-256;
7. mark the outbox row ``verified``;
8. delete the local file;
9. mark the outbox row ``local_deleted``.

A local file is never removed before step 6 succeeds.  A failed step leaves the
original file in place so a later attempt or the operator can recover it.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from ingrav.contracts.archive import ArchiveRecord, ArchiveStatus
from ingrav.contracts.records import EvidenceFile, EvidenceStatus
from ingrav.contracts.taxonomy import detection_folder_names
from ingrav.foundation.storage.archive.drive import (
    DRIVE_FILE_SCOPE,
    DriveAuthError,
    DriveConflict,
    DriveError,
    DriveGateway,
    DriveNotFound,
    RemoteFile,
    mime_type_for,
)
from ingrav.foundation.storage.archive.layout import (
    ARCHIVE_ROOT_NAME,
    DETECTIONS_FOLDER,
    EXPORTS_FOLDER,
    RECORDS_FOLDER,
    evidence_folder_parts,
    evidence_remote_name,
)
from ingrav.foundation.storage.archive.outbox import ArchiveOutbox
from ingrav.foundation.storage.archive.verification import (
    FileChecksums,
    file_checksums,
    verify_existing_remote,
    verify_uploaded_file,
)
from ingrav.foundation.storage.database.records import utc_now
from ingrav.foundation.storage.evidence import EvidenceRepository, PathError, PathManager

LOGGER = logging.getLogger(__name__)

_FOLDER_MIME = "application/vnd.google-apps.folder"
_FOLDER_CACHE_LIMIT = 512


@dataclass(frozen=True, slots=True)
class ArchiveOutcome:
    """Result of archiving one outbox row."""

    evidence_id: str
    status: ArchiveStatus
    error: str | None = None
    uploaded: bool = False
    local_deleted: bool = False
    retryable: bool = False
    auth_error: bool = False


def _unlink(path: Path) -> None:
    path.unlink(missing_ok=True)


def ensure_archive_layout(
    gateway: DriveGateway,
    root_folder_id: str,
    *,
    class_names: Iterable[str] | None = None,
    include_records: bool = True,
    include_exports: bool = True,
) -> dict[str, str]:
    """Create the archive root's standard folders and return their ids.

    Detection class folders mirror the local plural names.  ``class_names``
    follows the configured detector classes (``truck`` -> ``trucks``); ``None``
    creates the built-in taxonomy folders.  Custom classes keep their safe
    canonical name.  ``records`` and ``exports`` are reserved so an operator can
    find future artefacts in one predictable tree.
    """
    if not root_folder_id.strip():
        raise ValueError("root_folder_id must not be blank")
    folders: dict[str, str] = {
        DETECTIONS_FOLDER: gateway.ensure_folder(DETECTIONS_FOLDER, root_folder_id)
    }
    for class_name in detection_folder_names(class_names):
        folders[class_name] = gateway.ensure_folder(
            class_name,
            folders[DETECTIONS_FOLDER],
        )
    if include_records:
        folders[RECORDS_FOLDER] = gateway.ensure_folder(RECORDS_FOLDER, root_folder_id)
    if include_exports:
        folders[EXPORTS_FOLDER] = gateway.ensure_folder(EXPORTS_FOLDER, root_folder_id)
    return folders


class ArchiveService:
    """Upload one evidence row, verify it, then remove the local file."""

    def __init__(
        self,
        outbox: ArchiveOutbox,
        evidence: EvidenceRepository,
        paths: PathManager,
        gateway: DriveGateway,
        *,
        root_folder_id: str,
        expected_account_email: str = "datastorage846@gmail.com",
        delete_local: bool = False,
        max_attempts: int = 12,
        backoff_base_s: float = 15.0,
        backoff_max_s: float = 3600.0,
        delete_file: Callable[[Path], None] | None = None,
    ) -> None:
        if not root_folder_id.strip():
            raise ValueError("root_folder_id must not be blank")
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if backoff_base_s <= 0:
            raise ValueError("backoff_base_s must be > 0")
        if backoff_max_s < backoff_base_s:
            raise ValueError("backoff_max_s must be >= backoff_base_s")
        self.outbox = outbox
        self.evidence = evidence
        self.paths = paths
        self.gateway = gateway
        self.root_folder_id = root_folder_id
        self.expected_account_email = expected_account_email
        self.delete_local = delete_local
        self.max_attempts = max_attempts
        self.backoff_base_s = backoff_base_s
        self.backoff_max_s = backoff_max_s
        self._delete_file = delete_file or _unlink
        self._folder_lock = threading.Lock()
        self._folders: dict[tuple[str, ...], str] = {}
        self._stats_lock = threading.Lock()
        self._uploaded = 0
        self._verified = 0
        self._deleted = 0
        self._failed = 0
        self._retried = 0
        self._last_error: str | None = None
        self._account_email: str | None = None

    # -- authentication and layout -------------------------------------
    def preflight(self) -> str:
        """Check the authorized account and archive root before claiming rows."""
        email = self.gateway.account_email()
        expected = self.expected_account_email.strip().lower()
        if expected and email.strip().lower() != expected:
            raise DriveAuthError(
                "authorized Drive account does not match STORAGE_DRIVE_ACCOUNT_EMAIL"
            )
        root = self.gateway.get_file(self.root_folder_id)
        if root is None:
            raise DriveNotFound(
                "configured Drive archive root folder no longer exists; "
                "run 'ingrav-drive init' and update STORAGE_DRIVE_ROOT_FOLDER_ID"
            )
        if root.mime_type != _FOLDER_MIME:
            raise DriveError(
                "configured Drive archive root id is not a folder",
                retryable=False,
            )
        self._account_email = email
        return email

    def ensure_standard_folders(
        self, *, class_names: Iterable[str] | None = None
    ) -> dict[str, str]:
        """Create every standard archive folder under the configured root."""
        return ensure_archive_layout(
            self.gateway,
            self.root_folder_id,
            class_names=class_names,
        )

    def _folder_id(self, parts: Iterable[str]) -> str:
        """Find or create a folder path below the archive root, with a small cache."""
        key = tuple(parts)
        if not key:
            return self.root_folder_id
        with self._folder_lock:
            cached = self._folders.get(key)
        if cached is not None:
            return cached
        parent_id = self.root_folder_id
        for index, name in enumerate(key):
            partial = key[: index + 1]
            with self._folder_lock:
                cached = self._folders.get(partial)
            if cached is not None:
                parent_id = cached
                continue
            parent_id = self.gateway.ensure_folder(name, parent_id)
            with self._folder_lock:
                if len(self._folders) >= _FOLDER_CACHE_LIMIT:
                    self._folders.clear()
                self._folders[partial] = parent_id
        return parent_id

    # -- per-file workflow ---------------------------------------------
    def process(self, record: ArchiveRecord, *, now: datetime | None = None) -> ArchiveOutcome:
        """Archive one claimed row; expected failures are recorded, not raised."""
        when = now or utc_now()
        evidence = self.evidence.get(record.evidence_id)
        if evidence is None:
            return self._fail(record.evidence_id, "evidence row is missing", now=when)
        if evidence.status is not EvidenceStatus.STORED:
            return self._fail(
                record.evidence_id,
                f"evidence status is {evidence.status.value}, not stored",
                now=when,
            )
        try:
            local_path = self.paths.resolve(evidence.rel_path)
        except PathError:
            return self._fail(
                record.evidence_id,
                "stored evidence path is unsafe",
                now=when,
            )

        checksums: FileChecksums | None = None
        local_exists = local_path.is_file()
        if local_exists:
            try:
                checksums = file_checksums(local_path)
            except OSError as exc:
                return self._retry(
                    record,
                    f"cannot read local evidence: {type(exc).__name__}: {exc}",
                    now=when,
                )
            mismatch = self._local_mismatch(evidence, checksums)
            if mismatch is not None:
                return self._fail(record.evidence_id, mismatch, now=when)

        try:
            parent_id = self._folder_id(evidence_folder_parts(evidence))
        except DriveAuthError as exc:
            return self._auth_failure(record, exc, now=when)
        except DriveError as exc:
            return self._drive_failure(record, exc, now=when)

        name = evidence_remote_name(evidence)
        try:
            remote = self._find_remote(record)
        except DriveAuthError as exc:
            return self._auth_failure(record, exc, now=when)
        except DriveNotFound:
            remote = None
        except DriveError as exc:
            return self._drive_failure(record, exc, now=when)

        if remote is not None:
            reason = verify_existing_remote(
                remote,
                evidence_id=evidence.evidence_id,
                sha256=evidence.sha256 or (checksums.sha256 if checksums else None),
                size=evidence.size
                if evidence.size is not None
                else (checksums.size if checksums else None),
                md5=record.remote_md5 or (checksums.md5 if checksums else None),
                parent_id=parent_id,
                name=name,
            )
            if reason is not None:
                return self._fail(
                    record.evidence_id,
                    f"existing Drive file failed verification: {reason}",
                    now=when,
                )
            return self._mark_verified_and_clean(
                evidence,
                local_path,
                remote,
                parent_id=parent_id,
                name=name,
                now=when,
            )
        if not local_exists or checksums is None:
            return self._fail(
                record.evidence_id,
                "local evidence file is missing and no Drive copy exists",
                now=when,
            )

        file_id = record.drive_file_id
        if not file_id:
            try:
                file_id = self.gateway.new_file_id()
            except DriveAuthError as exc:
                return self._auth_failure(record, exc, now=when)
            except DriveError as exc:
                return self._drive_failure(record, exc, now=when)
            self.outbox.reserve_drive_id(evidence.evidence_id, file_id, now=when)

        properties = _app_properties(evidence, checksums)
        try:
            uploaded = self.gateway.upload(
                local_path,
                file_id=file_id,
                parent_id=parent_id,
                name=name,
                mime_type=mime_type_for(name),
                app_properties=properties,
            )
        except DriveConflict:
            try:
                existing = self.gateway.get_file(file_id)
            except DriveError as exc:
                return self._drive_failure(record, exc, now=when)
            if existing is None:
                return self._retry(
                    record,
                    "Drive rejected the reserved file id and no file was found",
                    now=when,
                )
            uploaded = existing
        except DriveAuthError as exc:
            return self._auth_failure(record, exc, now=when)
        except DriveError as exc:
            return self._drive_failure(record, exc, now=when)

        reason = verify_uploaded_file(
            uploaded,
            evidence_id=evidence.evidence_id,
            sha256=checksums.sha256,
            md5=checksums.md5,
            size=checksums.size,
            parent_id=parent_id,
            name=name,
        )
        if reason is not None:
            return self._fail(
                record.evidence_id,
                f"uploaded Drive copy failed verification: {reason}",
                now=when,
            )
        with self._stats_lock:
            self._uploaded += 1
        return self._mark_verified_and_clean(
            evidence,
            local_path,
            uploaded,
            parent_id=parent_id,
            name=name,
            now=when,
        )

    def cleanup_verified(self, *, limit: int = 100, now: datetime | None = None) -> int:
        """Delete local files whose remote copies are already verified."""
        if not self.delete_local:
            return 0
        if limit < 1:
            raise ValueError("limit must be >= 1")
        when = now or utc_now()
        deleted = 0
        for record in self.outbox.list_by_state(ArchiveStatus.VERIFIED, limit=limit):
            evidence = self.evidence.get(record.evidence_id)
            if evidence is None:
                continue
            if self.cleanup_local(evidence, record, now=when):
                deleted += 1
        return deleted

    def cleanup_local(
        self,
        evidence: EvidenceFile,
        record: ArchiveRecord,
        *,
        now: datetime | None = None,
    ) -> bool:
        """Remove one local file only when its outbox row is verified."""
        if not self.delete_local:
            return False
        if not record.verified:
            return False
        try:
            path = self.paths.resolve(evidence.rel_path)
        except PathError:
            LOGGER.error(
                "archive cleanup skipped: evidence id=%s has an unsafe path",
                evidence.evidence_id,
            )
            return False
        try:
            if path.exists():
                self._delete_file(path)
        except OSError as exc:
            self._set_error(f"local deletion failed: {type(exc).__name__}: {exc}")
            LOGGER.warning(
                "archive local deletion failed: evidence=%s error=%s",
                evidence.evidence_id,
                exc,
            )
            return False
        self.outbox.mark_local_deleted(evidence.evidence_id, now=now)
        with self._stats_lock:
            self._deleted += 1
        return True

    # -- helpers -------------------------------------------------------
    def health(self) -> dict[str, object]:
        """Small counters for the engine health payload."""
        with self._stats_lock:
            return {
                "account": self._account_email,
                "delete_local": self.delete_local,
                "uploaded": self._uploaded,
                "verified": self._verified,
                "deleted": self._deleted,
                "failed": self._failed,
                "retried": self._retried,
                "last_error": self._last_error,
                "scope": DRIVE_FILE_SCOPE,
            }

    @staticmethod
    def _local_mismatch(evidence: EvidenceFile, checksums: FileChecksums) -> str | None:
        if evidence.sha256 is not None and checksums.sha256 != evidence.sha256:
            return "local file SHA-256 does not match SQLite; refusing to archive"
        if evidence.size is not None and checksums.size != evidence.size:
            return (
                f"local file size {checksums.size} does not match SQLite size "
                f"{evidence.size}; refusing to archive"
            )
        return None

    def _find_remote(self, record: ArchiveRecord) -> RemoteFile | None:
        if record.drive_file_id:
            remote = self.gateway.get_file(record.drive_file_id)
            if remote is not None:
                return remote
        if record.attempts > 1:
            # A previous attempt may have uploaded before SQLite recorded the
            # id.  The stable evidence property makes the retry idempotent.
            return self.gateway.find_by_evidence_id(record.evidence_id)
        return None

    def _mark_verified_and_clean(
        self,
        evidence: EvidenceFile,
        local_path: Path,
        remote: RemoteFile,
        *,
        parent_id: str,
        name: str,
        now: datetime,
    ) -> ArchiveOutcome:
        if remote.size is None or remote.md5 is None:
            return self._fail(
                evidence.evidence_id,
                "Drive returned no size/MD5 metadata for verification",
                now=now,
            )
        record = self.outbox.mark_verified(
            evidence.evidence_id,
            drive_file_id=remote.file_id,
            drive_parent_id=parent_id,
            drive_name=name,
            remote_size=remote.size,
            remote_md5=remote.md5,
            now=now,
        )
        with self._stats_lock:
            self._verified += 1
        deleted = self.cleanup_local(evidence, record, now=now)
        return ArchiveOutcome(
            evidence_id=evidence.evidence_id,
            status=ArchiveStatus.LOCAL_DELETED if deleted else record.status,
            uploaded=True,
            local_deleted=deleted,
        )

    def _fail(self, evidence_id: str, error: str, *, now: datetime) -> ArchiveOutcome:
        self.outbox.mark_failed(evidence_id, error=error, now=now)
        self._set_error(error)
        with self._stats_lock:
            self._failed += 1
        return ArchiveOutcome(
            evidence_id=evidence_id,
            status=ArchiveStatus.FAILED,
            error=error,
        )

    def _retry(
        self,
        record: ArchiveRecord,
        error: str,
        *,
        now: datetime,
        release_attempt: bool = False,
    ) -> ArchiveOutcome:
        if release_attempt:
            updated = self.outbox.release(
                record.evidence_id,
                error=error,
                next_attempt_at=now,
                now=now,
            )
        else:
            updated = self.outbox.mark_retry(
                record.evidence_id,
                error=error,
                next_attempt_at=now + self._retry_delay(record.attempts),
                now=now,
            )
        self._set_error(error)
        with self._stats_lock:
            self._retried += 1
        return ArchiveOutcome(
            evidence_id=record.evidence_id,
            status=updated.status,
            error=error,
            retryable=True,
        )

    def _drive_failure(
        self,
        record: ArchiveRecord,
        exc: DriveError,
        *,
        now: datetime,
    ) -> ArchiveOutcome:
        if exc.retryable:
            return self._retry(record, str(exc), now=now)
        return self._fail(record.evidence_id, str(exc), now=now)

    def _auth_failure(
        self,
        record: ArchiveRecord,
        exc: DriveAuthError,
        *,
        now: datetime,
    ) -> ArchiveOutcome:
        outcome = self._retry(
            record,
            str(exc),
            now=now,
            release_attempt=True,
        )
        return ArchiveOutcome(
            evidence_id=outcome.evidence_id,
            status=outcome.status,
            error=outcome.error,
            retryable=True,
            auth_error=True,
        )

    def _retry_delay(self, attempts: int) -> timedelta:
        exponent = max(0, min(int(attempts) - 1, 20))
        seconds = min(self.backoff_base_s * (2**exponent), self.backoff_max_s)
        return timedelta(seconds=seconds)

    def _set_error(self, error: str) -> None:
        with self._stats_lock:
            self._last_error = error[:500]


def _app_properties(evidence: EvidenceFile, checksums: FileChecksums) -> dict[str, str]:
    """Stable metadata that proves which SQLite row produced a remote file."""
    properties = {
        "ingrav_evidence_id": evidence.evidence_id,
        "ingrav_sha256": checksums.sha256,
    }
    if evidence.camera_id:
        properties["ingrav_camera_id"] = evidence.camera_id
    if evidence.class_name:
        properties["ingrav_class"] = evidence.class_name
    if evidence.record_id:
        properties["ingrav_record_id"] = evidence.record_id
    if evidence.captured_at is not None:
        properties["ingrav_captured_at"] = evidence.captured_at.isoformat(
            timespec="milliseconds"
        ).replace("+00:00", "Z")
    return properties


__all__ = [
    "ARCHIVE_ROOT_NAME",
    "ArchiveOutcome",
    "ArchiveService",
    "ensure_archive_layout",
]
