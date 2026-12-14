"""Permanent evidence archive: Drive layout, durable outbox and uploader."""

from __future__ import annotations

from ingrav.foundation.storage.archive.drive import (
    DRIVE_FILE_SCOPE,
    DRIVE_SCOPES,
    DriveAuthError,
    DriveConflict,
    DriveError,
    DriveGateway,
    DriveNotFound,
    GoogleDriveGateway,
    RemoteFile,
    authorize_google_drive,
    mime_type_for,
)
from ingrav.foundation.storage.archive.layout import (
    ARCHIVE_ROOT_NAME,
    DETECTION_CLASS_FOLDERS,
    DETECTIONS_FOLDER,
    EXPORTS_FOLDER,
    RECORDS_FOLDER,
    evidence_folder_parts,
    evidence_remote_name,
    evidence_remote_path,
)
from ingrav.foundation.storage.archive.outbox import ArchiveOutbox
from ingrav.foundation.storage.archive.service import (
    ArchiveOutcome,
    ArchiveService,
    ensure_archive_layout,
)
from ingrav.foundation.storage.archive.verification import (
    FileChecksums,
    file_checksums,
    verify_existing_remote,
    verify_uploaded_file,
)

__all__ = [
    "ARCHIVE_ROOT_NAME",
    "DETECTIONS_FOLDER",
    "DETECTION_CLASS_FOLDERS",
    "DRIVE_FILE_SCOPE",
    "DRIVE_SCOPES",
    "EXPORTS_FOLDER",
    "RECORDS_FOLDER",
    "ArchiveOutbox",
    "ArchiveOutcome",
    "ArchiveService",
    "DriveAuthError",
    "DriveConflict",
    "DriveError",
    "DriveGateway",
    "DriveNotFound",
    "FileChecksums",
    "GoogleDriveGateway",
    "RemoteFile",
    "authorize_google_drive",
    "ensure_archive_layout",
    "evidence_folder_parts",
    "evidence_remote_name",
    "evidence_remote_path",
    "file_checksums",
    "mime_type_for",
    "verify_existing_remote",
    "verify_uploaded_file",
]
