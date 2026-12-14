"""Small in-memory Drive gateway and evidence helpers for archive tests."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np

from ingrav.contracts.records import EvidenceFile
from ingrav.foundation.storage.archive.drive import RemoteFile
from ingrav.foundation.storage.database.records import RecordStore
from ingrav.foundation.storage.evidence import EvidenceRepository, EvidenceWriter, PathManager

FOLDER_MIME = "application/vnd.google-apps.folder"
DRIVE_ACCOUNT = "datastorage846@gmail.com"


class FakeDriveGateway:
    """Deterministic Drive double with a visible folder/file tree."""

    def __init__(
        self,
        *,
        account: str = DRIVE_ACCOUNT,
        account_error: Exception | None = None,
    ) -> None:
        self.account = account
        self.account_error = account_error
        self.folders: dict[tuple[str, str | None], str] = {}
        self.files: dict[str, RemoteFile] = {}
        self.uploads: list[dict[str, object]] = []
        self.trashed: list[str] = []
        self.upload_error: Exception | None = None
        self.on_upload: Callable[[Path], None] | None = None
        self._file_seq = 0
        self._folder_seq = 0

    def account_email(self) -> str:
        if self.account_error is not None:
            raise self.account_error
        return self.account

    def new_file_id(self) -> str:
        self._file_seq += 1
        return f"drive-file-{self._file_seq:04d}"

    def ensure_folder(self, name: str, parent_id: str | None) -> str:
        key = (name, parent_id)
        existing = self.folders.get(key)
        if existing is not None:
            return existing
        self._folder_seq += 1
        folder_id = f"drive-folder-{self._folder_seq:04d}"
        self.folders[key] = folder_id
        return folder_id

    def folder_path(self, folder_id: str) -> tuple[str, ...]:
        """Return names from the archive root down to *folder_id*."""
        names: list[str] = []
        current: str | None = folder_id
        seen: set[str] = set()
        while current is not None and current not in seen:
            seen.add(current)
            for (name, parent), candidate in self.folders.items():
                if candidate == current:
                    names.append(name)
                    current = parent
                    break
            else:
                break
        return tuple(reversed(names))

    def get_file(self, file_id: str) -> RemoteFile | None:
        remote = self.files.get(file_id)
        if remote is not None:
            return None if remote.trashed else remote
        for (name, parent), candidate in self.folders.items():
            if candidate == file_id:
                return RemoteFile(
                    file_id=candidate,
                    name=name,
                    parents=(parent,) if parent is not None else (),
                    mime_type=FOLDER_MIME,
                )
        return None

    def find_by_evidence_id(self, evidence_id: str) -> RemoteFile | None:
        for remote in self.files.values():
            if remote.evidence_id == evidence_id and not remote.trashed:
                return remote
        return None

    def upload(
        self,
        path: Path,
        *,
        file_id: str,
        parent_id: str,
        name: str,
        mime_type: str,
        app_properties: Mapping[str, str],
    ) -> RemoteFile:
        if self.upload_error is not None:
            raise self.upload_error
        if self.on_upload is not None:
            self.on_upload(path)
        data = path.read_bytes()
        properties = {str(key): str(value) for key, value in app_properties.items()}
        properties.setdefault("ingrav_evidence_id", file_id)
        remote = RemoteFile(
            file_id=file_id,
            name=name,
            parents=(parent_id,),
            size=len(data),
            md5=hashlib.md5(data).hexdigest(),
            mime_type=mime_type,
            app_properties=properties,
        )
        self.files[file_id] = remote
        self.uploads.append(
            {
                "file_id": file_id,
                "parent_id": parent_id,
                "name": name,
                "mime_type": mime_type,
                "properties": properties,
                "size": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "local_existed": path.is_file(),
            }
        )
        return remote

    def trash(self, file_id: str) -> None:
        remote = self.files.get(file_id)
        if remote is not None:
            self.files[file_id] = replace(remote, trashed=True)
        self.trashed.append(file_id)

    def put_remote(
        self,
        *,
        evidence_id: str,
        parent_id: str,
        name: str,
        data: bytes,
        sha256: str | None = None,
        file_id: str | None = None,
        trashed: bool = False,
        size: int | None = None,
    ) -> RemoteFile:
        """Insert a remote file as if an earlier attempt uploaded it."""
        identifier = file_id or self.new_file_id()
        remote = RemoteFile(
            file_id=identifier,
            name=name,
            parents=(parent_id,),
            size=len(data) if size is None else size,
            md5=hashlib.md5(data).hexdigest(),
            mime_type="image/jpeg",
            trashed=trashed,
            app_properties={
                "ingrav_evidence_id": evidence_id,
                "ingrav_sha256": sha256 or hashlib.sha256(data).hexdigest(),
            },
        )
        self.files[identifier] = remote
        return remote


def capture_detection(
    store: RecordStore,
    evidence_root: Path,
    *,
    class_name: str = "truck",
    camera_id: str = "CAM_01",
    track_id: int | None = 3,
) -> EvidenceFile:
    """Write one real JPEG detection crop through the staged writer."""
    writer = EvidenceWriter(
        EvidenceRepository(store),
        PathManager(evidence_root),
        jpeg_quality=80,
    )
    evidence = writer.capture_detection(
        camera_id=camera_id,
        class_name=class_name,
        image_bgr=np.zeros((12, 20, 3), dtype=np.uint8),
        track_id=track_id,
    )
    assert evidence.status.value == "stored"
    return evidence
