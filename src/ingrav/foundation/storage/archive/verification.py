"""Checksum and remote-metadata verification for archived evidence."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from ingrav.foundation.storage.archive.drive import RemoteFile


@dataclass(frozen=True, slots=True)
class FileChecksums:
    """Local byte facts compared with the uploaded Drive metadata."""

    sha256: str
    md5: str
    size: int


def file_checksums(path: str | Path) -> FileChecksums:
    """Hash one file once for both algorithms while streaming it."""
    sha = hashlib.sha256()
    md5 = hashlib.md5()
    size = 0
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(chunk)
            md5.update(chunk)
            size += len(chunk)
    return FileChecksums(sha256=sha.hexdigest(), md5=md5.hexdigest(), size=size)


def verify_uploaded_file(
    remote: RemoteFile,
    *,
    evidence_id: str,
    sha256: str,
    md5: str,
    size: int,
    parent_id: str,
    name: str,
) -> str | None:
    """Return a reason when *remote* is not the verified copy, else ``None``.

    Local deletion is allowed only after this returns ``None``.  Drive's
    ``md5Checksum`` proves the bytes; the stable evidence id and SHA-256 in
    ``appProperties`` prove which local record produced the file.
    """
    if remote.trashed:
        return "remote file is in the Drive trash"
    if remote.evidence_id != evidence_id:
        return "remote evidence id does not match"
    if remote.name != name:
        return "remote filename does not match"
    if parent_id not in remote.parents:
        return "remote file is not in the expected class folder"
    if remote.size != size:
        return f"remote size {remote.size!r} does not match local size {size}"
    if remote.md5 is None:
        return "Drive returned no MD5 checksum"
    if remote.md5.lower() != md5.lower():
        return "remote MD5 checksum does not match the local file"
    if remote.sha256 != sha256:
        return "remote evidence SHA-256 property does not match"
    return None


def verify_existing_remote(
    remote: RemoteFile,
    *,
    evidence_id: str,
    sha256: str | None,
    size: int | None,
    md5: str | None,
    parent_id: str | None,
    name: str | None,
) -> str | None:
    """Verify a remote copy when the local file is already gone.

    The expected values come from SQLite and the last verified upload, not from
    the remote file itself, so a corrupted or replaced file is detected.
    """
    if remote.trashed:
        return "remote file is in the Drive trash"
    if remote.evidence_id != evidence_id:
        return "remote evidence id does not match"
    if name is not None and remote.name != name:
        return "remote filename does not match"
    if parent_id is not None and parent_id not in remote.parents:
        return "remote file is not in the expected folder"
    if size is not None and remote.size != size:
        return f"remote size {remote.size!r} does not match recorded size {size}"
    if md5 is not None and (remote.md5 is None or remote.md5.lower() != md5.lower()):
        return "remote MD5 checksum does not match the recorded checksum"
    if sha256 is not None and remote.sha256 != sha256:
        return "remote evidence SHA-256 property does not match"
    return None


__all__ = [
    "FileChecksums",
    "file_checksums",
    "verify_existing_remote",
    "verify_uploaded_file",
]
