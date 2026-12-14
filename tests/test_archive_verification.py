"""Remote-copy verification: only a proven copy may trigger local deletion."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

from ingrav.foundation.storage.archive import (
    FileChecksums,
    RemoteFile,
    file_checksums,
    verify_existing_remote,
    verify_uploaded_file,
)

DATA = b"ingrav-evidence-bytes" * 100
SHA = hashlib.sha256(DATA).hexdigest()
MD5 = hashlib.md5(DATA).hexdigest()
EVIDENCE_ID = "EV-0000000000000001"
NAME = "2026-12-14_18-00-00_CAM_01_track_0001_EV-1.jpg"
PARENT = "folder-trucks"


def _remote(**changes: object) -> RemoteFile:
    remote = RemoteFile(
        file_id="drive-1",
        name=NAME,
        parents=(PARENT,),
        size=len(DATA),
        md5=MD5,
        mime_type="image/jpeg",
        app_properties={
            "ingrav_evidence_id": EVIDENCE_ID,
            "ingrav_sha256": SHA,
        },
    )
    return replace(remote, **changes)  # type: ignore[arg-type]


def _verify(remote: RemoteFile) -> str | None:
    return verify_uploaded_file(
        remote,
        evidence_id=EVIDENCE_ID,
        sha256=SHA,
        md5=MD5,
        size=len(DATA),
        parent_id=PARENT,
        name=NAME,
    )


def test_file_checksums_hash_once_and_match_known_values(tmp_path: Path) -> None:
    path = tmp_path / "crop.jpg"
    path.write_bytes(DATA)

    checksums = file_checksums(path)

    assert checksums == FileChecksums(sha256=SHA, md5=MD5, size=len(DATA))


def test_matching_remote_metadata_is_verified() -> None:
    assert _verify(_remote()) is None


def test_every_tampered_remote_field_is_rejected() -> None:
    assert "trash" in str(_verify(_remote(trashed=True)))
    assert "evidence id" in str(
        _verify(
            _remote(
                app_properties={
                    "ingrav_evidence_id": "EV-other",
                    "ingrav_sha256": SHA,
                }
            )
        )
    )
    assert "filename" in str(_verify(_remote(name="other.jpg")))
    assert "folder" in str(_verify(_remote(parents=("folder-cars",))))
    assert "size" in str(_verify(_remote(size=len(DATA) + 1)))
    assert "MD5" in str(_verify(_remote(md5=None)))
    assert "MD5" in str(_verify(_remote(md5="0" * 32)))
    assert "SHA-256" in str(
        _verify(
            _remote(
                app_properties={
                    "ingrav_evidence_id": EVIDENCE_ID,
                    "ingrav_sha256": "0" * 64,
                }
            )
        )
    )


def test_existing_remote_check_accepts_recorded_values_only() -> None:
    assert (
        verify_existing_remote(
            _remote(),
            evidence_id=EVIDENCE_ID,
            sha256=SHA,
            size=len(DATA),
            md5=MD5,
            parent_id=PARENT,
            name=NAME,
        )
        is None
    )
    assert (
        verify_existing_remote(
            _remote(),
            evidence_id=EVIDENCE_ID,
            sha256=None,
            size=None,
            md5=None,
            parent_id=None,
            name=None,
        )
        is None
    )


def test_existing_remote_check_detects_replacement() -> None:
    assert "evidence id" in str(
        verify_existing_remote(
            _remote(app_properties={"ingrav_sha256": SHA}),
            evidence_id=EVIDENCE_ID,
            sha256=SHA,
            size=len(DATA),
            md5=MD5,
            parent_id=PARENT,
            name=NAME,
        )
    )
    assert "size" in str(
        verify_existing_remote(
            _remote(size=1),
            evidence_id=EVIDENCE_ID,
            sha256=SHA,
            size=len(DATA),
            md5=MD5,
            parent_id=PARENT,
            name=NAME,
        )
    )
    assert "MD5" in str(
        verify_existing_remote(
            _remote(md5="f" * 32),
            evidence_id=EVIDENCE_ID,
            sha256=SHA,
            size=len(DATA),
            md5=MD5,
            parent_id=PARENT,
            name=NAME,
        )
    )
