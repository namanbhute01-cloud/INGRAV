"""Google Drive adapter error mapping without importing the optional SDK."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from ingrav.foundation.storage.archive.drive import (
    DriveAuthError,
    DriveConflict,
    DriveError,
    DriveNotFound,
    RemoteFile,
    _as_remote,
    _escape_query,
    _raise_http,
    mime_type_for,
)


class HttpError(Exception):
    """Minimal stand-in for ``googleapiclient.errors.HttpError``."""

    def __init__(self, status: int, reason: str) -> None:
        super().__init__(f"HTTP {status}: {reason}")
        self.resp = SimpleNamespace(status=status)
        self.content = json.dumps({"error": {"errors": [{"reason": reason}]}}).encode("utf-8")


@pytest.mark.parametrize(
    ("status", "reason", "expected"),
    [
        (404, "notFound", DriveNotFound),
        (409, "duplicate", DriveConflict),
        (401, "authError", DriveAuthError),
        (403, "insufficientFilePermissions", DriveAuthError),
        (403, "appNotAuthorizedToFile", DriveAuthError),
        (403, "storageQuotaExceeded", DriveError),
        (403, "userRateLimitExceeded", DriveError),
        (429, "rateLimitExceeded", DriveError),
        (500, "backendError", DriveError),
        (503, "unavailable", DriveError),
        (400, "badRequest", DriveError),
    ],
)
def test_http_errors_are_classified(status: int, reason: str, expected: type[Exception]) -> None:
    with pytest.raises(expected) as info:
        _raise_http(HttpError(status, reason), "test")
    if expected is DriveError:
        retryable = reason in {
            "userRateLimitExceeded",
            "rateLimitExceeded",
            "backendError",
            "unavailable",
        }
        assert isinstance(info.value, DriveError)
        assert info.value.retryable is retryable


def test_non_json_error_content_does_not_crash() -> None:
    error = HttpError(500, "ignored")
    error.content = b"<html>not json</html>"
    with pytest.raises(DriveError) as info:
        _raise_http(error, "upload")
    assert info.value.retryable is True


def test_remote_file_exposes_the_stable_properties() -> None:
    remote = _as_remote(
        {
            "id": "drive-1",
            "name": "crop.jpg",
            "parents": ["folder-1"],
            "size": "123",
            "md5Checksum": "a" * 32,
            "mimeType": "image/jpeg",
            "appProperties": {
                "ingrav_evidence_id": "EV-1",
                "ingrav_sha256": "b" * 64,
            },
        }
    )
    assert remote == RemoteFile(
        file_id="drive-1",
        name="crop.jpg",
        parents=("folder-1",),
        size=123,
        md5="a" * 32,
        mime_type="image/jpeg",
        app_properties={
            "ingrav_evidence_id": "EV-1",
            "ingrav_sha256": "b" * 64,
        },
    )
    assert remote.evidence_id == "EV-1"
    assert remote.sha256 == "b" * 64


def test_drive_query_values_are_escaped() -> None:
    assert _escape_query("it's a \\ folder") == "it\\'s a \\\\ folder"


def test_mime_types_cover_evidence_formats() -> None:
    assert mime_type_for("crop.jpg") == "image/jpeg"
    assert mime_type_for("crop.jpeg") == "image/jpeg"
    assert mime_type_for("crop.png") == "image/png"
    assert mime_type_for("crop.unknown") == "application/octet-stream"
