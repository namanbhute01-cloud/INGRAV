"""Google Drive adapter for the permanent evidence archive.

The adapter is intentionally small and lazy: the optional Google libraries are
imported only when a real Drive client or OAuth flow is requested, so the
normal test suite and a Drive-disabled deployment need no Google packages.
Credentials and tokens are files outside Git; this module never logs their
contents.
"""

from __future__ import annotations

import contextlib
import json
import mimetypes
import os
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NoReturn, Protocol

DRIVE_FILE_SCOPE = "https://www.googleapis.com/auth/drive.file"
DRIVE_SCOPES: tuple[str, ...] = (DRIVE_FILE_SCOPE,)
_FOLDER_MIME = "application/vnd.google-apps.folder"
_FILE_FIELDS = "id,name,size,md5Checksum,parents,appProperties,trashed,mimeType"
_FOLDER_FIELDS = "id,name,parents,appProperties,trashed,mimeType"
_EVIDENCE_PROPERTY = "ingrav_evidence_id"
_FOLDER_PROPERTY = "ingrav_archive_folder"


class DriveError(RuntimeError):
    """A Drive operation failed; ``retryable`` says whether to try later."""

    def __init__(self, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable


class DriveAuthError(DriveError):
    """Credentials are missing, expired or belong to the wrong account."""

    def __init__(self, message: str) -> None:
        super().__init__(message, retryable=False)


class DriveNotFound(DriveError):
    """A requested remote file or folder does not exist."""

    def __init__(self, message: str) -> None:
        super().__init__(message, retryable=False)


class DriveConflict(DriveError):
    """A pre-generated file id already exists remotely."""

    def __init__(self, message: str) -> None:
        super().__init__(message, retryable=True)


@dataclass(frozen=True, slots=True)
class RemoteFile:
    """The Drive metadata INGRAV verifies before deleting a local file."""

    file_id: str
    name: str
    parents: tuple[str, ...] = ()
    size: int | None = None
    md5: str | None = None
    mime_type: str | None = None
    trashed: bool = False
    app_properties: Mapping[str, str] = field(default_factory=dict)

    @property
    def sha256(self) -> str | None:
        """The uploader's SHA-256 property, not a value Drive computes."""
        return self.app_properties.get("ingrav_sha256") or None

    @property
    def evidence_id(self) -> str | None:
        return self.app_properties.get(_EVIDENCE_PROPERTY) or None


class DriveGateway(Protocol):
    """The narrow Drive surface the archive service needs."""

    def account_email(self) -> str:
        """Return the authorized account email."""

    def new_file_id(self) -> str:
        """Generate an id before upload so a retry cannot create a duplicate."""

    def ensure_folder(self, name: str, parent_id: str | None) -> str:
        """Find or create a folder and return its id."""

    def get_file(self, file_id: str) -> RemoteFile | None:
        """Return file metadata, or ``None`` when the id is absent."""

    def find_by_evidence_id(self, evidence_id: str) -> RemoteFile | None:
        """Find a file carrying the stable evidence id in ``appProperties``."""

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
        """Upload one file with a pre-generated id and return its metadata."""

    def trash(self, file_id: str) -> None:
        """Move one file to the Drive trash (used only by the self-test)."""


def mime_type_for(path: str | Path) -> str:
    """Return the upload MIME type for an evidence file."""
    guessed, _encoding = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def _as_remote(data: Mapping[str, Any]) -> RemoteFile:
    size = data.get("size")
    parents = data.get("parents") or ()
    properties = data.get("appProperties") or {}
    return RemoteFile(
        file_id=str(data["id"]),
        name=str(data.get("name") or ""),
        parents=tuple(str(value) for value in parents),
        size=int(size) if size is not None else None,
        md5=str(data["md5Checksum"]) if data.get("md5Checksum") else None,
        mime_type=str(data["mimeType"]) if data.get("mimeType") else None,
        trashed=bool(data.get("trashed", False)),
        app_properties={str(key): str(value) for key, value in properties.items()},
    )


def _escape_query(value: str) -> str:
    return value.replace("\\", "\\\\").replace("'", "\\'")


def _http_reason(exc: Any) -> str:
    content = getattr(exc, "content", b"")
    try:
        payload = json.loads(content.decode("utf-8"))
        error = payload.get("error", {})
        errors = error.get("errors") or ()
        if errors:
            return str(errors[0].get("reason") or error.get("status") or "")
        return str(error.get("status") or "")
    except (AttributeError, TypeError, ValueError, UnicodeDecodeError):
        return ""


def _raise_http(exc: Any, action: str) -> NoReturn:
    status = int(getattr(getattr(exc, "resp", None), "status", 0) or 0)
    reason = _http_reason(exc)
    detail = f"Drive {action} failed: HTTP {status}" + (f" ({reason})" if reason else "")
    if status == 404:
        raise DriveNotFound(detail) from exc
    if status == 409:
        raise DriveConflict(detail) from exc
    if status == 401:
        raise DriveAuthError(detail) from exc
    retryable_reason = any(
        marker in reason.lower()
        for marker in ("ratelimit", "rate_limit", "backenderror", "timeout", "unavailable")
    )
    if status == 403:
        auth_reason = any(
            marker in reason.lower()
            for marker in (
                "insufficientfilepermissions",
                "appnotauthorizedtofile",
                "domainpolicy",
                "forbidden",
            )
        )
        if auth_reason:
            raise DriveAuthError(detail) from exc
        if retryable_reason:
            raise DriveError(detail, retryable=True) from exc
        # A quota or policy refusal is permanent; it must not pause the whole
        # queue as if OAuth were broken.
        raise DriveError(detail, retryable=False) from exc
    if status in {408, 429} or 500 <= status < 600 or retryable_reason:
        raise DriveError(detail, retryable=True) from exc
    raise DriveError(detail, retryable=False) from exc


def _write_authorized_user(credentials: Any, token_file: Path) -> None:
    """Atomically persist an OAuth token with owner-only permissions."""
    token_file = token_file.expanduser()
    token_file.parent.mkdir(parents=True, exist_ok=True)
    partial = token_file.with_name(token_file.name + ".partial")
    partial.write_text(str(credentials.to_json()), encoding="utf-8")
    os.chmod(partial, 0o600)
    os.replace(partial, token_file)
    with contextlib.suppress(OSError):
        os.chmod(token_file, 0o600)


class GoogleDriveGateway:
    """Official Google Drive v3 client behind the archive gateway protocol."""

    def __init__(
        self,
        credentials_file: str | Path,
        token_file: str | Path,
        *,
        timeout_s: float = 60.0,
    ) -> None:
        if timeout_s <= 0:
            raise ValueError("timeout_s must be > 0")
        self.credentials_file = Path(credentials_file).expanduser()
        self.token_file = Path(token_file).expanduser()
        self.timeout_s = timeout_s
        self._lock = threading.Lock()
        self._service: Any | None = None

    @property
    def service(self) -> Any:
        """Build the Drive client lazily after loading or refreshing a token."""
        with self._lock:
            if self._service is None:
                self._service = self._build_service()
            return self._service

    def _build_service(self) -> Any:
        if not self.token_file.is_file():
            raise DriveAuthError(
                f"Drive token not found at {self.token_file}; run 'ingrav-drive auth'"
            )
        try:
            from google.auth.transport.requests import Request
            from google.oauth2.credentials import Credentials
        except ImportError as exc:  # pragma: no cover - depends on optional install
            raise DriveAuthError(
                "Google Drive libraries are not installed; install the 'drive' extra"
            ) from exc
        try:
            credentials = Credentials.from_authorized_user_file(
                str(self.token_file), list(DRIVE_SCOPES)
            )
            if not credentials.valid:
                if credentials.expired and credentials.refresh_token:
                    credentials.refresh(Request())
                    _write_authorized_user(credentials, self.token_file)
                else:
                    raise DriveAuthError("Drive token is invalid; run 'ingrav-drive auth' again")
            import httplib2
            from google_auth_httplib2 import AuthorizedHttp
            from googleapiclient.discovery import build
        except DriveAuthError:
            raise
        except Exception as exc:
            raise DriveAuthError(f"Drive authentication failed: {type(exc).__name__}") from exc
        # google-auth credentials do not expose oauth2client's ``authorize``.
        # AuthorizedHttp is the supported adapter for httplib2-based clients.
        http = AuthorizedHttp(credentials, http=httplib2.Http(timeout=self.timeout_s))
        return build("drive", "v3", http=http, cache_discovery=False)

    def account_email(self) -> str:
        try:
            payload = self.service.about().get(fields="user(emailAddress)").execute(num_retries=0)
        except Exception as exc:
            self._raise_if_http(exc, "account lookup")
            raise DriveError(
                f"Drive account lookup failed: {type(exc).__name__}", retryable=True
            ) from exc
        email = str((payload.get("user") or {}).get("emailAddress") or "")
        if not email:
            raise DriveAuthError("Drive account lookup returned no email address")
        return email

    def new_file_id(self) -> str:
        try:
            payload = (
                self.service.files()
                .generateIds(count=1, space="drive", type="files")
                .execute(num_retries=0)
            )
        except Exception as exc:
            self._raise_if_http(exc, "id generation")
            raise DriveError(
                f"Drive id generation failed: {type(exc).__name__}", retryable=True
            ) from exc
        ids = payload.get("ids") or ()
        if not ids:
            raise DriveError("Drive id generation returned no id", retryable=True)
        return str(ids[0])

    def ensure_folder(self, name: str, parent_id: str | None) -> str:
        if not name.strip():
            raise ValueError("folder name must not be blank")
        clauses = [
            f"mimeType = '{_FOLDER_MIME}'",
            "trashed = false",
            f"name = '{_escape_query(name)}'",
            f"appProperties has {{ key='{_FOLDER_PROPERTY}' and value='1' }}",
        ]
        if parent_id:
            clauses.append(f"'{_escape_query(parent_id)}' in parents")
        try:
            payload = (
                self.service.files()
                .list(
                    q=" and ".join(clauses),
                    spaces="drive",
                    pageSize=10,
                    fields=f"files({_FOLDER_FIELDS})",
                    supportsAllDrives=True,
                    includeItemsFromAllDrives=True,
                )
                .execute(num_retries=0)
            )
            for item in payload.get("files") or ():
                remote = _as_remote(item)
                in_parent = not remote.parents if parent_id is None else parent_id in remote.parents
                if remote.name == name and in_parent and not remote.trashed:
                    return remote.file_id
            body: dict[str, Any] = {
                "name": name,
                "mimeType": _FOLDER_MIME,
                "appProperties": {_FOLDER_PROPERTY: "1"},
            }
            if parent_id:
                body["parents"] = [parent_id]
            created = (
                self.service.files()
                .create(body=body, fields=_FOLDER_FIELDS, supportsAllDrives=True)
                .execute(num_retries=0)
            )
            return _as_remote(created).file_id
        except Exception as exc:
            self._raise_if_http(exc, "folder setup")
            raise DriveError(
                f"Drive folder setup failed: {type(exc).__name__}", retryable=True
            ) from exc

    def get_file(self, file_id: str) -> RemoteFile | None:
        try:
            payload = (
                self.service.files()
                .get(fileId=file_id, fields=_FILE_FIELDS, supportsAllDrives=True)
                .execute(num_retries=0)
            )
            return _as_remote(payload)
        except Exception as exc:
            try:
                self._raise_if_http(exc, "metadata lookup")
            except DriveNotFound:
                return None
            raise DriveError(
                f"Drive metadata lookup failed: {type(exc).__name__}", retryable=True
            ) from exc

    def find_by_evidence_id(self, evidence_id: str) -> RemoteFile | None:
        query = (
            f"appProperties has {{ key='{_EVIDENCE_PROPERTY}' "
            f"and value='{_escape_query(evidence_id)}' }} and trashed = false"
        )
        try:
            payload = (
                self.service.files()
                .list(
                    q=query,
                    spaces="drive",
                    pageSize=10,
                    fields=f"files({_FILE_FIELDS})",
                    supportsAllDrives=True,
                    includeItemsFromAllDrives=True,
                )
                .execute(num_retries=0)
            )
        except Exception as exc:
            self._raise_if_http(exc, "evidence search")
            raise DriveError(
                f"Drive evidence search failed: {type(exc).__name__}", retryable=True
            ) from exc
        for item in payload.get("files") or ():
            remote = _as_remote(item)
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
        try:
            from googleapiclient.http import MediaFileUpload
        except ImportError as exc:  # pragma: no cover - depends on optional install
            raise DriveAuthError(
                "Google Drive libraries are not installed; install the 'drive' extra"
            ) from exc
        body: dict[str, Any] = {
            "id": file_id,
            "name": name,
            "parents": [parent_id],
            "appProperties": {str(key): str(value) for key, value in app_properties.items()},
        }
        media = MediaFileUpload(
            str(path),
            mimetype=mime_type,
            resumable=True,
            chunksize=8 * 1024 * 1024,
        )
        try:
            request = self.service.files().create(
                body=body,
                media_body=media,
                fields=_FILE_FIELDS,
                supportsAllDrives=True,
            )
            response: Mapping[str, Any] | None = None
            while response is None:
                _status, response = request.next_chunk()
        except Exception as exc:
            self._raise_if_http(exc, "upload")
            raise DriveError(f"Drive upload failed: {type(exc).__name__}", retryable=True) from exc
        if response is None:  # pragma: no cover - the loop only exits with a response
            raise DriveError("Drive upload returned no metadata", retryable=True)
        return _as_remote(response)

    def trash(self, file_id: str) -> None:
        try:
            (
                self.service.files()
                .update(
                    fileId=file_id,
                    body={"trashed": True},
                    fields="id,trashed",
                    supportsAllDrives=True,
                )
                .execute(num_retries=0)
            )
        except Exception as exc:
            self._raise_if_http(exc, "trash")
            raise DriveError(f"Drive trash failed: {type(exc).__name__}", retryable=True) from exc

    @staticmethod
    def _raise_if_http(exc: Exception, action: str) -> None:
        """Translate a Google ``HttpError``; ignore ordinary Python errors."""
        if exc.__class__.__name__ != "HttpError":
            return
        _raise_http(exc, action)


def authorize_google_drive(
    credentials_file: str | Path,
    token_file: str | Path,
    *,
    port: int = 0,
    open_browser: bool = True,
    account_email: str | None = None,
    timeout_s: float = 60.0,
) -> str:
    """Run desktop OAuth, store the token and return the authorized email."""
    credentials_path = Path(credentials_file).expanduser()
    if not credentials_path.is_file():
        raise DriveAuthError(f"OAuth client file not found at {credentials_path}")
    try:
        from google_auth_oauthlib.flow import InstalledAppFlow
    except ImportError as exc:  # pragma: no cover - depends on optional install
        raise DriveAuthError(
            "Google Drive libraries are not installed; install the 'drive' extra"
        ) from exc
    flow = InstalledAppFlow.from_client_secrets_file(str(credentials_path), list(DRIVE_SCOPES))
    try:
        credentials = flow.run_local_server(
            port=port,
            open_browser=open_browser,
            access_type="offline",
            prompt="consent",
            timeout_seconds=300,
        )
    except Exception as exc:
        raise DriveAuthError(f"OAuth authorization failed: {type(exc).__name__}") from exc
    _write_authorized_user(credentials, Path(token_file))
    gateway = GoogleDriveGateway(credentials_path, token_file, timeout_s=timeout_s)
    email = gateway.account_email()
    if account_email and email.strip().lower() != account_email.strip().lower():
        raise DriveAuthError(
            f"authorized account {email} does not match the configured archive account"
        )
    return email


__all__ = [
    "DRIVE_FILE_SCOPE",
    "DRIVE_SCOPES",
    "DriveAuthError",
    "DriveConflict",
    "DriveError",
    "DriveGateway",
    "DriveNotFound",
    "GoogleDriveGateway",
    "RemoteFile",
    "authorize_google_drive",
    "mime_type_for",
]
