"""Storage settings selected through the editable ``.env``.

The site contract stays in ``.env``: database path, evidence root, export root,
image format/quality, detection retention policy, detection image capture
policy, CSV export policy and the free-space guard.  Relative paths are
interpreted from the process working directory, matching how
``config/app.yaml`` treats ``data_dir``.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, cast

StorageBackend = Literal["sqlite", "none"]
DetectionsPolicy = Literal["events_only", "all", "off"]
DetectionImageMode = Literal["first", "best", "interval", "all"]
DetectionLayout = Literal["class_first"]
ImageFormat = Literal["jpg", "png"]

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


class StorageConfigError(ValueError):
    """A storage environment variable has an invalid value."""


@dataclass(frozen=True, slots=True)
class DriveArchiveConfig:
    """Permanent Google Drive archive settings.

    The local detection folders are staging only.  When enabled, the uploader
    copies each stored detection image to Drive and removes the local file only
    after the remote metadata and checksum have been verified.
    """

    enabled: bool = False
    credentials_file: Path = Path("data/credentials/google_oauth_client.json")
    token_file: Path = Path("data/credentials/google_token.json")
    root_folder_id: str = ""
    account_email: str = "datastorage846@gmail.com"
    upload_interval_s: float = 10.0
    batch_size: int = 5
    max_attempts: int = 12
    lease_s: float = 300.0
    backoff_base_s: float = 15.0
    backoff_max_s: float = 3600.0
    delete_local: bool = False
    timeout_s: float = 60.0

    def __post_init__(self) -> None:
        if not str(self.credentials_file):
            raise StorageConfigError("STORAGE_DRIVE_CREDENTIALS_FILE must not be empty")
        if not str(self.token_file):
            raise StorageConfigError("STORAGE_DRIVE_TOKEN_FILE must not be empty")
        if self.upload_interval_s <= 0:
            raise StorageConfigError("STORAGE_DRIVE_UPLOAD_INTERVAL_S must be > 0")
        if self.batch_size < 1:
            raise StorageConfigError("STORAGE_DRIVE_BATCH_SIZE must be >= 1")
        if self.max_attempts < 1:
            raise StorageConfigError("STORAGE_DRIVE_MAX_ATTEMPTS must be >= 1")
        if self.lease_s <= 0:
            raise StorageConfigError("STORAGE_DRIVE_LEASE_S must be > 0")
        if self.backoff_base_s <= 0:
            raise StorageConfigError("STORAGE_DRIVE_BACKOFF_BASE_S must be > 0")
        if self.backoff_max_s < self.backoff_base_s:
            raise StorageConfigError(
                "STORAGE_DRIVE_BACKOFF_MAX_S must be >= STORAGE_DRIVE_BACKOFF_BASE_S"
            )
        if self.timeout_s <= 0:
            raise StorageConfigError("STORAGE_DRIVE_TIMEOUT_S must be > 0")
        if self.enabled:
            if not self.root_folder_id.strip():
                raise StorageConfigError(
                    "STORAGE_DRIVE_ROOT_FOLDER_ID is required when "
                    "STORAGE_DRIVE_ENABLED=true (run 'ingrav-drive init')"
                )
            if not self.account_email.strip() or "@" not in self.account_email:
                raise StorageConfigError(
                    "STORAGE_DRIVE_ACCOUNT_EMAIL must be set when STORAGE_DRIVE_ENABLED=true"
                )


@dataclass(frozen=True, slots=True)
class StorageConfig:
    """Resolved storage paths and policies for one process."""

    backend: StorageBackend = "sqlite"
    db_path: Path = Path("data/industrial_vision.db")
    evidence_root: Path = Path("data/events")
    export_root: Path = Path("data/exports")
    image_format: ImageFormat = "jpg"
    image_quality: int = 90
    detections_policy: DetectionsPolicy = "all"
    detection_image_mode: DetectionImageMode = "first"
    detection_layout: DetectionLayout = "class_first"
    save_detection_crops: bool = True
    save_annotated_frames: bool = False
    capture_interval_s: float = 2.0
    max_images_per_track: int = 100
    csv_auto_export: bool = False
    export_on_shutdown: bool = True
    min_free_gb: float = 5.0
    drive: DriveArchiveConfig = field(default_factory=DriveArchiveConfig)

    def __post_init__(self) -> None:
        if self.backend not in {"sqlite", "none"}:
            raise StorageConfigError("STORAGE_BACKEND must be 'sqlite' or 'none'")
        if self.image_format not in {"jpg", "png"}:
            raise StorageConfigError("STORAGE_IMAGE_FORMAT must be 'jpg' or 'png'")
        if not 1 <= self.image_quality <= 100:
            raise StorageConfigError("STORAGE_IMAGE_QUALITY must be in [1, 100]")
        if self.detections_policy not in {"all", "events_only", "off"}:
            raise StorageConfigError(
                "STORAGE_DETECTIONS_POLICY must be 'all', 'events_only' or 'off'"
            )
        if self.detection_image_mode not in {"first", "best", "interval", "all"}:
            raise StorageConfigError(
                "STORAGE_DETECTION_IMAGE_MODE must be 'first', 'best', 'interval' or 'all'"
            )
        if self.min_free_gb < 0:
            raise StorageConfigError("STORAGE_MIN_FREE_GB must be >= 0")
        if not str(self.db_path):
            raise StorageConfigError("STORAGE_DB_PATH must not be empty")
        if not str(self.evidence_root):
            raise StorageConfigError("STORAGE_EVIDENCE_ROOT must not be empty")
        if not str(self.export_root):
            raise StorageConfigError("STORAGE_EXPORT_ROOT must not be empty")
        if self.detection_layout != "class_first":
            raise StorageConfigError("STORAGE_DETECTION_LAYOUT must be 'class_first'")
        if self.capture_interval_s <= 0:
            raise StorageConfigError("STORAGE_CAPTURE_INTERVAL_S must be > 0")
        if self.max_images_per_track < 1:
            raise StorageConfigError("STORAGE_MAX_IMAGES_PER_TRACK must be >= 1")

    @property
    def enabled(self) -> bool:
        """Whether the SQLite record store is active."""
        return self.backend != "none"


def _text(environ: Mapping[str, str], name: str, default: str) -> str:
    value = environ.get(name)
    return default if value is None or not value.strip() else value.strip()


def _boolean(environ: Mapping[str, str], name: str, default: bool) -> bool:
    value = _text(environ, name, "true" if default else "false").lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    raise StorageConfigError(f"{name} must be a boolean (true/false)")


def _number(
    environ: Mapping[str, str],
    name: str,
    default: float,
    *,
    integer: bool = False,
) -> float:
    raw = _text(environ, name, str(default))
    try:
        return int(raw) if integer else float(raw)
    except ValueError as exc:
        kind = "an integer" if integer else "a number"
        raise StorageConfigError(f"{name} must be {kind}") from exc


def load_storage_config(
    *,
    data_dir: str | Path = Path("./data"),
    environ: Mapping[str, str] | None = None,
) -> StorageConfig:
    """Read ``STORAGE_*`` variables with paths defaulting under *data_dir*."""
    values = os.environ if environ is None else environ
    root = Path(data_dir)
    backend = _text(values, "STORAGE_BACKEND", "sqlite").lower()
    if backend not in {"sqlite", "none"}:
        raise StorageConfigError("STORAGE_BACKEND must be 'sqlite' or 'none'")
    image_format = _text(values, "STORAGE_IMAGE_FORMAT", "jpg").lower()
    if image_format == "jpeg":
        image_format = "jpg"
    if image_format not in {"jpg", "png"}:
        raise StorageConfigError("STORAGE_IMAGE_FORMAT must be 'jpg' or 'png'")
    policy = _text(values, "STORAGE_DETECTIONS_POLICY", "all").lower()
    if policy not in {"events_only", "all", "off"}:
        raise StorageConfigError("STORAGE_DETECTIONS_POLICY must be 'events_only', 'all' or 'off'")
    image_mode = _text(values, "STORAGE_DETECTION_IMAGE_MODE", "first").lower()
    if image_mode not in {"first", "best", "interval", "all"}:
        raise StorageConfigError(
            "STORAGE_DETECTION_IMAGE_MODE must be 'first', 'best', 'interval' or 'all'"
        )
    layout = _text(values, "STORAGE_DETECTION_LAYOUT", "class_first").lower()
    if layout != "class_first":
        raise StorageConfigError("STORAGE_DETECTION_LAYOUT must be 'class_first'")
    quality = int(_number(values, "STORAGE_IMAGE_QUALITY", 90, integer=True))
    min_free_gb = _number(values, "STORAGE_MIN_FREE_GB", 5.0)
    interval = _number(values, "STORAGE_CAPTURE_INTERVAL_S", 2.0)
    max_images = int(_number(values, "STORAGE_MAX_IMAGES_PER_TRACK", 100, integer=True))
    drive = DriveArchiveConfig(
        enabled=_boolean(values, "STORAGE_DRIVE_ENABLED", False),
        credentials_file=Path(
            _text(
                values,
                "STORAGE_DRIVE_CREDENTIALS_FILE",
                str(root / "credentials" / "google_oauth_client.json"),
            )
        ),
        token_file=Path(
            _text(
                values,
                "STORAGE_DRIVE_TOKEN_FILE",
                str(root / "credentials" / "google_token.json"),
            )
        ),
        root_folder_id=_text(values, "STORAGE_DRIVE_ROOT_FOLDER_ID", ""),
        account_email=_text(
            values,
            "STORAGE_DRIVE_ACCOUNT_EMAIL",
            "datastorage846@gmail.com",
        ),
        upload_interval_s=_number(values, "STORAGE_DRIVE_UPLOAD_INTERVAL_S", 10.0),
        batch_size=int(_number(values, "STORAGE_DRIVE_BATCH_SIZE", 5, integer=True)),
        max_attempts=int(_number(values, "STORAGE_DRIVE_MAX_ATTEMPTS", 12, integer=True)),
        lease_s=_number(values, "STORAGE_DRIVE_LEASE_S", 300.0),
        backoff_base_s=_number(values, "STORAGE_DRIVE_BACKOFF_BASE_S", 15.0),
        backoff_max_s=_number(values, "STORAGE_DRIVE_BACKOFF_MAX_S", 3600.0),
        delete_local=_boolean(values, "STORAGE_DRIVE_DELETE_LOCAL", False),
        timeout_s=_number(values, "STORAGE_DRIVE_TIMEOUT_S", 60.0),
    )
    return StorageConfig(
        backend=cast(StorageBackend, backend),
        db_path=Path(_text(values, "STORAGE_DB_PATH", str(root / "industrial_vision.db"))),
        evidence_root=Path(_text(values, "STORAGE_EVIDENCE_ROOT", str(root / "events"))),
        export_root=Path(_text(values, "STORAGE_EXPORT_ROOT", str(root / "exports"))),
        image_format=cast(ImageFormat, image_format),
        image_quality=quality,
        detections_policy=cast(DetectionsPolicy, policy),
        detection_image_mode=cast(DetectionImageMode, image_mode),
        detection_layout=cast(DetectionLayout, layout),
        save_detection_crops=_boolean(values, "STORAGE_SAVE_DETECTION_CROPS", True),
        save_annotated_frames=_boolean(values, "STORAGE_SAVE_ANNOTATED_FRAMES", False),
        capture_interval_s=interval,
        max_images_per_track=max_images,
        csv_auto_export=_boolean(values, "STORAGE_CSV_AUTO_EXPORT", False),
        export_on_shutdown=_boolean(values, "STORAGE_EXPORT_ON_SHUTDOWN", True),
        min_free_gb=min_free_gb,
        drive=drive,
    )


__all__ = [
    "DetectionImageMode",
    "DetectionLayout",
    "DetectionsPolicy",
    "DriveArchiveConfig",
    "ImageFormat",
    "StorageBackend",
    "StorageConfig",
    "StorageConfigError",
    "load_storage_config",
]
