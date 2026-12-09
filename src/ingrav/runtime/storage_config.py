"""Storage settings selected through the editable ``.env``.

The site contract stays in ``.env``: database path, evidence root, export root,
image format/quality, detection retention policy and the free-space guard.
Relative paths are interpreted from the process working directory, matching
how ``config/app.yaml`` treats ``data_dir``.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

StorageBackend = Literal["sqlite", "none"]
DetectionsPolicy = Literal["events_only", "all", "off"]
ImageFormat = Literal["jpg", "png"]


class StorageConfigError(ValueError):
    """A storage environment variable has an invalid value."""


@dataclass(frozen=True, slots=True)
class StorageConfig:
    """Resolved storage paths and policies for one process."""

    backend: StorageBackend = "sqlite"
    db_path: Path = Path("data/industrial_vision.db")
    evidence_root: Path = Path("data/events")
    export_root: Path = Path("data/exports")
    image_format: ImageFormat = "jpg"
    image_quality: int = 90
    detections_policy: DetectionsPolicy = "events_only"
    min_free_gb: float = 5.0

    def __post_init__(self) -> None:
        if not 1 <= self.image_quality <= 100:
            raise StorageConfigError("STORAGE_IMAGE_QUALITY must be in [1, 100]")
        if self.min_free_gb < 0:
            raise StorageConfigError("STORAGE_MIN_FREE_GB must be >= 0")
        if not str(self.db_path):
            raise StorageConfigError("STORAGE_DB_PATH must not be empty")
        if not str(self.evidence_root):
            raise StorageConfigError("STORAGE_EVIDENCE_ROOT must not be empty")

    @property
    def enabled(self) -> bool:
        """Whether the SQLite record store is active."""
        return self.backend != "none"


def _text(environ: Mapping[str, str], name: str, default: str) -> str:
    value = environ.get(name)
    return default if value is None or not value.strip() else value.strip()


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
    policy = _text(values, "STORAGE_DETECTIONS_POLICY", "events_only").lower()
    if policy not in {"events_only", "all", "off"}:
        raise StorageConfigError("STORAGE_DETECTIONS_POLICY must be 'events_only', 'all' or 'off'")
    try:
        quality = int(_text(values, "STORAGE_IMAGE_QUALITY", "90"))
    except ValueError as exc:
        raise StorageConfigError("STORAGE_IMAGE_QUALITY must be an integer") from exc
    try:
        min_free_gb = float(_text(values, "STORAGE_MIN_FREE_GB", "5"))
    except ValueError as exc:
        raise StorageConfigError("STORAGE_MIN_FREE_GB must be a number") from exc
    return StorageConfig(
        backend=cast(StorageBackend, backend),
        db_path=Path(_text(values, "STORAGE_DB_PATH", str(root / "industrial_vision.db"))),
        evidence_root=Path(_text(values, "STORAGE_EVIDENCE_ROOT", str(root / "events"))),
        export_root=Path(_text(values, "STORAGE_EXPORT_ROOT", str(root / "exports"))),
        image_format=cast(ImageFormat, image_format),
        image_quality=quality,
        detections_policy=cast(DetectionsPolicy, policy),
        min_free_gb=min_free_gb,
    )


__all__ = [
    "DetectionsPolicy",
    "ImageFormat",
    "StorageBackend",
    "StorageConfig",
    "StorageConfigError",
    "load_storage_config",
]
