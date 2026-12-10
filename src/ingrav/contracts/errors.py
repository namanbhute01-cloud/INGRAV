"""Typed errors shared by modules and applications."""

from __future__ import annotations


class IngravError(RuntimeError):
    """Base class for recoverable platform errors."""


class SourceUnavailableError(IngravError):
    """A camera or file source could not be opened or read."""


class ModelLoadError(IngravError):
    """Model weights or the backend runtime are unavailable."""


class StorageWriteError(IngravError):
    """A record, detection or evidence write failed."""


class ConfigValidationError(IngravError):
    """Configuration is syntactically readable but invalid."""


__all__ = [
    "ConfigValidationError",
    "IngravError",
    "ModelLoadError",
    "SourceUnavailableError",
    "StorageWriteError",
]
