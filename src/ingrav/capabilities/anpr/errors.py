"""Typed ANPR errors.

Pure policy code raises :class:`ValueError` for programming errors; backend
adapters raise the typed exceptions below so the pipeline can distinguish a
recoverable model failure from a bug.
"""

from __future__ import annotations


class AnprError(Exception):
    """Base class for recoverable ANPR failures."""


class BackendError(AnprError):
    """A detector or OCR backend failed to produce a result."""


class DetectorError(BackendError):
    """A plate detector failed to load or infer."""


class OcrError(BackendError):
    """An OCR backend failed to load or recognise a crop."""


class UnknownBackendError(AnprError, ValueError):
    """A configured backend name is not registered."""
