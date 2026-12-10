"""Source-adapter interface for Module 01.

A :class:`FrameSource` separates :meth:`grab` from :meth:`retrieve`: the
capture thread keeps the decoder at the live edge while colour conversion only
happens when a consumer asks for the newest frame.  Adapters in this package
implement the interface for webcams, RTSP, URLs, files, image directories and
pushed frames.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from ingrav.contracts.frame import FrameImage

__all__ = ["FrameImage", "FrameSource", "FrameSourceError"]


class FrameSourceError(RuntimeError):
    """The source could not be opened or read."""


class FrameSource(ABC):
    """A reopenable camera or video source."""

    @abstractmethod
    def open(self) -> None:
        """Open the source or raise :class:`FrameSourceError`."""

    @abstractmethod
    def grab(self) -> bool:
        """Advance to the next frame without converting it to BGR."""

    @abstractmethod
    def retrieve(self) -> FrameImage | None:
        """Return the most recently grabbed frame as a BGR array."""

    @abstractmethod
    def close(self) -> None:
        """Release the underlying device or file."""

    @property
    @abstractmethod
    def description(self) -> str:
        """Log-safe description of the source."""

    @property
    @abstractmethod
    def is_live(self) -> bool:
        """True for RTSP and webcam sources, false for files."""

    @property
    @abstractmethod
    def fps(self) -> float:
        """Reported source frame rate, or 0 when unknown."""

    @property
    @abstractmethod
    def frame_size(self) -> tuple[int, int] | None:
        """Reported ``(width, height)``, or ``None`` when unknown."""

    @property
    @abstractmethod
    def frame_count(self) -> int:
        """Reported frame count for files; 0 when unknown."""

    @property
    @abstractmethod
    def media_time_s(self) -> float | None:
        """Container position in seconds, or ``None`` when unavailable."""
