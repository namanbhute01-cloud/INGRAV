"""Structural video-source interface.

Module 01 implementations satisfy this protocol; contracts never import the
foundation package.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ingrav.contracts.frame import FrameImage


@runtime_checkable
class VideoSource(Protocol):
    """A reopenable frame source with grab/retrieve separation."""

    @property
    def description(self) -> str:
        """Log-safe source description."""
        ...

    @property
    def is_live(self) -> bool:
        """True for network/live sources; false for finite files."""
        ...

    @property
    def fps(self) -> float:
        """Reported source FPS, or 0 when unknown."""
        ...

    @property
    def frame_size(self) -> tuple[int, int] | None:
        """Reported frame size, or ``None`` when unknown."""
        ...

    def open(self) -> None:
        """Open the source or raise ``SourceUnavailableError``."""
        ...

    def grab(self) -> bool:
        """Advance the decoder one frame."""
        ...

    def retrieve(self) -> FrameImage | None:
        """Return the most recently grabbed frame, or ``None``."""
        ...

    def close(self) -> None:
        """Release the capture."""
        ...


class CaptureEngine(Protocol):
    """How bytes become pixels (opencv, pyav, gstreamer …)."""

    name: str


__all__ = ["CaptureEngine", "VideoSource"]
