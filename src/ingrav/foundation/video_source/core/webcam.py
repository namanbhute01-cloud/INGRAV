"""Local webcam source."""

from __future__ import annotations

from ingrav.foundation.video_source.core.source import OpenCVVideoSource


class WebcamSource(OpenCVVideoSource):
    """Local camera selected by index (``0``) or device path."""

    def __init__(
        self,
        index: int | str = 0,
        *,
        stall_timeout_s: float = 5.0,
    ) -> None:
        super().__init__(index, kind="webcam", stall_timeout_s=stall_timeout_s)
