"""Recorded video-file source."""

from __future__ import annotations

from pathlib import Path

from ingrav.foundation.video_source.core.source import OpenCVVideoSource, VideoSourceError


class VideoFileSource(OpenCVVideoSource):
    """Recorded clip, optionally looping for repeated experiments."""

    def __init__(
        self,
        path: str | Path,
        *,
        loop: bool = False,
        stall_timeout_s: float = 5.0,
    ) -> None:
        target = Path(path).expanduser()
        if not target.is_file():
            raise VideoSourceError(f"video file not found: {target}")
        super().__init__(
            str(target),
            kind="file",
            loop=loop,
            stall_timeout_s=stall_timeout_s,
        )
        self.path = target
