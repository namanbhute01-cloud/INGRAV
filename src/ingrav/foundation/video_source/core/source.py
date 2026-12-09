"""Video sources for RTSP, IP cameras, local webcams and video files.

This is the Module 01 base-layer reader.  It intentionally keeps one frame at a
time and leaves background capture/reconnect policy to the application layer;
the benchmark and CLI only need deterministic, low-overhead reads.
"""

from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal, cast
from urllib.parse import urlsplit, urlunsplit

import cv2
import numpy as np

from ingrav.contracts.frames import FrameImage, FramePacket

LOGGER = logging.getLogger(__name__)

SourceKind = Literal["auto", "rtsp", "file", "webcam"]


class VideoSourceError(RuntimeError):
    """The source could not be opened or read."""


def mask_source(source: str | int) -> str:
    """Return a log-safe source description with RTSP credentials removed."""
    if isinstance(source, int):
        return f"webcam:{source}"
    parts = urlsplit(source)
    if parts.scheme in {"rtsp", "rtsps"} and parts.netloc:
        host = parts.hostname or ""
        if parts.port:
            host = f"{host}:{parts.port}"
        return urlunsplit((parts.scheme, host, parts.path, parts.query, parts.fragment))
    return source


class VideoSource(ABC):
    """A reopenable BGR frame source."""

    @abstractmethod
    def open(self) -> None:
        """Open the source or raise :class:`VideoSourceError`."""

    @abstractmethod
    def read(self) -> FramePacket | None:
        """Return the next frame, or ``None`` at end of stream/failure."""

    @abstractmethod
    def close(self) -> None:
        """Release the underlying capture."""

    @property
    @abstractmethod
    def is_open(self) -> bool:
        """True when the capture is open."""

    @property
    @abstractmethod
    def is_live(self) -> bool:
        """True for RTSP and webcam sources."""

    @property
    @abstractmethod
    def description(self) -> str:
        """Log-safe source description."""

    @property
    @abstractmethod
    def fps(self) -> float:
        """Reported source FPS, or 0 when unknown."""

    @property
    @abstractmethod
    def frame_size(self) -> tuple[int, int] | None:
        """Reported ``(width, height)``, or ``None`` when unknown."""

    @property
    @abstractmethod
    def frame_count(self) -> int:
        """Reported frame count for files; 0 when unknown."""

    def __enter__(self) -> VideoSource:
        if not self.is_open:
            self.open()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class OpenCVVideoSource(VideoSource):
    """``cv2.VideoCapture`` implementation for all four source types."""

    def __init__(
        self,
        source: str | int,
        *,
        kind: SourceKind = "auto",
        loop: bool = False,
        rtsp_transport: Literal["tcp", "udp"] = "tcp",
        stall_timeout_s: float = 5.0,
    ) -> None:
        if stall_timeout_s <= 0:
            raise ValueError("stall_timeout_s must be > 0")
        self._source = source
        self._kind = self._resolve_kind(source, kind)
        self._loop = loop and self._kind == "file"
        self._rtsp_transport = rtsp_transport
        self._stall_timeout_s = stall_timeout_s
        self._capture: cv2.VideoCapture | None = None
        self._index = 0
        self._failed_reads = 0

    @staticmethod
    def _resolve_kind(source: str | int, kind: SourceKind) -> SourceKind:
        if kind != "auto":
            return kind
        if isinstance(source, int):
            return "webcam"
        text = source.strip()
        if text.isdigit() or text.startswith("/dev/video"):
            return "webcam"
        parts = urlsplit(text)
        if parts.scheme in {"rtsp", "rtsps"}:
            return "rtsp"
        if parts.scheme in {"http", "https", "file"}:
            return "file"
        return "file"

    @property
    def is_live(self) -> bool:
        return self._kind in {"rtsp", "webcam"}

    @property
    def description(self) -> str:
        return mask_source(self._source)

    @property
    def is_open(self) -> bool:
        capture = self._capture
        return bool(capture is not None and capture.isOpened())

    @property
    def fps(self) -> float:
        capture = self._capture
        if capture is None:
            return 0.0
        value = float(capture.get(cv2.CAP_PROP_FPS))
        return value if 0.0 < value < 1000.0 else 0.0

    @property
    def frame_size(self) -> tuple[int, int] | None:
        capture = self._capture
        if capture is None:
            return None
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return (width, height) if width > 0 and height > 0 else None

    @property
    def frame_count(self) -> int:
        capture = self._capture
        if capture is None:
            return 0
        value = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        return value if value > 0 else 0

    def _target(self) -> str | int:
        if self._kind == "webcam":
            if isinstance(self._source, int):
                return self._source
            text = str(self._source).strip()
            if text.startswith("/dev/video"):
                return int(text.removeprefix("/dev/video"))
            return int(text)
        assert isinstance(self._source, str)
        if self._kind == "rtsp":
            return self._source
        parts = urlsplit(self._source)
        if parts.scheme in {"http", "https"}:
            return self._source
        path = Path(self._source).expanduser()
        if not path.is_file():
            raise VideoSourceError(f"video file not found: {path}")
        return str(path)

    def _configure_rtsp(self) -> None:
        options = [
            f"rtsp_transport;{self._rtsp_transport}",
            f"stimeout;{int(self._stall_timeout_s * 1_000_000)}",
        ]
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "|".join(options)

    def open(self) -> None:
        self.close()
        target = self._target()
        if self._kind == "rtsp":
            self._configure_rtsp()
        capture = cv2.VideoCapture(
            target,
            cv2.CAP_ANY if self._kind == "webcam" else cv2.CAP_FFMPEG,
        )
        if not capture.isOpened():
            capture.release()
            raise VideoSourceError(f"cannot open source {self.description}")
        if self.is_live:
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1.0)
        self._capture = capture
        self._index = 0
        self._failed_reads = 0
        size = self.frame_size
        LOGGER.info(
            "Video source opened: source=%s kind=%s fps=%.2f size=%s",
            self.description,
            self._kind,
            self.fps,
            f"{size[0]}x{size[1]}" if size else "unknown",
        )

    def read(self) -> FramePacket | None:
        capture = self._capture
        if capture is None or not capture.isOpened():
            return None
        ok, frame = capture.read()
        if not ok or frame is None:
            self._failed_reads += 1
            if self._loop and not self.is_live:
                capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = capture.read()
            if not ok or frame is None:
                return None
        self._failed_reads = 0
        media_time = float(capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
        packet = FramePacket(
            index=self._index,
            image=cast(FrameImage, frame),
            media_time_s=media_time if media_time >= 0.0 else None,
        )
        self._index += 1
        return packet

    def close(self) -> None:
        capture, self._capture = self._capture, None
        if capture is not None:
            capture.release()


def open_source(
    source: str | int,
    *,
    kind: SourceKind = "auto",
    loop: bool = False,
    rtsp_transport: Literal["tcp", "udp"] = "tcp",
    stall_timeout_s: float = 5.0,
) -> OpenCVVideoSource:
    """Create and open a source in one call."""
    instance = OpenCVVideoSource(
        source,
        kind=kind,
        loop=loop,
        rtsp_transport=rtsp_transport,
        stall_timeout_s=stall_timeout_s,
    )
    instance.open()
    return instance


def is_image_array(value: object) -> bool:
    """True for a uint8 BGR frame; used by CLI convenience paths."""
    return isinstance(value, np.ndarray) and value.ndim == 3 and value.shape[2] == 3
