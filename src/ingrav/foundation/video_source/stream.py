"""Frame sources for RTSP, video files and local webcams.

A :class:`FrameSource` deliberately separates :meth:`grab` from
:meth:`retrieve`.  The capture thread calls ``grab`` continuously so the
decoder stays at the live edge, while BGR conversion (``retrieve``) happens
only when a consumer actually asks for the latest frame.
"""

from __future__ import annotations

import logging
import os
import threading
from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar, cast
from urllib.parse import urlsplit

import cv2
import numpy as np
from numpy.typing import NDArray

from ingrav.runtime.config import CameraConfig, SourceConfig

LOGGER = logging.getLogger(__name__)

FrameImage = NDArray[np.uint8]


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


class OpenCVFrameSource(FrameSource):
    """``cv2.VideoCapture`` implementation backed by FFmpeg/V4L2."""

    def __init__(self, config: SourceConfig) -> None:
        self._config = config
        self._capture: cv2.VideoCapture | None = None

    @property
    def description(self) -> str:
        return self._config.masked_source

    @property
    def is_live(self) -> bool:
        return self._config.type in {"rtsp", "webcam", "url"}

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
        if width <= 0 or height <= 0:
            return None
        return width, height

    @property
    def frame_count(self) -> int:
        capture = self._capture
        if capture is None:
            return 0
        value = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        return value if value > 0 else 0

    @property
    def media_time_s(self) -> float | None:
        capture = self._capture
        if capture is None:
            return None
        value = float(capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
        return value if value >= 0.0 else None

    def open(self) -> None:
        self.close()
        target = self._resolve_target()
        if self._config.type == "rtsp":
            self._configure_rtsp()

        capture = cv2.VideoCapture(
            target,
            cv2.CAP_ANY if self._config.type == "webcam" else cv2.CAP_FFMPEG,
        )
        if not capture.isOpened():
            capture.release()
            raise FrameSourceError(f"cannot open source {self.description}")

        if self.is_live:
            # Keep only the newest frame in the driver buffer where supported.
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1.0)

        self._capture = capture
        size = self.frame_size
        LOGGER.info(
            "Camera source opened: source=%s type=%s fps=%.2f size=%s",
            self.description,
            self._config.type,
            self.fps,
            f"{size[0]}x{size[1]}" if size else "unknown",
        )

    def _resolve_target(self) -> str | int:
        url = self._config.url
        if self._config.type == "webcam":
            if isinstance(url, int):
                return url
            assert isinstance(url, str)
            if url.startswith("/dev/video"):
                return int(url.removeprefix("/dev/video"))
            return int(url)

        assert isinstance(url, str)
        if self._config.type in {"rtsp", "url"}:
            return url

        parts = urlsplit(url)
        if parts.scheme in {"http", "https"}:
            return url
        path = Path(url).expanduser()
        if not path.is_file():
            raise FrameSourceError(f"video file not found: {path}")
        return str(path)

    def _configure_rtsp(self) -> None:
        # OpenCV reads this environment variable when opening an FFmpeg
        # capture.  It is process-wide; V0.1 supports one camera.
        options = [f"rtsp_transport;{self._config.rtsp_transport}"]
        timeout_us = int(self._config.stall_timeout_s * 1_000_000)
        options.append(f"stimeout;{timeout_us}")
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "|".join(options)

    def grab(self) -> bool:
        capture = self._capture
        if capture is None:
            return False
        try:
            return bool(capture.grab())
        except cv2.error as exc:
            raise FrameSourceError(f"grab failed for {self.description}: {exc}") from exc

    def retrieve(self) -> FrameImage | None:
        capture = self._capture
        if capture is None:
            return None
        try:
            ok, frame = capture.retrieve()
        except cv2.error as exc:
            raise FrameSourceError(f"retrieve failed for {self.description}: {exc}") from exc
        if not ok or frame is None:
            return None
        return cast(FrameImage, frame)

    def close(self) -> None:
        capture, self._capture = self._capture, None
        if capture is not None:
            capture.release()


class ImageDirectoryFrameSource(FrameSource):
    """Read a folder of still images in natural filename order."""

    _SUFFIXES: ClassVar[frozenset[str]] = frozenset(
        {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    )

    def __init__(self, config: SourceConfig) -> None:
        if not isinstance(config.url, str) or not config.url.strip():
            raise FrameSourceError("image_dir source requires a directory path")
        self._config = config
        self._directory = Path(config.url)
        self._files: list[Path] = []
        self._index = 0
        self._pending: FrameImage | None = None
        self._size: tuple[int, int] | None = None

    @staticmethod
    def _natural_key(path: Path) -> tuple[object, ...]:
        import re

        return tuple(
            int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)
        )

    @property
    def description(self) -> str:
        return f"image_dir:{self._directory}"

    @property
    def is_live(self) -> bool:
        return False

    @property
    def fps(self) -> float:
        return 0.0

    @property
    def frame_size(self) -> tuple[int, int] | None:
        return self._size

    @property
    def frame_count(self) -> int:
        return len(self._files)

    @property
    def media_time_s(self) -> float | None:
        return None

    def open(self) -> None:
        if not self._directory.is_dir():
            raise FrameSourceError(f"image directory does not exist: {self._directory}")
        self._files = sorted(
            (
                path
                for path in self._directory.iterdir()
                if path.is_file() and path.suffix.lower() in self._SUFFIXES
            ),
            key=self._natural_key,
        )
        if not self._files:
            raise FrameSourceError(f"image directory contains no images: {self._directory}")
        self._index = 0
        self._pending = None

    def grab(self) -> bool:
        if not self._files:
            return False
        if self._index >= len(self._files):
            if not self._config.loop:
                return False
            self._index = 0
        path = self._files[self._index]
        self._index += 1
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            self._pending = None
            return False
        self._pending = cast(FrameImage, image)
        height, width = image.shape[:2]
        self._size = (int(width), int(height))
        return True

    def retrieve(self) -> FrameImage | None:
        image = self._pending
        self._pending = None
        return image

    def close(self) -> None:
        self._files = []
        self._pending = None


class PushFrameSource(FrameSource):
    """In-process source for frames pushed by another system or a test."""

    def __init__(self, config: SourceConfig | None = None) -> None:
        self._config = config
        self._lock = threading.Lock()
        self._latest: FrameImage | None = None
        self._size: tuple[int, int] | None = None
        self._open = False

    @property
    def description(self) -> str:
        return "push"

    @property
    def is_live(self) -> bool:
        return True

    @property
    def fps(self) -> float:
        return 0.0

    @property
    def frame_size(self) -> tuple[int, int] | None:
        return self._size

    @property
    def frame_count(self) -> int:
        return 0

    @property
    def media_time_s(self) -> float | None:
        return None

    def open(self) -> None:
        self._open = True

    def push(self, image: FrameImage) -> None:
        """Publish the newest frame; older unread frames are dropped."""
        height, width = image.shape[:2]
        with self._lock:
            self._latest = image
            self._size = (int(width), int(height))

    def grab(self) -> bool:
        with self._lock:
            return self._open and self._latest is not None

    def retrieve(self) -> FrameImage | None:
        with self._lock:
            image = self._latest
            self._latest = None
            return image

    def close(self) -> None:
        with self._lock:
            self._open = False
            self._latest = None


def create_source(camera: CameraConfig) -> FrameSource:
    """Build the source adapter configured for one camera."""
    if camera.source.type == "image_dir":
        return ImageDirectoryFrameSource(camera.source)
    if camera.source.type == "push":
        return PushFrameSource(camera.source)
    return OpenCVFrameSource(camera.source)
