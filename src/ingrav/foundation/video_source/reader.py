"""Threaded camera reader with a single latest-frame slot.

The capture thread grabs frames continuously.  Consumers retrieve the newest
frame on demand; older frames are overwritten rather than queued, so latency
does not grow when inference or a browser preview is slow.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Literal

from ingrav.contracts.clock import WallClock
from ingrav.foundation.video_source.stream import FrameImage, FrameSource, FrameSourceError

LOGGER = logging.getLogger(__name__)

DEFAULT_BACKOFF_S: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0, 30.0)
_BACKOFF_RESET_FRAMES = 20
_DEFAULT_FILE_FPS = 25.0


class ReaderState(str, Enum):
    """Connection state exposed to the web UI and health endpoint."""

    STOPPED = "stopped"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    RECONNECTING = "reconnecting"
    DOWN = "down"


class _Outcome(str, Enum):
    STOPPED = "stopped"
    EOF = "eof"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class FramePacket:
    """A captured frame plus the metadata needed for latency reporting."""

    seq: int
    frame: FrameImage
    captured_monotonic: float
    captured_wall: datetime
    frame_index: int
    media_time_s: float | None

    @property
    def age_s(self) -> float:
        """Seconds since the frame was grabbed from the source."""
        return max(0.0, time.monotonic() - self.captured_monotonic)


@dataclass(frozen=True, slots=True)
class ReaderHealth:
    """Immutable health snapshot for one camera reader."""

    state: ReaderState
    connected: bool
    source: str
    fps: float
    width: int | None
    height: int | None
    frames_captured: int
    frames_decoded: int
    frames_dropped: int
    reconnect_attempts: int
    last_error: str | None
    last_frame_age_s: float | None
    uptime_s: float

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable representation."""
        return {
            "state": self.state.value,
            "connected": self.connected,
            "source": self.source,
            "fps": round(self.fps, 2) if self.fps > 0 else None,
            "width": self.width,
            "height": self.height,
            "frames_captured": self.frames_captured,
            "frames_decoded": self.frames_decoded,
            "frames_dropped": self.frames_dropped,
            "reconnect_attempts": self.reconnect_attempts,
            "last_error": self.last_error,
            "last_frame_age_s": (
                round(self.last_frame_age_s, 3) if self.last_frame_age_s is not None else None
            ),
            "uptime_s": round(self.uptime_s, 1),
        }


class FrameReader:
    """Own a capture thread and expose only the newest retrieved frame."""

    def __init__(
        self,
        source_factory: Callable[[], FrameSource],
        *,
        source_name: str,
        stall_timeout_s: float = 5.0,
        loop: bool = True,
        pace: Literal["realtime", "max"] = "realtime",
        backoff_schedule: Sequence[float] = DEFAULT_BACKOFF_S,
        capture_interval_s: float | None = None,
    ) -> None:
        if stall_timeout_s <= 0:
            raise ValueError("stall_timeout_s must be > 0")
        if capture_interval_s is not None and capture_interval_s <= 0:
            raise ValueError("capture_interval_s must be > 0")
        if not backoff_schedule or any(delay < 0 for delay in backoff_schedule):
            raise ValueError("backoff_schedule must contain non-negative delays")

        self._source_factory = source_factory
        self._source_name = source_name
        self._stall_timeout_s = stall_timeout_s
        self._loop = loop
        self._pace = pace
        self._backoff_schedule = tuple(backoff_schedule)
        self._capture_interval_s = capture_interval_s
        self._clock = WallClock()

        self._condition = threading.Condition()
        self._io_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._source: FrameSource | None = None

        self._state = ReaderState.STOPPED
        self._last_error: str | None = None
        self._started_monotonic: float | None = None
        self._source_fps = 0.0
        self._width: int | None = None
        self._height: int | None = None

        self._seq = 0
        self._frame_index = 0
        self._latest_captured_monotonic = 0.0
        self._latest_captured_wall = datetime.now(timezone.utc)
        self._latest_media_time_s: float | None = None
        self._pending_undecoded = False
        self._cached_seq = -1
        self._cached_frame: FrameImage | None = None
        self._reconnect_requested = False

        self._frames_captured = 0
        self._frames_decoded = 0
        self._frames_dropped = 0
        self._reconnect_attempts = 0

    # -- lifecycle -----------------------------------------------------
    def start(self) -> None:
        """Start the capture thread.  Calling twice is harmless."""
        with self._condition:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._reconnect_requested = False
            self._state = ReaderState.CONNECTING
            self._started_monotonic = time.monotonic()
            self._thread = threading.Thread(
                target=self._run,
                name=f"capture-{self._source_name}",
                daemon=True,
            )
            self._thread.start()
        LOGGER.info("Capture thread started: source=%s", self._source_name)

    def stop(self, timeout_s: float = 5.0) -> None:
        """Signal shutdown and join the capture thread."""
        self._stop_event.set()
        with self._condition:
            self._condition.notify_all()
        thread = self._thread
        if thread is not None:
            thread.join(timeout_s)
            if thread.is_alive():
                LOGGER.warning(
                    "Capture thread did not stop within %.1fs: source=%s",
                    timeout_s,
                    self._source_name,
                )
        with self._condition:
            source, self._source = self._source, None
            self._state = ReaderState.STOPPED
            self._condition.notify_all()
        if source is not None:
            source.close()
        LOGGER.info("Capture thread stopped: source=%s", self._source_name)

    def wait_until_connected(self, timeout_s: float = 10.0) -> bool:
        """Block until the first frame is captured or the timeout expires."""
        deadline = time.monotonic() + max(0.0, timeout_s)
        with self._condition:
            while self._seq == 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or self._state in {ReaderState.DOWN, ReaderState.STOPPED}:
                    return False
                self._condition.wait(remaining)
            return True

    # -- consumer API --------------------------------------------------
    def latest_frame(
        self,
        *,
        timeout_s: float = 0.0,
        after_seq: int | None = None,
    ) -> FramePacket | None:
        """Return the newest frame, optionally waiting for a newer sequence.

        ``after_seq`` is useful for preview loops: pass the sequence previously
        returned and the call waits for a genuinely new frame.
        """
        deadline = time.monotonic() + max(0.0, timeout_s)
        with self._condition:
            while True:
                fresh = self._seq > 0 and (after_seq is None or self._seq > after_seq)
                if fresh:
                    if self._cached_seq == self._seq and self._cached_frame is not None:
                        return self._packet_locked(self._cached_frame)
                    # Retrieval does source I/O; release this lock so health and
                    # cached-frame readers stay responsive.
                    break

                if self._state in {ReaderState.DOWN, ReaderState.STOPPED}:
                    return None
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._condition.wait(remaining)

        return self._retrieve_packet()

    def health(self) -> ReaderHealth:
        """Return a thread-safe snapshot of reader state and counters."""
        with self._condition:
            now = time.monotonic()
            age = max(0.0, now - self._latest_captured_monotonic) if self._seq > 0 else None
            uptime = (
                max(0.0, now - self._started_monotonic)
                if self._started_monotonic is not None
                else 0.0
            )
            return ReaderHealth(
                state=self._state,
                connected=self._state is ReaderState.CONNECTED,
                source=self._source_name,
                fps=self._source_fps,
                width=self._width,
                height=self._height,
                frames_captured=self._frames_captured,
                frames_decoded=self._frames_decoded,
                frames_dropped=self._frames_dropped,
                reconnect_attempts=self._reconnect_attempts,
                last_error=self._last_error,
                last_frame_age_s=age,
                uptime_s=uptime,
            )

    @property
    def source_name(self) -> str:
        """Configured, log-safe source description."""
        return self._source_name

    # -- capture thread ------------------------------------------------
    def _run(self) -> None:
        backoff_index = 0
        while not self._stop_event.is_set():
            source: FrameSource | None = None
            try:
                source = self._source_factory()
                source.open()
            except Exception as exc:
                if source is not None:
                    source.close()
                self._record_failure(exc, retrying=True)
                self._reconnect_attempts += 1
                if self._sleep_backoff(backoff_index):
                    break
                backoff_index += 1
                continue

            with self._condition:
                self._source = source
                self._source_fps = source.fps
                size = source.frame_size
                self._width = size[0] if size else None
                self._height = size[1] if size else None
                self._state = ReaderState.CONNECTED
                self._last_error = None
                self._condition.notify_all()

            outcome, frames_since_open = self._capture_loop(source)
            self._close_source(source)

            if outcome is _Outcome.STOPPED or self._stop_event.is_set():
                break
            if outcome is _Outcome.EOF:
                if not self._loop:
                    with self._condition:
                        self._state = ReaderState.DOWN
                        self._last_error = "end of stream"
                        self._condition.notify_all()
                    break
                if frames_since_open == 0:
                    # An empty file would otherwise spin at full speed.
                    self._record_failure(RuntimeError("video produced no frames"), retrying=True)
                    self._reconnect_attempts += 1
                    if self._sleep_backoff(backoff_index):
                        break
                    backoff_index += 1
                else:
                    backoff_index = 0
                continue

            with self._condition:
                self._state = ReaderState.RECONNECTING
                self._condition.notify_all()
            if frames_since_open >= _BACKOFF_RESET_FRAMES:
                # The source was healthy for a while; start the ladder again.
                backoff_index = 0
            self._reconnect_attempts += 1
            if self._sleep_backoff(backoff_index):
                break
            backoff_index += 1

        with self._condition:
            if self._state is not ReaderState.DOWN:
                self._state = ReaderState.STOPPED
            self._condition.notify_all()

    def _capture_loop(self, source: FrameSource) -> tuple[_Outcome, int]:
        frames_since_open = 0
        last_success = time.monotonic()
        interval = self._file_interval(source)
        next_deadline = time.monotonic()

        while not self._stop_event.is_set():
            with self._condition:
                if self._reconnect_requested:
                    self._reconnect_requested = False
                    return _Outcome.FAILED, frames_since_open

            with self._io_lock:
                try:
                    grabbed = source.grab()
                except Exception as exc:
                    self._record_failure(exc, retrying=True)
                    return _Outcome.FAILED, frames_since_open

                now = time.monotonic()
                media_time_s = source.media_time_s if grabbed else None
                with self._condition:
                    if grabbed:
                        if self._pending_undecoded:
                            self._frames_dropped += 1
                        self._seq += 1
                        self._frame_index += 1
                        self._latest_captured_monotonic = now
                        self._latest_captured_wall = self._clock.now()
                        self._latest_media_time_s = media_time_s
                        self._pending_undecoded = True
                        self._frames_captured += 1
                        self._state = ReaderState.CONNECTED
                        frames_since_open += 1
                        self._condition.notify_all()

            if not grabbed:
                if source.is_live:
                    self._record_failure(
                        FrameSourceError("source stopped delivering frames"),
                        retrying=True,
                    )
                    return _Outcome.FAILED, frames_since_open
                return _Outcome.EOF, frames_since_open

            if now - last_success > self._stall_timeout_s:
                self._record_failure(
                    TimeoutError(
                        f"no frame for {self._stall_timeout_s:.1f}s from {self._source_name}"
                    ),
                    retrying=True,
                )
                return _Outcome.FAILED, frames_since_open
            last_success = now

            if interval is not None and self._pace == "realtime":
                next_deadline += interval
                delay = next_deadline - time.monotonic()
                if delay > 0:
                    if self._stop_event.wait(delay):
                        return _Outcome.STOPPED, frames_since_open
                elif delay < -(2.0 * interval):
                    # Processing fell far behind; resume from now rather than
                    # bursting through missed frames.
                    next_deadline = time.monotonic()

        return _Outcome.STOPPED, frames_since_open

    def _retrieve_packet(self) -> FramePacket | None:
        with self._io_lock:
            with self._condition:
                source = self._source
                seq = self._seq
                if source is None or seq == 0:
                    return None
                captured_monotonic = self._latest_captured_monotonic
                captured_wall = self._latest_captured_wall
                frame_index = self._frame_index
                media_time_s = self._latest_media_time_s

            try:
                frame = source.retrieve()
            except Exception as exc:
                with self._condition:
                    self._last_error = self._describe_error(exc)
                    self._reconnect_requested = True
                    self._condition.notify_all()
                return None
            if frame is None:
                with self._condition:
                    self._last_error = "retrieve returned no frame"
                    self._reconnect_requested = True
                    self._condition.notify_all()
                return None

            with self._condition:
                if self._source is not source:
                    return None
                self._pending_undecoded = False
                self._frames_decoded += 1
                self._cached_seq = seq
                self._cached_frame = frame
                return FramePacket(
                    seq=seq,
                    frame=frame,
                    captured_monotonic=captured_monotonic,
                    captured_wall=captured_wall,
                    frame_index=frame_index,
                    media_time_s=media_time_s,
                )

    def _packet_locked(self, frame: FrameImage) -> FramePacket:
        return FramePacket(
            seq=self._seq,
            frame=frame,
            captured_monotonic=self._latest_captured_monotonic,
            captured_wall=self._latest_captured_wall,
            frame_index=self._frame_index,
            media_time_s=self._latest_media_time_s,
        )

    def _close_source(self, source: FrameSource) -> None:
        with self._io_lock:
            with self._condition:
                if self._source is source:
                    self._source = None
                self._pending_undecoded = False
                self._cached_seq = -1
                self._cached_frame = None
                self._condition.notify_all()
            source.close()

    def _file_interval(self, source: FrameSource) -> float | None:
        if source.is_live:
            return None
        if self._capture_interval_s is not None:
            return self._capture_interval_s
        fps = source.fps
        if not 0.0 < fps < 1000.0:
            fps = _DEFAULT_FILE_FPS
        return 1.0 / fps

    def _sleep_backoff(self, index: int) -> bool:
        delay = self._backoff_schedule[min(index, len(self._backoff_schedule) - 1)]
        if delay <= 0:
            return self._stop_event.is_set()
        LOGGER.info(
            "Reconnecting source=%s in %.1fs (attempt %d)",
            self._source_name,
            delay,
            self._reconnect_attempts,
        )
        return self._stop_event.wait(delay)

    def _record_failure(self, exc: BaseException, *, retrying: bool) -> None:
        message = self._describe_error(exc)
        with self._condition:
            self._last_error = message
            if retrying:
                self._state = ReaderState.RECONNECTING
            self._condition.notify_all()
        LOGGER.warning(
            "Camera source failed: source=%s error=%s",
            self._source_name,
            message,
        )

    @staticmethod
    def _describe_error(exc: BaseException) -> str:
        detail = str(exc).strip()
        name = type(exc).__name__
        return f"{name}: {detail}" if detail else name
