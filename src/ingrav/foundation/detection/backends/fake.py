"""Deterministic scripted backend for tests and pipeline development."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from ingrav.foundation.detection.backends.base import BackendError, BackendInfo, DetectionBackend
from ingrav.foundation.detection.types import Detection, FrameImage

DetectionScript = Callable[[FrameImage, int], list[Detection]]


@dataclass
class FakeBackend(DetectionBackend):
    """Return a fixed set of crop-local detections.

    A callable may be supplied instead of a list when a test needs detections
    to change per frame; it receives the decoded crop and the 1-based call
    number.
    """

    name: str = "fake"
    detections: list[Detection] | None = None
    script: DetectionScript | None = None
    delay_s: float = 0.0
    fail_on_load: bool = False
    fail_on_detect: bool = False
    _loaded: bool = field(default=False, init=False)
    _calls: int = field(default=0, init=False)

    def load(self) -> None:
        if self.fail_on_load:
            raise BackendError("fake backend was configured to fail on load")
        self._loaded = True

    def detect(self, image_bgr: FrameImage, *, imgsz: int | None = None) -> list[Detection]:
        if not self._loaded:
            raise BackendError("fake backend is not loaded")
        if self.fail_on_detect:
            raise BackendError("fake backend was configured to fail on detect")
        self._calls += 1
        if self.delay_s:
            time.sleep(self.delay_s)
        script = self.script
        if callable(script):
            produced = script(image_bgr, self._calls)
            return list(produced)
        return list(self.detections or [])

    def unload(self) -> None:
        self._loaded = False

    @property
    def loaded(self) -> bool:
        return self._loaded

    @property
    def info(self) -> BackendInfo:
        return BackendInfo(
            name=self.name,
            model="scripted",
            device="cpu",
            extra={"detections": len(self.detections or [])},
        )
