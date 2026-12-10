"""Crop → detect → map pipeline shared by the CLI, benchmark and app layers."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Protocol

from ingrav.contracts.geometry import choose_imgsz
from ingrav.foundation.detection.backends.base import DetectionBackend
from ingrav.foundation.detection.postprocess.coords import map_detections_to_frame
from ingrav.foundation.detection.preprocess.region import crop_frame
from ingrav.foundation.detection.types import (
    DetectionResult,
    FrameImage,
    FramePacket,
    ROIConfig,
)


class FrameSource(Protocol):
    """Anything that returns the next decoded packet, or ``None`` at EOF."""

    def read(self) -> FramePacket | None:
        """Return the next frame packet."""


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    """ROI and input-size policy for one detection pipeline."""

    roi: ROIConfig = field(default_factory=ROIConfig)
    imgsz_min: int = 320
    imgsz_max: int = 960

    def __post_init__(self) -> None:
        if self.imgsz_min <= 0 or self.imgsz_max < self.imgsz_min:
            raise ValueError("invalid imgsz bounds")
        if self.imgsz_min % 32 or self.imgsz_max % 32:
            raise ValueError("imgsz bounds must be multiples of 32")


class DetectionPipeline:
    """Run one backend on the padded ROI of each frame."""

    def __init__(self, backend: DetectionBackend, config: PipelineConfig | None = None) -> None:
        self._backend = backend
        self._config = config or PipelineConfig()

    @property
    def backend(self) -> DetectionBackend:
        """The backend owned by this pipeline."""
        return self._backend

    @property
    def config(self) -> PipelineConfig:
        """ROI and input-size policy."""
        return self._config

    def detect_frame(self, frame: FrameImage) -> DetectionResult:
        """Crop, infer, map to full-frame pixels and time the inference call."""
        crop = crop_frame(frame, self._config.roi)
        imgsz = choose_imgsz(crop.box, self._config.imgsz_min, self._config.imgsz_max)
        if not self._backend.loaded:
            self._backend.load()
        started = time.perf_counter()
        crop_detections = self._backend.detect(crop.image, imgsz=imgsz)
        latency_ms = (time.perf_counter() - started) * 1000.0
        detections = map_detections_to_frame(crop_detections, crop)
        return DetectionResult(
            backend=self._backend.name,
            detections=detections,
            latency_ms=latency_ms,
            imgsz=imgsz,
            crop_box=crop.box,
        )

    def run_source(
        self, source: FrameSource, *, max_frames: int | None = None
    ) -> Iterator[tuple[FramePacket, DetectionResult]]:
        """Yield one result per decoded frame until the source ends."""
        produced = 0
        while max_frames is None or produced < max_frames:
            packet = source.read()
            if packet is None:
                return
            yield packet, self.detect_frame(packet.image)
            produced += 1
