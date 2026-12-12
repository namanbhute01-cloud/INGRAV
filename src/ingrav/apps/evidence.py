"""Deprecated legacy evidence store.

The live pipeline no longer writes detection crops to ``data/detectedstuff/``.
Detection evidence is routed through Module 03 (``DetectionRecorder`` →
``EvidenceWriter`` → ``data/events/detections/{class}/...``).  This class stays
only for external callers that still import the old API; do not add new call
sites.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2

from ingrav.capabilities.tracking.iou import TrackedDetection
from ingrav.contracts.types import PRect
from ingrav.foundation.detection.types import FrameImage

LOGGER = logging.getLogger(__name__)

_JPEG_QUALITY = 90


class EvidenceStore:
    """Write detection crops to ``<directory>/<camera_id>/...`` as JPEGs."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def capture(
        self,
        camera_id: str,
        tracked: TrackedDetection,
        frame: FrameImage,
        *,
        seq: int,
    ) -> Path | None:
        """Persist the detected crop for ``tracked`` and return its path."""
        detection = tracked.detection
        box: PRect = detection.box
        crop = frame[max(0, box.y0) : max(0, box.y1), max(0, box.x0) : max(0, box.x1)]
        if crop.size == 0:
            return None
        try:
            target_dir = self.directory / camera_id
            target_dir.mkdir(parents=True, exist_ok=True)
            name = f"{detection.class_name}_{tracked.track_id}_{seq}.jpg"
            target = target_dir / name
            ok, buffer = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), _JPEG_QUALITY])
            if not ok:
                LOGGER.warning("evidence encode failed: camera=%s target=%s", camera_id, target)
                return None
            target.write_bytes(buffer.tobytes())
        except OSError as exc:
            LOGGER.warning("evidence write failed: camera=%s error=%s", camera_id, exc)
            return None
        return target
