"""Route live detections and evidence through Module 03.

The engine composes the detector (Module 02), the camera source (Module 01)
and storage (Module 03) here so none of the foundation modules import each
other.  Persistence is fail-soft: a database or disk problem is logged and
never stops detection or the preview.

Nothing in this module invents a value.  A detected class is stored as the
detector reported it, evidence stays unassigned until a zone event creates a
record, and model provenance is recorded only when the backend supplied it.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ingrav.capabilities.tracking.iou import TrackedDetection
from ingrav.contracts.types import Box, PRect
from ingrav.foundation.storage.database.detections import DetectionRepository, ModelRunRepository
from ingrav.foundation.storage.database.records import RecordStore
from ingrav.foundation.storage.evidence import EvidenceRepository, EvidenceWriter, PathManager
from ingrav.foundation.video_source.manager import FramePacket
from ingrav.runtime.storage_config import DetectionsPolicy

LOGGER = logging.getLogger(__name__)

_ERROR_LIMIT = 300
DETECTION_ROLE = "detection"


class DetectionRecorder:
    """Persist model runs, detections and first-sighting evidence.

    ``events_only`` keeps detection rows for linked events; until the zone
    event lifecycle exists there is no record to link, so no detection rows
    are stored under that policy.  Evidence for a track's first sighting is
    written regardless of the detection policy, because it is operator-facing
    audit material rather than a model result.
    """

    def __init__(
        self,
        store: RecordStore,
        evidence_root: str | Path,
        *,
        detections_policy: DetectionsPolicy = "events_only",
        jpeg_quality: int = 90,
    ) -> None:
        self.store = store
        self.detections = DetectionRepository(store)
        self.model_runs = ModelRunRepository(store)
        self.evidence = EvidenceWriter(
            EvidenceRepository(store),
            PathManager(evidence_root),
            jpeg_quality=jpeg_quality,
        )
        self.detections_policy = detections_policy
        self._lock = threading.Lock()
        self._seen_tracks: set[tuple[str, int]] = set()
        self._run_ids: dict[str, str] = {}
        self._last_error: str | None = None

    def start_model_run(
        self,
        camera_id: str,
        *,
        model_id: str,
        backend: str,
        device: str | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> str | None:
        """Start one provenance row for a camera backend, fail-soft."""
        try:
            run = self.model_runs.start(
                model_id=model_id or backend,
                backend=backend,
                device=device,
                config=config,
            )
        except Exception as exc:
            self._warn("model run", camera_id, exc)
            return None
        with self._lock:
            self._run_ids[camera_id] = run.model_run_id
        return run.model_run_id

    def accept(
        self,
        camera_id: str,
        packet: FramePacket,
        tracked: Sequence[TrackedDetection],
    ) -> None:
        """Store accepted detections and one evidence crop per new track."""
        if not tracked:
            return
        with self._lock:
            try:
                self._accept_locked(camera_id, packet, tracked)
            except Exception as exc:  # fail soft: detection must keep running
                self._warn("detection persistence", camera_id, exc)

    def finish(self) -> None:
        """Close every started model run; safe to call twice."""
        with self._lock:
            run_ids = tuple(self._run_ids.values())
            self._run_ids.clear()
        for run_id in run_ids:
            try:
                self.model_runs.finish(run_id)
            except Exception as exc:  # pragma: no cover - shutdown best effort
                LOGGER.warning("model run finish failed: run=%s error=%s", run_id, exc)

    def health(self) -> dict[str, object]:
        """Counts for the health endpoint; no paths or plate text."""
        result: dict[str, object] = {
            "enabled": True,
            "detections_policy": self.detections_policy,
            "model_runs": len(self._run_ids),
        }
        try:
            result["detections"] = self.detections.count()
            result.update(self.store.health())
        except Exception as exc:
            result.update({"ok": False, "error": type(exc).__name__})
        return result

    # -- internals -----------------------------------------------------
    def _accept_locked(
        self,
        camera_id: str,
        packet: FramePacket,
        tracked: Sequence[TrackedDetection],
    ) -> None:
        when = packet.captured_wall
        run_id = self._run_ids.get(camera_id)
        for item in tracked:
            detection = item.detection
            if self.detections_policy == "all":
                self.detections.append(
                    class_name=detection.class_name,
                    camera_id=camera_id,
                    frame_id=packet.seq,
                    captured_at=when,
                    confidence=detection.conf,
                    box=_box(detection.box),
                    model_run_id=run_id,
                )
            key = (camera_id, item.track_id)
            if key in self._seen_tracks:
                continue
            self._seen_tracks.add(key)
            crop = _crop(
                packet.frame, detection.box.x0, detection.box.y0, detection.box.x1, detection.box.y1
            )
            if crop.size == 0:
                continue
            self.evidence.capture(
                record_id=None,
                camera_id=camera_id,
                role=DETECTION_ROLE,
                kind="first",
                image_bgr=crop,
                captured_at=when,
                name=f"{detection.class_name}_{item.track_id}_{packet.seq}",
                meta={
                    "track_id": item.track_id,
                    "class_name": detection.class_name,
                    "frame_seq": packet.seq,
                    "model_run_id": run_id,
                },
                class_name=detection.class_name,
            )

    def _warn(self, phase: str, camera_id: str, exc: BaseException) -> None:
        message = f"{phase}: {exc}"[:_ERROR_LIMIT]
        if message == self._last_error:
            return
        self._last_error = message
        LOGGER.error(
            "Detection storage failed: camera=%s phase=%s error=%s",
            camera_id,
            phase,
            message,
        )


def _box(rect: PRect) -> Box:
    return Box(
        x0=float(rect.x0),
        y0=float(rect.y0),
        x1=float(rect.x1),
        y1=float(rect.y1),
    )


def _crop(frame: Any, x0: int, y0: int, x1: int, y1: int) -> Any:
    height, width = frame.shape[:2]
    return frame[
        max(0, y0) : min(height, max(0, y1)),
        max(0, x0) : min(width, max(0, x1)),
    ]


__all__ = ["DETECTION_ROLE", "DetectionRecorder"]
