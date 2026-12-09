"""JSON-friendly detection payloads shared by tools and future modules."""

from __future__ import annotations

from typing import Any

from ingrav.foundation.detection.types import Detection, DetectionResult


def detection_to_dict(detection: Detection) -> dict[str, Any]:
    """Serialise one full-frame detection without masks or raw model noise."""
    return {
        "class": detection.class_name,
        "class_id": detection.class_id,
        "raw_name": detection.raw_name,
        "conf": round(detection.conf, 4),
        "box": [detection.box.x0, detection.box.y0, detection.box.x1, detection.box.y1],
    }


def result_to_dict(result: DetectionResult) -> dict[str, Any]:
    """Serialise one frame result, including the crop that produced it."""
    return {
        "backend": result.backend,
        "latency_ms": round(result.latency_ms, 3),
        "imgsz": result.imgsz,
        "crop_box": [
            result.crop_box.x0,
            result.crop_box.y0,
            result.crop_box.x1,
            result.crop_box.y1,
        ],
        "count": result.count,
        "class_counts": result.class_counts,
        "detections": [detection_to_dict(item) for item in result.detections],
    }
