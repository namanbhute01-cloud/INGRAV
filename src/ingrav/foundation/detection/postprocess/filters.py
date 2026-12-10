"""Post-detection filters shared by services and evaluation.

Backends may return objects the operator does not monitor.  Filtering is kept
here, after coordinates are mapped, so every consumer applies the same policy.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from ingrav.foundation.detection.types import Detection


def filter_detections(
    detections: Iterable[Detection],
    *,
    classes: Sequence[str] | None = None,
    min_conf: float = 0.0,
    min_box_px: int = 0,
) -> tuple[Detection, ...]:
    """Keep detections matching the class, confidence and box-size policy."""
    if not 0.0 <= min_conf <= 1.0:
        raise ValueError("min_conf must be in [0, 1]")
    if min_box_px < 0:
        raise ValueError("min_box_px must be >= 0")
    wanted = {name.strip().lower() for name in (classes or ()) if name.strip()}
    kept: list[Detection] = []
    for detection in detections:
        if detection.conf < min_conf:
            continue
        if wanted and detection.class_name not in wanted:
            continue
        if detection.box.w < min_box_px or detection.box.h < min_box_px:
            continue
        kept.append(detection)
    return tuple(kept)


__all__ = ["filter_detections"]
