"""OpenCV renderer for ROI, crop and detections."""

from __future__ import annotations

import pathlib
from collections.abc import Iterable
from typing import cast

import cv2

from ingrav.contracts.types import PRect
from ingrav.foundation.detection.types import Detection, DetectionResult, FrameImage, ROIConfig

_ROI_COLOUR = (70, 220, 110)
_CROP_COLOUR = (0, 170, 255)
_TEXT_COLOUR = (245, 248, 252)
_LABEL_BG = (10, 14, 20)
_CLASS_COLOURS = [
    (60, 200, 255),
    (255, 180, 70),
    (120, 230, 160),
    (235, 120, 235),
    (120, 170, 255),
    (255, 120, 120),
]


def _class_colour(class_name: str) -> tuple[int, int, int]:
    index = sum(ord(char) for char in class_name) % len(_CLASS_COLOURS)
    return _CLASS_COLOURS[index]


def _label(
    frame: FrameImage,
    text: str,
    origin: tuple[int, int],
    colour: tuple[int, int, int],
    *,
    scale: float = 0.5,
) -> None:
    x, y = origin
    (width, height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    cv2.rectangle(
        frame,
        (x - 3, y - height - 4),
        (x + width + 3, y + baseline - 2),
        _LABEL_BG,
        -1,
    )
    cv2.putText(
        frame,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        colour,
        1,
        cv2.LINE_AA,
    )


def draw_roi(
    frame: FrameImage,
    roi: ROIConfig,
    *,
    crop_box: PRect | None = None,
    thickness: int = 2,
) -> FrameImage:
    """Return a copy with the ROI zone and optional padded crop drawn."""
    output = frame.copy()
    height, width = output.shape[:2]
    zone = roi.to_pixels(width, height)
    cv2.rectangle(output, (zone.x0, zone.y0), (zone.x1, zone.y1), _ROI_COLOUR, thickness)
    if crop_box is not None:
        cv2.rectangle(
            output,
            (crop_box.x0, crop_box.y0),
            (crop_box.x1, crop_box.y1),
            _CROP_COLOUR,
            thickness,
        )
    return cast(FrameImage, output)


def draw_detections(frame: FrameImage, detections: Iterable[Detection]) -> FrameImage:
    """Draw full-frame detection boxes and labels on a copy."""
    output = frame.copy()
    for detection in detections:
        colour = _class_colour(detection.class_name)
        box = detection.box
        cv2.rectangle(output, (box.x0, box.y0), (box.x1, box.y1), colour, 2)
        label = f"{detection.class_name} {detection.conf:.2f}"
        _label(output, label, (box.x0, max(box.y0 - 6, 14)), colour)
    return cast(FrameImage, output)


def render_result(
    frame: FrameImage,
    roi: ROIConfig,
    result: DetectionResult,
    *,
    title: str | None = None,
) -> FrameImage:
    """Draw ROI, crop, detections and a header for one pipeline result."""
    output = draw_roi(frame, roi, crop_box=result.crop_box)
    output = draw_detections(output, result.detections)
    header = (
        f"{result.backend} | imgsz {result.imgsz} | {result.latency_ms:.1f} ms | {result.count} det"
    )
    if title:
        header = f"{title} | {header}"
    _label(output, header, (10, 26), _TEXT_COLOUR, scale=0.55)
    return output


def save_image(path: str | pathlib.Path, image: FrameImage) -> pathlib.Path:
    """Write an annotated image and return the path."""
    target = pathlib.Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(target), image):
        raise OSError(f"could not write image: {target}")
    return target
