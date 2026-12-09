"""Headless ANPR visualisation: ROI, search regions, plate boxes and status."""

from __future__ import annotations

import pathlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from ingrav.contracts.types import PRect

FrameImage = NDArray[np.uint8]

_ROI_COLOUR = (70, 220, 110)
_SEARCH_COLOUR = (0, 170, 255)
_TEXT_COLOUR = (245, 248, 252)
_LABEL_BG = (10, 14, 20)
_STATUS_COLOURS = {
    "detected": (60, 200, 255),
    "provisional": (0, 190, 255),
    "confirmed": (90, 220, 120),
    "unreadable": (120, 120, 230),
    "manual": (220, 140, 255),
}


@dataclass(frozen=True, slots=True)
class RenderPlate:
    """One plate box plus the text/status to draw beside it."""

    box: PRect
    text: str | None
    confidence: float
    status: str = "detected"

    def __post_init__(self) -> None:
        if self.box.w <= 0 or self.box.h <= 0:
            raise ValueError("render plate box must have positive area")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("render plate confidence must be in [0, 1]")
        if not self.status.strip():
            raise ValueError("render plate status must not be empty")
        if self.text is not None and not self.text.strip():
            raise ValueError("render plate text must be non-empty or None")

    @property
    def colour(self) -> tuple[int, int, int]:
        return _STATUS_COLOURS.get(self.status, _STATUS_COLOURS["detected"])

    @property
    def label(self) -> str:
        if self.text:
            return f"{self.text} {self.confidence:.2f}"
        return f"{self.status} {self.confidence:.2f}"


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
    top = max(0, y - height - 4)
    cv2.rectangle(frame, (x - 3, top), (x + width + 3, y + baseline - 2), _LABEL_BG, -1)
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


def render_anpr(
    frame_bgr: FrameImage,
    *,
    roi: PRect | None = None,
    search_boxes: Sequence[PRect] = (),
    plates: Sequence[RenderPlate] = (),
    title: str | None = None,
) -> FrameImage:
    """Return an annotated copy without writing any file."""
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError(f"frame must be (H, W, 3), got {frame_bgr.shape}")
    if frame_bgr.dtype != np.uint8:
        raise ValueError(f"frame must be uint8, got {frame_bgr.dtype}")

    output = frame_bgr.copy()
    if roi is not None:
        cv2.rectangle(
            output,
            (roi.x0, roi.y0),
            (roi.x1, roi.y1),
            _ROI_COLOUR,
            2,
        )
    for box in search_boxes:
        cv2.rectangle(output, (box.x0, box.y0), (box.x1, box.y1), _SEARCH_COLOUR, 1)
    for plate in plates:
        cv2.rectangle(
            output,
            (plate.box.x0, plate.box.y0),
            (plate.box.x1, plate.box.y1),
            plate.colour,
            2,
        )
        _label(
            output,
            plate.label,
            (plate.box.x0, max(plate.box.y0 - 6, 14)),
            plate.colour,
        )
    if title:
        _label(output, title, (10, 26), _TEXT_COLOUR, scale=0.55)
    return cast(FrameImage, output)


def save_image(path: str | pathlib.Path, image: FrameImage) -> pathlib.Path:
    """Write an annotated image and return the path."""
    target = pathlib.Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(target), image):
        raise OSError(f"could not write image: {target}")
    return target
