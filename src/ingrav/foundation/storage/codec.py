"""Narrow image-codec adapter for evidence.

This is the only storage file allowed to import OpenCV, and the import stays
inside the function so importing the storage package never loads a heavy
library.  Tests and non-image evidence use :func:`encode_jpeg` with
pre-encoded bytes instead.
"""

from __future__ import annotations

from typing import Any


def encode_jpeg(image_bgr: Any, *, quality: int = 90) -> tuple[bytes, int, int]:
    """Encode a BGR array as JPEG and return bytes, width and height."""
    if not 1 <= quality <= 100:
        raise ValueError("jpeg quality must be in [1, 100]")
    import cv2

    ok, buffer = cv2.imencode(
        ".jpg",
        image_bgr,
        [int(cv2.IMWRITE_JPEG_QUALITY), quality],
    )
    if not ok:
        raise ValueError("OpenCV could not encode the evidence image")
    height, width = int(image_bgr.shape[0]), int(image_bgr.shape[1])
    return buffer.tobytes(), width, height


__all__ = ["encode_jpeg"]
