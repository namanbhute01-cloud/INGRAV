"""Narrow image-codec adapter for evidence.

This is the only storage file allowed to import OpenCV, and the import stays
inside the function so importing the storage package never loads a heavy
library.  Tests and non-image evidence use :func:`encode_image` with
pre-encoded bytes instead.
"""

from __future__ import annotations

from typing import Any


def encode_image(
    image_bgr: Any,
    *,
    image_format: str = "jpg",
    quality: int = 90,
) -> tuple[bytes, int, int]:
    """Encode a BGR array as JPEG/PNG and return bytes, width and height."""
    if image_format not in {"jpg", "png"}:
        raise ValueError("image_format must be 'jpg' or 'png'")
    if not 1 <= quality <= 100:
        raise ValueError("image quality must be in [1, 100]")
    import cv2

    suffix = f".{image_format}"
    params = [int(cv2.IMWRITE_JPEG_QUALITY), quality] if image_format == "jpg" else []
    ok, buffer = cv2.imencode(suffix, image_bgr, params)
    if not ok:
        raise ValueError("OpenCV could not encode the evidence image")
    height, width = int(image_bgr.shape[0]), int(image_bgr.shape[1])
    return buffer.tobytes(), width, height


def encode_jpeg(image_bgr: Any, *, quality: int = 90) -> tuple[bytes, int, int]:
    """Encode a BGR array as JPEG and return bytes, width and height."""
    return encode_image(image_bgr, image_format="jpg", quality=quality)


def sharpness(image_bgr: Any) -> float:
    """Variance of the Laplacian; a larger value means a sharper crop."""
    import cv2

    height, width = image_bgr.shape[:2]
    if height <= 0 or width <= 0:
        return 0.0
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


__all__ = ["encode_image", "encode_jpeg", "sharpness"]
