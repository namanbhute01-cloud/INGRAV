"""Multipart MJPEG response helper."""

from __future__ import annotations

from collections.abc import Iterator

from fastapi.responses import StreamingResponse

MJPEG_MEDIA_TYPE = "multipart/x-mixed-replace; boundary=frame"


def mjpeg_response(parts: Iterator[bytes]) -> StreamingResponse:
    """Wrap a byte-part iterator in the standard MJPEG response."""
    return StreamingResponse(
        parts,
        media_type=MJPEG_MEDIA_TYPE,
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
