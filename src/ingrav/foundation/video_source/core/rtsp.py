"""RTSP camera source with credential-safe logging."""

from __future__ import annotations

from typing import Literal
from urllib.parse import urlsplit

from ingrav.foundation.video_source.core.source import OpenCVVideoSource


class RTSPSource(OpenCVVideoSource):
    """RTSP/RTSP-over-TLS camera with credential masking in logs."""

    def __init__(
        self,
        url: str,
        *,
        transport: Literal["tcp", "udp"] = "tcp",
        stall_timeout_s: float = 5.0,
    ) -> None:
        if transport not in {"tcp", "udp"}:
            raise ValueError("transport must be 'tcp' or 'udp'")
        parts = urlsplit(url)
        if parts.scheme not in {"rtsp", "rtsps"} or not parts.netloc:
            raise ValueError("RTSP source must be an rtsp:// or rtsps:// URL")
        super().__init__(
            url,
            kind="rtsp",
            rtsp_transport=transport,
            stall_timeout_s=stall_timeout_s,
        )
