"""Compose Module 01 video reads into Module 02 benchmark samples.

This adapter lives in the application layer so the detection foundation never
imports the video-source foundation.  It is shared by the CLI and validation
tools.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ingrav.foundation.detection.evaluation.runner import BenchmarkSample
from ingrav.foundation.video_source.core import SourceKind, VideoSourceError, open_source


def load_video_samples(
    source: str | int,
    *,
    count: int = 5,
    scenario: str | None = None,
    kind: SourceKind = "auto",
) -> list[BenchmarkSample]:
    """Sample frames evenly across a recorded clip.

    All backends receive these same decoded frames.  When the container does
    not report a frame count, the first ``count`` frames are used.
    """
    if count <= 0:
        raise ValueError("count must be > 0")
    label = scenario or (f"webcam{source}" if isinstance(source, int) else Path(source).stem)
    wanted = count
    selected: list[BenchmarkSample] = []
    with open_source(source, kind=kind) as video:
        total = video.frame_count
        if total > 0:
            wanted = min(count, total)
            indices = sorted(set(np.linspace(0, total - 1, num=wanted, dtype=int).tolist()))
            targets = set(indices)
            last = indices[-1]
        else:
            targets = set(range(count))
            last = count - 1
        while True:
            packet = video.read()
            if packet is None:
                break
            if packet.index in targets:
                selected.append(
                    BenchmarkSample(
                        scenario=label,
                        label=f"{label}#{packet.index}",
                        image=packet.image,
                        media_time_s=packet.media_time_s,
                    )
                )
            if packet.index >= last:
                break
    if not selected:
        raise VideoSourceError(f"no frames could be read from {source!r}")
    return selected


__all__ = ["load_video_samples"]
