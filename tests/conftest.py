"""Shared test fixtures."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest


def write_test_clip(
    path: Path,
    *,
    frames: int = 30,
    fps: float = 10.0,
    width: int = 320,
    height: int = 240,
) -> Path:
    """Write a small deterministic clip for camera and web tests."""
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter.fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"cannot create test clip at {path}")
    try:
        for index in range(frames):
            frame = np.full((height, width, 3), 35, dtype=np.uint8)
            cv2.rectangle(
                frame,
                (10 + index * 4, height // 2 - 25),
                (90 + index * 4, height // 2 + 25),
                (70, 170, 230),
                -1,
            )
            cv2.putText(
                frame,
                f"frame {index}",
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (235, 235, 235),
                1,
                cv2.LINE_AA,
            )
            writer.write(frame)
    finally:
        writer.release()
    return path


@pytest.fixture(scope="session")
def sample_clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A short, real MP4 that OpenCV can decode."""
    path = tmp_path_factory.mktemp("clips") / "test.mp4"
    return write_test_clip(path)
