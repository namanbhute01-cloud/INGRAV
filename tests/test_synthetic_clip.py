"""Synthetic clip generator tests."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from tools.make_synthetic_clip import make_synthetic_clip, render_frame


def test_render_frame_is_deterministic() -> None:
    first = render_frame(5, 100, 20.0, 320, 180)
    second = render_frame(5, 100, 20.0, 320, 180)
    later = render_frame(6, 100, 20.0, 320, 180)
    assert first.shape == (180, 320, 3)
    assert np.array_equal(first, second)
    assert not np.array_equal(first, later)


def test_render_frame_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        render_frame(0, 0, 20.0, 320, 180)
    with pytest.raises(ValueError):
        render_frame(0, 10, 0.0, 320, 180)


def test_make_synthetic_clip_writes_readable_video(tmp_path: Path) -> None:
    output = tmp_path / "synthetic" / "clip.mp4"
    result = make_synthetic_clip(output, width=320, height=180, fps=10.0, duration_s=1.0)
    assert result == output
    assert output.is_file()
    assert output.stat().st_size > 1000

    capture = cv2.VideoCapture(str(output))
    try:
        assert capture.isOpened() is True
        assert capture.get(cv2.CAP_PROP_FPS) == pytest.approx(10.0)
        assert int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) == 320
        assert int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 180
        assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 10

        ok_first, first = capture.read()
        ok_second, second = capture.read()
        assert ok_first and ok_second
        assert first.shape == (180, 320, 3)
        assert not np.array_equal(first, second)
    finally:
        capture.release()


def test_make_synthetic_clip_rejects_invalid_size(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        make_synthetic_clip(tmp_path / "tiny.mp4", width=100, height=100)
