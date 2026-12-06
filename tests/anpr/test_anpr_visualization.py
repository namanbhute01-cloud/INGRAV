"""Headless ANPR renderer tests."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from anpr_core.visualization import RenderPlate, render_anpr, save_image
from ingrav_contracts.types import PRect


def _frame(width: int = 320, height: int = 240) -> np.ndarray:
    return np.full((height, width, 3), 40, dtype=np.uint8)


def test_render_annotates_a_copy() -> None:
    frame = _frame()
    original = frame.copy()
    rendered = render_anpr(
        frame,
        roi=PRect(20, 20, 300, 220),
        search_boxes=[PRect(40, 50, 200, 150)],
        plates=[
            RenderPlate(
                box=PRect(80, 100, 180, 130),
                text="MH12AB1234",
                confidence=0.91,
                status="confirmed",
            )
        ],
        title="CAM_01",
    )
    assert rendered.shape == frame.shape
    assert rendered.dtype == np.uint8
    assert np.array_equal(frame, original)
    assert not np.array_equal(rendered, original)
    # The plate border is drawn in the confirmed colour at the box corner.
    assert tuple(rendered[100, 80]) != tuple(original[100, 80])


def test_render_plate_defaults_to_status_label() -> None:
    plate = RenderPlate(box=PRect(10, 10, 50, 30), text=None, confidence=0.4, status="unreadable")
    assert plate.label == "unreadable 0.40"
    assert not np.array_equal(render_anpr(_frame(), plates=[plate]), _frame())


def test_render_plate_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="positive area"):
        RenderPlate(box=PRect(10, 10, 10, 30), text=None, confidence=0.5)
    with pytest.raises(ValueError, match="confidence"):
        RenderPlate(box=PRect(1, 1, 20, 10), text=None, confidence=1.5)
    with pytest.raises(ValueError, match="status"):
        RenderPlate(box=PRect(1, 1, 20, 10), text=None, confidence=0.5, status=" ")
    with pytest.raises(ValueError, match="text"):
        RenderPlate(box=PRect(1, 1, 20, 10), text=" ", confidence=0.5)


def test_render_rejects_bad_frames() -> None:
    with pytest.raises(ValueError, match="H, W, 3"):
        render_anpr(np.zeros((10, 10), dtype=np.uint8))
    with pytest.raises(ValueError, match="uint8"):
        render_anpr(np.zeros((10, 10, 3), dtype=np.float32))


def test_save_image_creates_parents(tmp_path: Path) -> None:
    target = save_image(tmp_path / "nested" / "frame.jpg", _frame())
    assert target.is_file()
    assert cv2.imread(str(target)) is not None
