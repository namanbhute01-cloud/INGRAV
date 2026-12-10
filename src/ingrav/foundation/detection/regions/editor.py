"""Interactive OpenCV ROI editor for the standalone detection core.

The browser editor remains the primary operator UI.  This window is for local
experiments, benchmarks and machines that run Module 01 without the web layer.
"""

from __future__ import annotations

import contextlib
from typing import cast

import cv2

from ingrav.contracts.types import PRect
from ingrav.foundation.detection.preprocess.region import roi_from_pixels
from ingrav.foundation.detection.types import FrameImage, ROIConfig

_WINDOW = "Module 01 ROI editor"
_ROI_COLOUR = (70, 220, 110)
_TEXT_COLOUR = (245, 248, 252)
_BG_COLOUR = (10, 14, 20)
_INSTRUCTIONS = "Drag: draw zone   Enter: accept   R: reset   Esc: cancel"


def drag_rect(
    start: tuple[int, int], end: tuple[int, int], frame_w: int, frame_h: int
) -> PRect | None:
    """Build a clamped positive-area rectangle from a drag gesture.

    Returns ``None`` for a click without drag, which lets the editor ignore
    accidental single clicks instead of creating a zero-area ROI.
    """
    if frame_w <= 0 or frame_h <= 0:
        raise ValueError("frame dimensions must be > 0")
    x0 = min(max(start[0], 0), frame_w)
    y0 = min(max(start[1], 0), frame_h)
    x1 = min(max(end[0], 0), frame_w)
    y1 = min(max(end[1], 0), frame_h)
    left, right = sorted((x0, x1))
    top, bottom = sorted((y0, y1))
    if right <= left or bottom <= top:
        return None
    return PRect(left, top, right, bottom)


def _draw_editor(frame: FrameImage, box: PRect | None) -> FrameImage:
    output = frame.copy()
    height, width = output.shape[:2]
    if box is not None:
        cv2.rectangle(output, (box.x0, box.y0), (box.x1, box.y1), _ROI_COLOUR, 2)
        label = f"{box.w} x {box.h} px"
        (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(
            output,
            (12, 34),
            (18 + text_w, 40 + text_h + baseline),
            _BG_COLOUR,
            -1,
        )
        cv2.putText(
            output,
            label,
            (15, 38 + text_h),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            _TEXT_COLOUR,
            1,
            cv2.LINE_AA,
        )
    (text_w, text_h), baseline = cv2.getTextSize(_INSTRUCTIONS, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    cv2.rectangle(
        output,
        (8, height - text_h - baseline - 16),
        (16 + text_w, height - 4),
        _BG_COLOUR,
        -1,
    )
    cv2.putText(
        output,
        _INSTRUCTIONS,
        (12, height - text_h - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        _TEXT_COLOUR,
        1,
        cv2.LINE_AA,
    )
    if box is None:
        cv2.putText(
            output,
            f"frame {width} x {height}",
            (12, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            _TEXT_COLOUR,
            1,
            cv2.LINE_AA,
        )
    return cast(FrameImage, output)


def interactive_edit(
    frame: FrameImage,
    roi: ROIConfig | None = None,
    *,
    window: str = _WINDOW,
) -> ROIConfig | None:
    """Open an OpenCV window and let the user drag a new ROI.

    Returns ``None`` when the user cancels.  Raises :class:`RuntimeError` when
    OpenCV was built without GUI support or no display is available.
    """
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"expected a BGR image, got shape {frame.shape}")
    height, width = frame.shape[:2]
    initial = roi.to_pixels(width, height) if roi is not None else None
    state: dict[str, object] = {
        "start": None,
        "box": initial,
        "dragging": False,
    }

    try:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    except cv2.error as exc:  # pragma: no cover - depends on the display
        raise RuntimeError(
            "OpenCV GUI is unavailable; use the web ROI editor or pass --roi"
        ) from exc

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            state["start"] = (x, y)
            state["box"] = None
            state["dragging"] = True
        elif event == cv2.EVENT_MOUSEMOVE and state["dragging"]:
            start = state["start"]
            if isinstance(start, tuple):
                box = drag_rect(start, (x, y), width, height)
                state["box"] = box
        elif event == cv2.EVENT_LBUTTONUP:
            start = state["start"]
            state["dragging"] = False
            if isinstance(start, tuple):
                state["box"] = drag_rect(start, (x, y), width, height)

    cv2.setMouseCallback(window, on_mouse)
    accepted = False
    try:
        while True:
            box = state["box"]
            display = _draw_editor(frame, box if isinstance(box, PRect) else None)
            try:
                cv2.imshow(window, display)
                key = cv2.waitKey(20) & 0xFF
            except cv2.error as exc:  # pragma: no cover - window closed by the WM
                raise RuntimeError("OpenCV GUI closed unexpectedly") from exc
            if key in (13, 10):
                if isinstance(box, PRect) and box.w > 0 and box.h > 0:
                    accepted = True
                    break
            elif key == 27:
                break
            elif key in (ord("r"), ord("R")):
                state["box"] = initial
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        with contextlib.suppress(cv2.error):
            cv2.destroyWindow(window)

    if not accepted:
        return None
    box = state["box"]
    assert isinstance(box, PRect)
    return roi_from_pixels(box, width, height)
