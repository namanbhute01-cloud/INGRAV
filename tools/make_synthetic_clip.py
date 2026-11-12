#!/usr/bin/env python3
"""Generate a deterministic synthetic truck clip for S1 preview testing."""

from __future__ import annotations

import argparse
import logging
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np

from industrial_vision.camera.stream import FrameImage

LOGGER = logging.getLogger("make_synthetic_clip")

DEFAULT_OUTPUT = Path("data/samples/sample.mp4")
DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720
DEFAULT_FPS = 20.0
DEFAULT_DURATION_S = 16.0
START_TIME = datetime(2026, 11, 12, 9, 0, 0, tzinfo=timezone.utc)


def _even(value: int) -> int:
    return value if value % 2 == 0 else value - 1


def render_frame(
    frame_index: int,
    total_frames: int,
    fps: float,
    width: int,
    height: int,
) -> FrameImage:
    """Render one deterministic scene frame (BGR)."""
    if total_frames <= 0:
        raise ValueError("total_frames must be > 0")
    if fps <= 0:
        raise ValueError("fps must be > 0")
    progress = frame_index / max(1, total_frames - 1)
    horizon = int(height * 0.42)

    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:horizon] = (64, 48, 38)
    frame[horizon:] = (43, 45, 48)

    # Sky gradient.
    for y in range(horizon):
        shade = y / max(1, horizon)
        frame[y, :] = (
            int(92 - 34 * shade),
            int(70 - 22 * shade),
            int(53 - 15 * shade),
        )

    cv2.circle(
        frame,
        (int(width * 0.82), int(height * 0.14)),
        max(8, int(width * 0.035)),
        (150, 190, 220),
        -1,
        cv2.LINE_AA,
    )

    # Distant fence / yard edge.
    cv2.line(
        frame,
        (0, horizon),
        (width, horizon),
        (88, 93, 98),
        max(1, height // 240),
    )
    for x in range(0, width, max(24, width // 24)):
        cv2.line(
            frame,
            (x, horizon),
            (x, horizon - int(height * 0.045)),
            (72, 77, 82),
            1,
        )

    # Road with a subtle gradient.
    for y in range(horizon, height):
        shade = (y - horizon) / max(1, height - horizon)
        frame[y, :] = (
            int(50 - 16 * shade),
            int(52 - 16 * shade),
            int(55 - 16 * shade),
        )

    # Moving lane dashes.
    lane_y = int(height * 0.87)
    dash_w = max(30, width // 22)
    gap = dash_w
    offset = int((progress * 8.0 % 1.0) * (dash_w + gap))
    for x in range(-(dash_w + gap) + offset, width + dash_w, dash_w + gap):
        cv2.rectangle(
            frame,
            (x, lane_y),
            (x + dash_w, lane_y + max(3, height // 150)),
            (145, 150, 150),
            -1,
        )

    truck_width = int(width * 0.30)
    truck_height = int(height * 0.20)
    truck_x = int(-0.32 * width + progress * 1.62 * width)
    ground_y = int(height * 0.78)
    _draw_truck(frame, truck_x, ground_y, truck_width, truck_height, progress)

    banner_color = (130, 220, 240)
    cv2.putText(
        frame,
        "SYNTHETIC VIDEO - ENGINEERING TEST",
        (max(12, width // 42), max(26, height // 22)),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.55, width / 1900),
        banner_color,
        1,
        cv2.LINE_AA,
    )
    stamp = (START_TIME + timedelta(seconds=frame_index / fps)).strftime("%Y-%m-%d %H:%M:%S UTC")
    cv2.putText(
        frame,
        stamp,
        (max(12, width // 42), max(52, height // 13)),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.48, width / 2200),
        (210, 215, 220),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"frame {frame_index + 1:04d} / {total_frames:04d}",
        (max(12, width // 42), height - max(18, height // 28)),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.48, width / 2200),
        (180, 188, 198),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"SIMULATED {fps:.0f} FPS",
        (width - int(width * 0.20), height - max(18, height // 28)),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.48, width / 2200),
        (180, 188, 198),
        1,
        cv2.LINE_AA,
    )
    return frame


def _draw_truck(
    frame: FrameImage,
    x: int,
    ground_y: int,
    width: int,
    height: int,
    progress: float,
) -> None:
    body_top = ground_y - height
    trailer_w = int(width * 0.70)
    cab_w = width - trailer_w
    wheel_r = max(8, height // 6)
    wheel_y = ground_y - wheel_r

    # Drop shadow.
    cv2.ellipse(
        frame,
        (x + width // 2, ground_y + max(2, height // 20)),
        (width // 2, max(4, height // 18)),
        0,
        0,
        360,
        (28, 29, 31),
        -1,
        cv2.LINE_AA,
    )

    # Trailer.
    cv2.rectangle(
        frame,
        (x, body_top),
        (x + trailer_w, ground_y - wheel_r),
        (196, 202, 208),
        -1,
        cv2.LINE_AA,
    )
    cv2.rectangle(
        frame,
        (x, body_top),
        (x + trailer_w, ground_y - wheel_r),
        (80, 88, 96),
        max(1, height // 44),
        cv2.LINE_AA,
    )
    # Side ribs.
    for rib in range(1, 5):
        rib_x = x + int(trailer_w * rib / 5)
        cv2.line(
            frame,
            (rib_x, body_top + 4),
            (rib_x, ground_y - wheel_r - 4),
            (150, 158, 166),
            1,
        )
    cv2.putText(
        frame,
        "CARGO",
        (x + int(trailer_w * 0.31), body_top + int(height * 0.46)),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.45, height / 150),
        (70, 78, 86),
        1,
        cv2.LINE_AA,
    )

    # Cab.
    cab_x = x + trailer_w
    cv2.rectangle(
        frame,
        (cab_x, body_top + int(height * 0.20)),
        (cab_x + cab_w, ground_y - wheel_r),
        (185, 110, 55),
        -1,
        cv2.LINE_AA,
    )
    cv2.rectangle(
        frame,
        (cab_x, body_top + int(height * 0.20)),
        (cab_x + cab_w, ground_y - wheel_r),
        (70, 80, 92),
        max(1, height // 44),
        cv2.LINE_AA,
    )
    window_margin = max(2, cab_w // 12)
    cv2.rectangle(
        frame,
        (cab_x + window_margin, body_top + int(height * 0.28)),
        (cab_x + cab_w - window_margin, body_top + int(height * 0.50)),
        (150, 190, 205),
        -1,
        cv2.LINE_AA,
    )

    # Wheels.
    for centre_x in (x + int(trailer_w * 0.20), x + int(trailer_w * 0.78), cab_x + cab_w // 2):
        cv2.circle(frame, (centre_x, wheel_y), wheel_r, (28, 30, 33), -1, cv2.LINE_AA)
        cv2.circle(
            frame, (centre_x, wheel_y), max(2, wheel_r // 2), (120, 125, 132), -1, cv2.LINE_AA
        )
        angle = progress * math.tau * 12.0
        spoke_x = int(centre_x + math.cos(angle) * wheel_r * 0.55)
        spoke_y = int(wheel_y + math.sin(angle) * wheel_r * 0.55)
        cv2.line(
            frame,
            (centre_x, wheel_y),
            (spoke_x, spoke_y),
            (185, 190, 195),
            max(1, wheel_r // 5),
            cv2.LINE_AA,
        )


def make_synthetic_clip(
    output: Path = DEFAULT_OUTPUT,
    *,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    fps: float = DEFAULT_FPS,
    duration_s: float = DEFAULT_DURATION_S,
) -> Path:
    """Write the deterministic clip and return its path."""
    width = _even(width)
    height = _even(height)
    if width < 160 or height < 120:
        raise ValueError("width must be >= 160 and height >= 120")
    if fps <= 0 or duration_s <= 0:
        raise ValueError("fps and duration_s must be > 0")

    total_frames = max(1, round(fps * duration_s))
    output = output.expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output),
        cv2.VideoWriter.fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"cannot create video file {output}")

    try:
        for index in range(total_frames):
            writer.write(render_frame(index, total_frames, fps, width, height))
    finally:
        writer.release()

    LOGGER.info(
        "Synthetic clip written: path=%s size=%dx%d fps=%.1f frames=%d duration=%.1fs",
        output,
        width,
        height,
        fps,
        total_frames,
        total_frames / fps,
    )
    return output


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS)
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION_S)
    return parser


def main() -> int:
    """Generate the clip from command-line options."""
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        make_synthetic_clip(
            args.output,
            width=args.width,
            height=args.height,
            fps=args.fps,
            duration_s=args.duration,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        LOGGER.error("Could not generate clip: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
