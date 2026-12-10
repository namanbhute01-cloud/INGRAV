"""Frame sampling and optional motion gate.

The gate is pure: it takes an image and a monotonic timestamp and returns a
decision.  It never calls the clock itself, so tests and replay tools control
time.  Motion checking is a cheap downscaled absolute difference; it is only
used when the tracker has no active track (the caller passes ``busy=False``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ingrav.foundation.detection.types import FrameImage

GateReason = Literal["sampled", "motion", "keepalive", "first"]


@dataclass(frozen=True, slots=True)
class GatePolicy:
    """Sampling and motion thresholds for one camera."""

    every_n: int = 1
    target_fps: float | None = None
    motion_min_pct: float = 0.0
    keepalive_s: float = 5.0
    pixel_delta: int = 18

    def __post_init__(self) -> None:
        if self.every_n < 1:
            raise ValueError("every_n must be >= 1")
        if self.target_fps is not None and self.target_fps <= 0:
            raise ValueError("target_fps must be > 0")
        if not 0.0 <= self.motion_min_pct <= 1.0:
            raise ValueError("motion_min_pct must be in [0, 1]")
        if self.keepalive_s < 0:
            raise ValueError("keepalive_s must be >= 0")


@dataclass(frozen=True, slots=True)
class GateDecision:
    """Whether this frame should be processed, and why."""

    process: bool
    reason: GateReason | None = None


class FrameGate:
    """Stateful sampler over a stream of frames."""

    def __init__(self, policy: GatePolicy | None = None) -> None:
        self.policy = policy or GatePolicy()
        self._frames = 0
        self._last_processed_s: float | None = None
        self._last_kept_s: float | None = None
        self._previous: np.ndarray | None = None
        self.checked = 0
        self.skipped = 0

    def update(self, image: FrameImage, *, now_s: float, busy: bool = False) -> GateDecision:
        """Return the decision for one frame.

        ``busy=True`` means at least one track is active, so the motion gate is
        bypassed and the frame is processed on the sampling schedule.
        """
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("expected a BGR image")
        if now_s < 0:
            raise ValueError("now_s must be >= 0")
        self._frames += 1
        first = self._last_kept_s is None
        sampled = self._sampled(now_s)
        if not sampled and not first:
            self.skipped += 1
            return GateDecision(False)

        if first:
            decision = GateDecision(True, "first")
        elif busy or self.policy.motion_min_pct <= 0.0:
            decision = GateDecision(True, "sampled")
        else:
            elapsed = math.inf if self._last_kept_s is None else now_s - self._last_kept_s
            if elapsed >= self.policy.keepalive_s:
                decision = GateDecision(True, "keepalive")
            elif self._has_motion(image):
                decision = GateDecision(True, "motion")
            else:
                self.skipped += 1
                return GateDecision(False)

        self._remember(image)
        self._last_kept_s = now_s
        self.checked += 1
        return decision

    def _sampled(self, now_s: float) -> bool:
        if (self._frames - 1) % self.policy.every_n != 0:
            return False
        if self.policy.target_fps is None or self._last_processed_s is None:
            self._last_processed_s = now_s
            return True
        interval = 1.0 / self.policy.target_fps
        if now_s - self._last_processed_s + 1e-9 < interval:
            return False
        self._last_processed_s = now_s
        return True

    def _has_motion(self, image: FrameImage) -> bool:
        previous = self._previous
        width = image.shape[1]
        stride = max(1, math.ceil(width / 160))
        small = image[::stride, ::stride].astype(np.int16)
        gray = small.mean(axis=2)
        if previous is None or previous.shape != gray.shape:
            self._previous = gray.astype(np.int16)
            return True
        delta = np.abs(gray - previous)
        changed = int(np.count_nonzero(delta >= self.policy.pixel_delta))
        total = int(delta.size) or 1
        self._previous = gray.astype(np.int16)
        return changed / total >= self.policy.motion_min_pct

    def _remember(self, image: FrameImage) -> None:
        stride = max(1, math.ceil(image.shape[1] / 160))
        self._previous = image[::stride, ::stride].astype(np.int16).mean(axis=2).astype(np.int16)


__all__ = ["FrameGate", "GateDecision", "GatePolicy", "GateReason"]
