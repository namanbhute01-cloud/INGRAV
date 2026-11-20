"""Latency, memory and CPU statistics for the Module 01 benchmark."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass

import numpy as np

try:  # psutil is a main dependency, but keep the pure stats importable without it.
    import psutil
except ImportError:  # pragma: no cover - dependency is declared in pyproject
    psutil = None


@dataclass(frozen=True, slots=True)
class LatencyStats:
    """Summary of per-frame inference latencies in milliseconds."""

    count: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    min_ms: float
    max_ms: float

    @classmethod
    def from_samples(cls, samples: list[float]) -> LatencyStats:
        """Build stats from a non-empty list of millisecond measurements."""
        if not samples:
            return cls(0, 0.0, 0.0, 0.0, 0.0, 0.0)
        values = np.asarray(samples, dtype=np.float64)
        return cls(
            count=len(samples),
            mean_ms=float(values.mean()),
            p50_ms=float(np.percentile(values, 50)),
            p95_ms=float(np.percentile(values, 95)),
            min_ms=float(min(samples)),
            max_ms=float(max(samples)),
        )

    @property
    def fps(self) -> float:
        """Throughput implied by the mean latency."""
        return 1000.0 / self.mean_ms if self.mean_ms > 0 else 0.0

    def as_dict(self) -> dict[str, float | int]:
        """JSON-friendly representation."""
        return {
            "count": self.count,
            "mean_ms": round(self.mean_ms, 2),
            "p50_ms": round(self.p50_ms, 2),
            "p95_ms": round(self.p95_ms, 2),
            "min_ms": round(self.min_ms, 2),
            "max_ms": round(self.max_ms, 2),
            "fps": round(self.fps, 2),
        }


def rss_mb() -> float | None:
    """Current process resident set size in MiB, when psutil is available."""
    if psutil is None:
        return None
    try:
        return float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)
    except Exception:  # pragma: no cover - platform/process races
        return None


def peak_rss_mb() -> float | None:
    """Peak resident set size for this process, in MiB when measurable."""
    if psutil is not None:
        try:
            memory = psutil.Process().memory_info()
            peak = getattr(memory, "peak_wset", None)
            if peak is not None:
                return float(peak) / (1024.0 * 1024.0)
        except Exception:  # pragma: no cover - platform/process races
            pass
    if sys.platform.startswith("linux") or sys.platform == "darwin":
        try:
            import resource

            usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            # Linux reports KiB; macOS reports bytes.
            divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
            return float(usage) / divisor
        except (ImportError, OSError):  # pragma: no cover - non-POSIX
            return None
    return None


def cpu_seconds() -> tuple[float, float] | None:
    """Process user and system CPU seconds, when psutil is available."""
    if psutil is None:
        return None
    try:
        times = psutil.Process().cpu_times()
        return float(times.user), float(times.system)
    except Exception:  # pragma: no cover - platform/process races
        return None


def finite_or_zero(value: float) -> float:
    """Guard against NaN/Inf in report tables."""
    return value if math.isfinite(value) else 0.0
