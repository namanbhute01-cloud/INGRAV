"""Latency, memory and CPU helpers for the Module 02 benchmark.

These are deliberately small and dependency-light: NumPy for percentiles and
``psutil`` (already a main dependency) for process facts.  No model runtime is
imported here.
"""

from __future__ import annotations

import math
import platform as platform_module
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np

try:  # keep the pure stats importable even if psutil is unavailable
    import psutil
except ImportError:  # pragma: no cover - declared main dependency
    psutil = None


@dataclass(frozen=True, slots=True)
class LatencyStats:
    """Summary of per-stage latencies in milliseconds."""

    count: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    min_ms: float
    max_ms: float

    @classmethod
    def from_samples(cls, samples: list[float]) -> LatencyStats:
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
        return 1000.0 / self.mean_ms if self.mean_ms > 0 else 0.0

    def as_dict(self) -> dict[str, float | int]:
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
    """Current process resident set size in MiB, when measurable."""
    if psutil is None:
        return None
    try:
        return float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)
    except Exception:  # pragma: no cover - process races / restricted platforms
        return None


def peak_rss_mb() -> float | None:
    """Peak resident set size for this process, when measurable."""
    if psutil is not None:
        try:
            memory = psutil.Process().memory_info()
            peak = getattr(memory, "peak_wset", None)
            if peak is not None:
                return float(peak) / (1024.0 * 1024.0)
        except Exception:  # pragma: no cover
            pass
    if sys.platform.startswith("linux") or sys.platform == "darwin":
        try:
            import resource

            usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
            return float(usage) / divisor
        except (ImportError, OSError):  # pragma: no cover - non-POSIX
            return None
    return None


def cpu_seconds() -> tuple[float, float] | None:
    """Process user and system CPU seconds, when measurable."""
    if psutil is None:
        return None
    try:
        times = psutil.Process().cpu_times()
        return float(times.user), float(times.system)
    except Exception:  # pragma: no cover
        return None


def cpu_cores_mean(
    start: tuple[float, float] | None,
    end: tuple[float, float] | None,
    wall_seconds: float,
) -> float | None:
    """Average CPU cores used between two :func:`cpu_seconds` samples."""
    if start is None or end is None or wall_seconds <= 0:
        return None
    used = (end[0] - start[0]) + (end[1] - start[1])
    return max(0.0, used / wall_seconds)


def hardware_summary() -> dict[str, Any]:
    """Collect stable machine facts for the report header."""
    memory_total = None
    cpu_logical = None
    cpu_physical = None
    if psutil is not None:
        try:
            memory_total = round(psutil.virtual_memory().total / (1024.0**3), 1)
            cpu_logical = psutil.cpu_count(logical=True)
            cpu_physical = psutil.cpu_count(logical=False)
        except Exception:  # pragma: no cover
            pass
    return {
        "platform": platform_module.platform(),
        "machine": platform_module.machine(),
        "processor": platform_module.processor() or platform_module.machine(),
        "python": platform_module.python_version(),
        "cpu_count_logical": cpu_logical,
        "cpu_count_physical": cpu_physical,
        "ram_total_gb": memory_total,
    }


def finite_or_zero(value: float) -> float:
    """Guard against NaN/Inf in report tables."""
    return value if math.isfinite(value) else 0.0
