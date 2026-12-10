"""Supervised worker threads with bounded restart back-off.

This is deliberately small: it starts named workers, records their state and
heartbeat, restarts a worker that returns or raises unexpectedly, and stops all
workers in order.  It does not own cameras or models.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

LOGGER = logging.getLogger(__name__)

WorkerTarget = Callable[[threading.Event], None]
DEFAULT_BACKOFF_S: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0, 30.0)


@dataclass(frozen=True, slots=True)
class WorkerSpec:
    """One supervised worker definition."""

    name: str
    target: WorkerTarget
    restart: bool = True


@dataclass(frozen=True, slots=True)
class WorkerHealth:
    """Last known state of one worker."""

    name: str
    state: str
    restarts: int
    last_heartbeat_s: float | None
    last_error: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "restarts": self.restarts,
            "last_heartbeat_s": (
                round(self.last_heartbeat_s, 3) if self.last_heartbeat_s is not None else None
            ),
            "last_error": self.last_error,
        }


class Supervisor:
    """Run named workers and expose their health."""

    def __init__(self, *, backoff_s: Iterable[float] = DEFAULT_BACKOFF_S) -> None:
        values = tuple(backoff_s)
        if not values or any(value <= 0 for value in values):
            raise ValueError("backoff_s must contain positive values")
        self._backoff = values
        self._specs: list[WorkerSpec] = []
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._threads: dict[str, threading.Thread] = {}
        self._states: dict[str, str] = {}
        self._restarts: dict[str, int] = {}
        self._errors: dict[str, str | None] = {}
        self._heartbeats: dict[str, float] = {}
        self._started = False

    def add(self, name: str, target: WorkerTarget, *, restart: bool = True) -> None:
        """Register one worker before :meth:`start`."""
        if not name:
            raise ValueError("worker name must not be empty")
        if any(spec.name == name for spec in self._specs):
            raise ValueError(f"duplicate worker {name!r}")
        self._specs.append(WorkerSpec(name=name, target=target, restart=restart))
        self._states[name] = "stopped"
        self._restarts[name] = 0
        self._errors[name] = None

    def start(self) -> None:
        """Start every registered worker once."""
        if self._started:
            raise RuntimeError("supervisor already started")
        self._started = True
        for spec in self._specs:
            thread = threading.Thread(
                target=self._run,
                args=(spec,),
                name=f"ingrav-{spec.name}",
                daemon=True,
            )
            self._threads[spec.name] = thread
            thread.start()

    def _run(self, spec: WorkerSpec) -> None:
        attempt = 0
        while not self._stop.is_set():
            with self._lock:
                self._states[spec.name] = "running"
            try:
                spec.target(self._stop)
            except Exception as exc:
                with self._lock:
                    self._errors[spec.name] = f"{type(exc).__name__}: {exc}"
                LOGGER.exception("worker crashed: %s", spec.name)
            if self._stop.is_set() or not spec.restart:
                break
            attempt += 1
            with self._lock:
                self._states[spec.name] = "restarting"
                self._restarts[spec.name] = attempt
            delay = self._backoff[min(attempt - 1, len(self._backoff) - 1)]
            self._stop.wait(delay)
        with self._lock:
            self._states[spec.name] = "stopped"

    def beat(self, name: str) -> None:
        """Record a heartbeat for a running worker."""
        with self._lock:
            if name not in self._states:
                raise KeyError(f"unknown worker {name!r}")
            self._heartbeats[name] = time.monotonic()

    def stop(self, *, timeout_s: float = 5.0) -> None:
        """Signal every worker and join for at most *timeout_s* each."""
        self._stop.set()
        for thread in self._threads.values():
            thread.join(timeout=timeout_s)

    def health(self) -> dict[str, dict[str, Any]]:
        """Return one health record per worker."""
        with self._lock:
            return {
                spec.name: WorkerHealth(
                    name=spec.name,
                    state=self._states[spec.name],
                    restarts=self._restarts[spec.name],
                    last_heartbeat_s=(
                        time.monotonic() - self._heartbeats[spec.name]
                        if spec.name in self._heartbeats
                        else None
                    ),
                    last_error=self._errors[spec.name],
                ).to_dict()
                for spec in self._specs
            }

    def stalled(self, *, timeout_s: float) -> tuple[str, ...]:
        """Names of running workers whose last heartbeat is older than the timeout."""
        now = time.monotonic()
        with self._lock:
            return tuple(
                spec.name
                for spec in self._specs
                if self._states[spec.name] == "running"
                and (
                    spec.name in self._heartbeats and now - self._heartbeats[spec.name] > timeout_s
                )
            )


__all__ = ["DEFAULT_BACKOFF_S", "Supervisor", "WorkerHealth", "WorkerSpec", "WorkerTarget"]
