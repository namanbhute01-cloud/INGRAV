"""Bounded background uploader for the permanent Drive archive.

The worker is intentionally separate from inference, camera readers and the
detection storage worker.  It owns no camera state and never raises into the
live path: a Drive outage leaves evidence on local disk and the outbox in
``pending``/``retry`` until the next attempt.

One cycle:

1. recover expired upload leases and fail retry rows with no attempts left;
2. backfill ``stored`` detection evidence that predates the archive feature;
3. preflight the Drive account and root folder (no rows are claimed until it
   passes, so setup failures do not burn attempts);
4. delete local files whose remote copies are already verified;
5. claim a small batch with a lease and process each file through
   :class:`~ingrav.foundation.storage.archive.service.ArchiveService`.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Sequence
from datetime import datetime, timedelta

from ingrav.contracts.archive import ArchiveRecord, ArchiveStatus
from ingrav.foundation.storage.archive.outbox import ArchiveOutbox
from ingrav.foundation.storage.archive.service import ArchiveService
from ingrav.foundation.storage.database.records import utc_now

LOGGER = logging.getLogger(__name__)

_ERROR_LIMIT = 500


class DriveArchiveWorker:
    """Run the archive outbox on a small daemon thread."""

    def __init__(
        self,
        service: ArchiveService,
        outbox: ArchiveOutbox,
        *,
        interval_s: float = 10.0,
        batch_size: int = 5,
        max_attempts: int = 12,
        lease_s: float = 300.0,
        preflight_interval_s: float = 300.0,
        backfill_batch_size: int = 500,
    ) -> None:
        if interval_s <= 0:
            raise ValueError("interval_s must be > 0")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if lease_s <= 0:
            raise ValueError("lease_s must be > 0")
        if preflight_interval_s <= 0:
            raise ValueError("preflight_interval_s must be > 0")
        if backfill_batch_size < 1:
            raise ValueError("backfill_batch_size must be >= 1")
        self.service = service
        self.outbox = outbox
        self.interval_s = interval_s
        self.batch_size = batch_size
        self.max_attempts = max_attempts
        self.lease_s = lease_s
        self.preflight_interval_s = preflight_interval_s
        self.backfill_batch_size = backfill_batch_size
        self._stop = threading.Event()
        self._done = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._preflight_ok = False
        self._preflight_error: str | None = None
        self._last_preflight_monotonic = 0.0
        self._backfill_done = False
        self._cycles = 0
        self._processed = 0
        self._failed = 0
        self._last_error: str | None = None

    # -- lifecycle -----------------------------------------------------
    def start(self) -> None:
        """Start the daemon thread once."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._done.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="drive-archive",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        """Ask the worker to stop and wait for the current file to finish."""
        self._stop.set()
        thread = self._thread
        if thread is None:
            return
        if thread.is_alive():
            thread.join(timeout=timeout)
        if thread.is_alive():
            # Never start a second uploader over a connection that is still in
            # use; the daemon exits after its current Drive call completes.
            LOGGER.warning(
                "Drive archive worker still stopping after %.1fs; "
                "the current upload will finish and the lease recovers it",
                timeout,
            )
            return
        self._thread = None

    @property
    def running(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                try:
                    self.run_once()
                except Exception as exc:  # fail soft: keep the worker alive
                    self._record_error("cycle", exc)
                    LOGGER.error("Drive archive cycle failed: %s", exc)
                if self._stop.wait(self.interval_s):
                    break
        finally:
            self._done.set()

    # -- one cycle -----------------------------------------------------
    def run_once(self, *, now: datetime | None = None) -> int:
        """Process at most one batch; return the number of rows attempted."""
        when = now or utc_now()
        with self._lock:
            self._cycles += 1
        self.outbox.recover_stale(now=when)
        self.outbox.fail_exhausted(max_attempts=self.max_attempts, now=when)
        if not self._backfill_done:
            queued = self.outbox.enqueue_missing(
                limit=self.backfill_batch_size,
                now=when,
            )
            if queued < self.backfill_batch_size:
                self._backfill_done = True
        if not self._preflight(now=when):
            return 0
        try:
            self.service.cleanup_verified(limit=self.batch_size, now=when)
        except Exception as exc:  # cleanup must not block new uploads
            self._record_error("cleanup", exc)
            LOGGER.warning("Drive archive local cleanup failed: %s", exc)

        claimed = self.outbox.claim(
            limit=self.batch_size,
            lease_s=self.lease_s,
            max_attempts=self.max_attempts,
            now=when,
        )
        processed = 0
        for index, record in enumerate(claimed):
            try:
                outcome = self.service.process(record, now=when)
            except Exception as exc:  # unexpected: return the row to retry
                self._record_error("process", exc)
                LOGGER.error("Drive archive failed: evidence=%s error=%s", record.evidence_id, exc)
                try:
                    self.outbox.mark_retry(
                        record.evidence_id,
                        error=f"{type(exc).__name__}: {exc}",
                        next_attempt_at=when + self._backoff(record.attempts),
                        now=when,
                    )
                except Exception as state_exc:  # pragma: no cover - DB failure
                    self._record_error("state", state_exc)
                continue
            processed += 1
            with self._lock:
                self._processed += 1
                if outcome.status is ArchiveStatus.FAILED:
                    self._failed += 1
            if outcome.auth_error:
                self._preflight_ok = False
                self._preflight_error = outcome.error
                self._release_unprocessed(claimed[index + 1 :], now=when)
                break
        return processed

    def _preflight(self, *, now: datetime) -> bool:
        if self._preflight_ok and (
            time.monotonic() - self._last_preflight_monotonic < self.preflight_interval_s
        ):
            return True
        try:
            self.service.preflight()
        except Exception as exc:
            self._preflight_ok = False
            self._preflight_error = f"{type(exc).__name__}: {exc}"[:_ERROR_LIMIT]
            self._last_preflight_monotonic = time.monotonic()
            LOGGER.warning("Drive archive preflight failed: %s", exc)
            return False
        self._preflight_ok = True
        self._preflight_error = None
        self._last_preflight_monotonic = time.monotonic()
        return True

    def _release_unprocessed(
        self,
        records: Sequence[ArchiveRecord],
        *,
        now: datetime,
    ) -> None:
        for item in records:
            try:
                self.outbox.release(
                    item.evidence_id,
                    error="uploader paused after authentication failure",
                    next_attempt_at=now,
                    now=now,
                )
            except Exception as exc:  # pragma: no cover - DB failure
                self._record_error("release", exc)

    def _backoff(self, attempts: int) -> timedelta:
        base = self.service.backoff_base_s
        maximum = self.service.backoff_max_s
        exponent = max(0, min(int(attempts) - 1, 20))
        return timedelta(seconds=min(base * (2**exponent), maximum))

    def _record_error(self, phase: str, exc: BaseException) -> None:
        with self._lock:
            self._last_error = f"{phase}: {type(exc).__name__}: {exc}"[:_ERROR_LIMIT]

    # -- health --------------------------------------------------------
    def health(self) -> dict[str, object]:
        """Counts for the engine health payload; no Drive paths or credentials."""
        with self._lock:
            cycles = self._cycles
            processed = self._processed
            failed = self._failed
            last_error = self._last_error
            preflight_ok = self._preflight_ok
            preflight_error = self._preflight_error
        try:
            states = self.outbox.count_by_state()
            states_error: str | None = None
        except Exception as exc:  # pragma: no cover - health must stay usable
            states = {}
            states_error = type(exc).__name__
        return {
            "enabled": True,
            "ok": preflight_ok and states_error is None and int(states.get("failed", 0)) == 0,
            "running": self.running,
            "ready": preflight_ok,
            "preflight_error": preflight_error,
            "last_error": last_error,
            "cycles": cycles,
            "processed": processed,
            "failed": failed,
            "outbox": states,
            "outbox_error": states_error,
            "service": self.service.health(),
        }


__all__ = ["DriveArchiveWorker"]
