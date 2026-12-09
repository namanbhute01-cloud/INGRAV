"""Versioned SQLite persistence for per-camera ROI and monitoring policies.

Only this module touches the ``roi_configs`` and ``monitor_configs`` tables
directly.  The store keeps one SQLite connection guarded by a re-entrant lock,
so concurrent HTTP requests serialise cleanly and a saved configuration is
visible to the next reader.  Writes are small and infrequent; the S4 event
writer thread will use the same database but a separate connection.

Every ROI save appends a new version and marks exactly one row active.  The
normalised ROI is stored as fractions of the frame; pixel columns are audit
metadata only.  The monitoring policy is a single current row per camera.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ingrav.foundation.storage.database import DATABASE_FILENAME as DATABASE_FILENAME
from ingrav.runtime.monitor import MonitorConfig
from ingrav.runtime.roi import ROIConfig

LOGGER = logging.getLogger(__name__)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS cameras (
  camera_id TEXT PRIMARY KEY,
  name TEXT,
  source_masked TEXT,
  created_at TEXT
);

CREATE TABLE IF NOT EXISTS roi_configs (
  roi_id INTEGER PRIMARY KEY AUTOINCREMENT,
  camera_id TEXT NOT NULL REFERENCES cameras(camera_id),
  version INTEGER NOT NULL,
  shape TEXT NOT NULL DEFAULT 'rect',
  x REAL NOT NULL, y REAL NOT NULL, w REAL NOT NULL, h REAL NOT NULL,
  frame_w INTEGER, frame_h INTEGER,
  pad_pct REAL NOT NULL,
  enter_box_overlap REAL NOT NULL, enter_zone_cover REAL NOT NULL,
  exit_box_overlap REAL NOT NULL,  exit_zone_cover REAL NOT NULL,
  enabled INTEGER NOT NULL DEFAULT 1,
  created_at TEXT NOT NULL,
  is_active INTEGER NOT NULL DEFAULT 1,
  UNIQUE(camera_id, version)
);

CREATE INDEX IF NOT EXISTS idx_roi_camera_active
  ON roi_configs(camera_id, is_active);

CREATE TABLE IF NOT EXISTS monitor_configs (
  camera_id TEXT PRIMARY KEY REFERENCES cameras(camera_id),
  classes_json TEXT NOT NULL,
  conf REAL NOT NULL,
  updated_at TEXT NOT NULL
);
"""

_SELECT_ACTIVE = """
SELECT roi_id, camera_id, version, shape, x, y, w, h, frame_w, frame_h,
       pad_pct, enter_box_overlap, enter_zone_cover, exit_box_overlap,
       exit_zone_cover, enabled, created_at
FROM roi_configs
WHERE camera_id = ? AND is_active = 1
ORDER BY version DESC
LIMIT 1
"""

_INSERT_ROI = """
INSERT INTO roi_configs (
  camera_id, version, shape, x, y, w, h, frame_w, frame_h, pad_pct,
  enter_box_overlap, enter_zone_cover, exit_box_overlap, exit_zone_cover,
  enabled, created_at, is_active
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
"""


class ROIStoreError(RuntimeError):
    """The ROI store could not be opened, read or written."""


@dataclass(frozen=True, slots=True)
class ROIState:
    """An immutable active-ROI snapshot with its version and audit metadata."""

    camera_id: str
    version: int
    roi: ROIConfig
    frame_w: int | None = None
    frame_h: int | None = None
    created_at: str | None = None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class ROIStore:
    """SQLite-backed ROI history with one active version per camera."""

    def __init__(self, db_path: str | Path) -> None:
        self._path = str(db_path)
        self._lock = threading.RLock()
        self._connection: sqlite3.Connection | None = None
        try:
            if self._path != ":memory:":
                Path(self._path).expanduser().parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(
                self._path,
                check_same_thread=False,
                isolation_level=None,
                timeout=10.0,
            )
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA busy_timeout=10000")
            connection.executescript(_SCHEMA)
            self._connection = connection
        except (OSError, sqlite3.Error) as exc:
            raise ROIStoreError(f"cannot open ROI database {self._path}: {exc}") from exc

    # -- lifecycle -----------------------------------------------------
    def close(self) -> None:
        """Close the database connection; further calls are ignored."""
        with self._lock:
            connection, self._connection = self._connection, None
        if connection is not None:
            connection.close()

    def __enter__(self) -> ROIStore:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # -- cameras -------------------------------------------------------
    def register_camera(self, camera_id: str, name: str, source_masked: str) -> None:
        """Insert or refresh the camera row used by the ROI foreign key."""
        with self._lock:
            connection = self._require_connection()
            try:
                connection.execute(
                    """
                    INSERT INTO cameras (camera_id, name, source_masked, created_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(camera_id) DO UPDATE SET
                      name = excluded.name,
                      source_masked = excluded.source_masked
                    """,
                    (camera_id, name, source_masked, _utc_now_iso()),
                )
            except sqlite3.Error as exc:
                raise ROIStoreError(f"cannot register camera {camera_id}: {exc}") from exc

    # -- reads ---------------------------------------------------------
    def get_active(self, camera_id: str) -> ROIState | None:
        """Return the active ROI, or ``None`` when the camera has none."""
        with self._lock:
            return self._get_active_locked(camera_id)

    def history(self, camera_id: str) -> list[ROIState]:
        """Return all stored versions, newest first."""
        with self._lock:
            connection = self._require_connection()
            try:
                rows = connection.execute(
                    """
                    SELECT roi_id, camera_id, version, shape, x, y, w, h,
                           frame_w, frame_h, pad_pct, enter_box_overlap,
                           enter_zone_cover, exit_box_overlap, exit_zone_cover,
                           enabled, created_at
                    FROM roi_configs
                    WHERE camera_id = ?
                    ORDER BY version DESC
                    """,
                    (camera_id,),
                ).fetchall()
            except sqlite3.Error as exc:
                raise ROIStoreError(f"cannot read ROI history for {camera_id}: {exc}") from exc
            return [self._row_to_state(row) for row in rows]

    # -- writes --------------------------------------------------------
    def save_new_version(
        self,
        camera_id: str,
        roi: ROIConfig,
        *,
        frame_w: int | None = None,
        frame_h: int | None = None,
    ) -> ROIState:
        """Append ``roi`` as the new active version and return it."""
        with self._lock:
            return self._save_locked(camera_id, roi, frame_w, frame_h)

    def reset_to_default(
        self,
        camera_id: str,
        default: ROIConfig,
        *,
        frame_w: int | None = None,
        frame_h: int | None = None,
    ) -> ROIState:
        """Append the configured default ROI as a new active version."""
        return self.save_new_version(camera_id, default, frame_w=frame_w, frame_h=frame_h)

    def set_enabled(
        self,
        camera_id: str,
        enabled: bool,
        *,
        fallback: ROIConfig | None = None,
        frame_w: int | None = None,
        frame_h: int | None = None,
    ) -> ROIState:
        """Arm or disarm the camera, creating a version only when it changes."""
        with self._lock:
            state = self._get_active_locked(camera_id)
            if state is None:
                if fallback is None:
                    raise ROIStoreError(f"no ROI stored for camera {camera_id}")
                roi = fallback.model_copy(update={"enabled": enabled})
                return self._save_locked(camera_id, roi, frame_w, frame_h)
            if state.roi.enabled == enabled:
                return state
            roi = state.roi.model_copy(update={"enabled": enabled})
            return self._save_locked(camera_id, roi, frame_w, frame_h)

    # -- monitoring policy --------------------------------------------
    def get_monitor(self, camera_id: str) -> MonitorConfig | None:
        """Return the saved monitoring policy, or ``None`` when unset."""
        with self._lock:
            connection = self._require_connection()
            try:
                row = connection.execute(
                    "SELECT classes_json, conf FROM monitor_configs WHERE camera_id = ?",
                    (camera_id,),
                ).fetchone()
            except sqlite3.Error as exc:
                raise ROIStoreError(
                    f"cannot read monitoring policy for {camera_id}: {exc}"
                ) from exc
            if row is None:
                return None
            try:
                return MonitorConfig(classes=json.loads(row["classes_json"]), conf=row["conf"])
            except (TypeError, ValueError) as exc:
                raise ROIStoreError(f"stored monitoring policy for {camera_id} is invalid") from exc

    def save_monitor(self, camera_id: str, monitor: MonitorConfig) -> MonitorConfig:
        """Insert or replace the current monitoring policy for a camera."""
        with self._lock:
            connection = self._require_connection()
            created_at = _utc_now_iso()
            try:
                connection.execute("BEGIN IMMEDIATE")
                try:
                    connection.execute(
                        """
                        INSERT OR IGNORE INTO cameras
                          (camera_id, name, source_masked, created_at)
                        VALUES (?, '', '', ?)
                        """,
                        (camera_id, created_at),
                    )
                    connection.execute(
                        """
                        INSERT INTO monitor_configs
                          (camera_id, classes_json, conf, updated_at)
                        VALUES (?, ?, ?, ?)
                        ON CONFLICT(camera_id) DO UPDATE SET
                          classes_json = excluded.classes_json,
                          conf = excluded.conf,
                          updated_at = excluded.updated_at
                        """,
                        (
                            camera_id,
                            json.dumps(monitor.classes, separators=(",", ":")),
                            monitor.conf,
                            created_at,
                        ),
                    )
                    connection.execute("COMMIT")
                except BaseException:
                    connection.execute("ROLLBACK")
                    raise
            except sqlite3.Error as exc:
                raise ROIStoreError(
                    f"cannot save monitoring policy for {camera_id}: {exc}"
                ) from exc

        LOGGER.info(
            "Monitoring policy saved: camera=%s classes=%s conf=%.2f",
            camera_id,
            ",".join(monitor.classes) if monitor.classes else "<all>",
            monitor.conf,
        )
        return monitor

    # -- internals -----------------------------------------------------
    def _require_connection(self) -> sqlite3.Connection:
        connection = self._connection
        if connection is None:
            raise ROIStoreError("ROI database is closed")
        return connection

    def _get_active_locked(self, camera_id: str) -> ROIState | None:
        connection = self._require_connection()
        try:
            row = connection.execute(_SELECT_ACTIVE, (camera_id,)).fetchone()
        except sqlite3.Error as exc:
            raise ROIStoreError(f"cannot read active ROI for {camera_id}: {exc}") from exc
        if row is None:
            return None
        return self._row_to_state(row)

    def _save_locked(
        self,
        camera_id: str,
        roi: ROIConfig,
        frame_w: int | None,
        frame_h: int | None,
    ) -> ROIState:
        connection = self._require_connection()
        created_at = _utc_now_iso()
        try:
            connection.execute("BEGIN IMMEDIATE")
            try:
                connection.execute(
                    """
                    INSERT OR IGNORE INTO cameras
                      (camera_id, name, source_masked, created_at)
                    VALUES (?, '', '', ?)
                    """,
                    (camera_id, created_at),
                )
                row = connection.execute(
                    "SELECT COALESCE(MAX(version), 0) FROM roi_configs WHERE camera_id = ?",
                    (camera_id,),
                ).fetchone()
                assert row is not None
                version = int(row[0]) + 1
                connection.execute(
                    "UPDATE roi_configs SET is_active = 0 WHERE camera_id = ?",
                    (camera_id,),
                )
                connection.execute(
                    _INSERT_ROI,
                    (
                        camera_id,
                        version,
                        roi.shape,
                        roi.x,
                        roi.y,
                        roi.w,
                        roi.h,
                        frame_w,
                        frame_h,
                        roi.pad_pct,
                        roi.enter_box_overlap,
                        roi.enter_zone_cover,
                        roi.exit_box_overlap,
                        roi.exit_zone_cover,
                        int(roi.enabled),
                        created_at,
                    ),
                )
                connection.execute("COMMIT")
            except BaseException:
                connection.execute("ROLLBACK")
                raise
        except sqlite3.Error as exc:
            raise ROIStoreError(f"cannot save ROI for {camera_id}: {exc}") from exc

        LOGGER.info(
            "ROI saved: camera=%s version=%d enabled=%s frame=%sx%s",
            camera_id,
            version,
            roi.enabled,
            frame_w,
            frame_h,
        )
        return ROIState(
            camera_id=camera_id,
            version=version,
            roi=roi,
            frame_w=frame_w,
            frame_h=frame_h,
            created_at=created_at,
        )

    @staticmethod
    def _row_to_state(row: sqlite3.Row) -> ROIState:
        try:
            roi = ROIConfig(
                x=row["x"],
                y=row["y"],
                w=row["w"],
                h=row["h"],
                pad_pct=row["pad_pct"],
                enter_box_overlap=row["enter_box_overlap"],
                enter_zone_cover=row["enter_zone_cover"],
                exit_box_overlap=row["exit_box_overlap"],
                exit_zone_cover=row["exit_zone_cover"],
                enabled=bool(row["enabled"]),
                shape=row["shape"],
            )
        except (TypeError, ValueError) as exc:
            raise ROIStoreError(
                f"stored ROI for {row['camera_id']} v{row['version']} is invalid"
            ) from exc
        return ROIState(
            camera_id=row["camera_id"],
            version=int(row["version"]),
            roi=roi,
            frame_w=int(row["frame_w"]) if row["frame_w"] is not None else None,
            frame_h=int(row["frame_h"]) if row["frame_h"] is not None else None,
            created_at=row["created_at"],
        )
