"""Operator CLI for the permanent Google Drive archive.

Typical first run::

    ingrav-drive auth            # desktop OAuth, token stays outside Git
    ingrav-drive init            # create INGRAV_ARCHIVE and class folders
    # add STORAGE_DRIVE_ROOT_FOLDER_ID=<printed id> and
    # STORAGE_DRIVE_ENABLED=true to .env, then restart the engine

``status`` is offline by default.  ``drain`` performs a bounded manual upload
with the same verification and local-deletion rules as the background worker;
it is safe to run while the engine is stopped.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import logging
import os
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from ingrav.contracts.archive import ArchiveStatus
from ingrav.contracts.taxonomy import detection_folder_names
from ingrav.foundation.storage.archive import (
    ARCHIVE_ROOT_NAME,
    ArchiveOutbox,
    ArchiveService,
    DriveAuthError,
    DriveError,
    DriveGateway,
    GoogleDriveGateway,
    authorize_google_drive,
    ensure_archive_layout,
)
from ingrav.foundation.storage.database.records import RecordStore
from ingrav.foundation.storage.evidence import EvidenceRepository, PathManager
from ingrav.runtime.config import ConfigError, load_cameras_config
from ingrav.runtime.env import load_env_file
from ingrav.runtime.storage_config import (
    DriveArchiveConfig,
    StorageConfig,
    StorageConfigError,
    load_storage_config,
)

LOGGER = logging.getLogger(__name__)

_FOLDER_MIME = "application/vnd.google-apps.folder"
# 1x1 PNG used only to prove Drive write permission; it is trashed afterwards.
_SAMPLE_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def build_parser() -> argparse.ArgumentParser:
    """Build the ``ingrav-drive`` parser."""
    parser = argparse.ArgumentParser(
        prog="ingrav-drive",
        description="Authorize, inspect and drain the permanent Drive archive",
    )
    connection = argparse.ArgumentParser(add_help=False)
    connection.add_argument("--credentials", type=Path, default=None, help="OAuth client JSON")
    connection.add_argument("--token", type=Path, default=None, help="authorized token JSON")
    connection.add_argument("--account", default=None, help="expected Drive account email")
    commands = parser.add_subparsers(dest="command", required=True)

    auth = commands.add_parser(
        "auth",
        parents=[connection],
        help="run desktop OAuth and store the token outside Git",
    )
    auth.add_argument("--no-browser", action="store_true", help="print the URL instead")
    auth.add_argument("--port", type=int, default=0, help="local callback port (0 = random)")

    init = commands.add_parser(
        "init",
        parents=[connection],
        help="create INGRAV_ARCHIVE, class folders and verify write permission",
    )
    init.add_argument("--root-folder-id", default=None, help="use an existing archive root")
    init.add_argument(
        "--skip-write-test",
        action="store_true",
        help="create folders only; do not upload/trash a tiny PNG per class",
    )

    status = commands.add_parser(
        "status",
        parents=[connection],
        help="print local archive queue and configuration state",
    )
    status.add_argument("--db", type=Path, default=None, help="SQLite database path")
    status.add_argument("--remote", action="store_true", help="also check Drive access")

    drain = commands.add_parser(
        "drain",
        parents=[connection],
        help="upload pending evidence once, with the normal verification rules",
    )
    drain.add_argument("--db", type=Path, default=None, help="SQLite database path")
    drain.add_argument("--limit", type=int, default=100, help="maximum files this run")
    drain.add_argument("--batch-size", type=int, default=None, help="claim size override")

    retry = commands.add_parser(
        "retry",
        parents=[connection],
        help="return failed archive rows to the queue",
    )
    retry.add_argument("--db", type=Path, default=None, help="SQLite database path")
    retry.add_argument("--limit", type=int, default=100, help="maximum rows to requeue")

    enqueue = commands.add_parser(
        "enqueue",
        parents=[connection],
        help="queue stored detection evidence that has no outbox row",
    )
    enqueue.add_argument("--db", type=Path, default=None, help="SQLite database path")
    enqueue.add_argument("--limit", type=int, default=10_000, help="maximum rows to queue")
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    gateway_factory: Callable[[DriveArchiveConfig], DriveGateway] | None = None,
) -> int:
    """Run the Drive archive CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    try:
        load_env_file(Path(".env"))
    except ValueError as exc:
        LOGGER.error("Environment file error: %s", exc)
        return 2
    try:
        storage = load_storage_config()
    except StorageConfigError as exc:
        LOGGER.error("storage configuration error: %s", exc)
        return 2
    # ``--db`` is a per-command override used by status/drain/retry/enqueue.
    # Apply it before opening the store; otherwise the flag is silently ignored.
    if getattr(args, "db", None) is not None:
        storage = replace(storage, db_path=args.db)
    drive = _drive_config(storage.drive, args)
    try:
        if args.command == "auth":
            return _auth(drive, args)
        if args.command == "init":
            return _init(drive, args, gateway_factory)
        if args.command == "status":
            return _status(storage, drive, args, gateway_factory)
        if args.command == "drain":
            return _drain(storage, drive, args, gateway_factory)
        if args.command == "retry":
            return _retry(storage, args)
        return _enqueue(storage, args)
    except DriveAuthError as exc:
        LOGGER.error("Drive authentication failed: %s", exc)
        return 2
    except DriveError as exc:
        LOGGER.error("Drive operation failed: %s", exc)
        return 2
    except Exception as exc:  # one clear operator-facing failure
        LOGGER.error("drive command failed: %s", exc)
        return 2


def _drive_config(config: DriveArchiveConfig, args: argparse.Namespace) -> DriveArchiveConfig:
    changes: dict[str, object] = {}
    if args.credentials is not None:
        changes["credentials_file"] = args.credentials
    if args.token is not None:
        changes["token_file"] = args.token
    if args.account is not None:
        changes["account_email"] = args.account
    return replace(config, **changes)  # type: ignore[arg-type]


def _gateway(
    drive: DriveArchiveConfig,
    factory: Callable[[DriveArchiveConfig], DriveGateway] | None,
) -> DriveGateway:
    if factory is not None:
        return factory(drive)
    return GoogleDriveGateway(
        drive.credentials_file,
        drive.token_file,
        timeout_s=drive.timeout_s,
    )


def _auth(drive: DriveArchiveConfig, args: argparse.Namespace) -> int:
    if not drive.credentials_file.is_file():
        LOGGER.error(
            "OAuth client file not found at %s; download a Desktop app client JSON "
            "from Google Cloud and keep it outside Git",
            drive.credentials_file,
        )
        return 2
    email = authorize_google_drive(
        drive.credentials_file,
        drive.token_file,
        port=args.port,
        open_browser=not args.no_browser,
        account_email=drive.account_email or None,
        timeout_s=drive.timeout_s,
    )
    print(json.dumps({"account": email, "token_file": str(drive.token_file)}, indent=2))
    return 0


def _configured_detection_classes() -> tuple[str, ...] | None:
    """Return detection classes from ``cameras.yaml``/``DETECTION_CLASSES``.

    ``None`` keeps the built-in taxonomy folder set (used when no camera config
    and no environment class list are available).
    """
    config_path = Path("config") / "cameras.yaml"
    if config_path.is_file():
        try:
            cameras = load_cameras_config(config_path)
        except (ConfigError, OSError, ValueError) as exc:
            LOGGER.warning("could not load %s for Drive class folders: %s", config_path, exc)
        else:
            names = [
                name
                for camera in cameras.cameras
                if camera.enabled
                for name in camera.detector.classes
            ]
            if names:
                return tuple(dict.fromkeys(names))
    raw = os.environ.get("DETECTION_CLASSES", "")
    env_names = tuple(part.strip() for part in raw.split(",") if part.strip())
    return env_names or None


def _init(
    drive: DriveArchiveConfig,
    args: argparse.Namespace,
    factory: Callable[[DriveArchiveConfig], DriveGateway] | None,
) -> int:
    gateway = _gateway(drive, factory)
    email = gateway.account_email()
    if drive.account_email and email.strip().lower() != drive.account_email.strip().lower():
        raise DriveAuthError(f"authorized account {email} does not match {drive.account_email}")
    root = (args.root_folder_id or drive.root_folder_id).strip()
    if root:
        remote = gateway.get_file(root)
        if remote is None:
            raise DriveError(f"archive root folder not found: {root}", retryable=False)
        if remote.mime_type != _FOLDER_MIME:
            raise DriveError(f"archive root id is not a folder: {root}", retryable=False)
    else:
        root = gateway.ensure_folder(ARCHIVE_ROOT_NAME, None)
    class_names = _configured_detection_classes()
    class_folders = detection_folder_names(class_names)
    folders = ensure_archive_layout(gateway, root, class_names=class_names)
    write_test: dict[str, str] = {}
    if not args.skip_write_test:
        write_test = _write_test(gateway, folders, class_folders)
    write_ok = all(value == "ok" for value in write_test.values())
    payload = {
        "account": email,
        "root_folder_id": root,
        "root_folder_name": ARCHIVE_ROOT_NAME,
        "class_folders": list(class_folders),
        "folders": folders,
        "write_test": write_test,
        "write_test_ok": write_ok,
        "env": f"STORAGE_DRIVE_ROOT_FOLDER_ID={root}",
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not write_ok:
        LOGGER.error("one or more Drive class folders failed the write test")
        return 1
    return 0


def _write_test(
    gateway: DriveGateway,
    folders: dict[str, str],
    class_names: Iterable[str],
) -> dict[str, str]:
    """Upload and trash one tiny PNG per class folder to prove write access."""
    results: dict[str, str] = {}
    expected_md5 = hashlib.md5(_SAMPLE_PNG).hexdigest()
    with TemporaryDirectory(prefix="ingrav-drive-") as directory:
        path = Path(directory) / "ingrav-drive-check.png"
        path.write_bytes(_SAMPLE_PNG)
        for class_name in class_names:
            file_id: str | None = None
            try:
                file_id = gateway.new_file_id()
                remote = gateway.upload(
                    path,
                    file_id=file_id,
                    parent_id=folders[class_name],
                    name=f"_ingrav_check_{class_name}.png",
                    mime_type="image/png",
                    app_properties={"ingrav_self_test": "1"},
                )
                if remote.size != len(_SAMPLE_PNG):
                    results[class_name] = "size mismatch"
                elif remote.md5 != expected_md5:
                    results[class_name] = "checksum mismatch"
                else:
                    gateway.trash(file_id)
                    results[class_name] = "ok"
            except DriveError as exc:
                results[class_name] = f"{type(exc).__name__}: {exc}"[:300]
                if file_id is not None:
                    try:
                        gateway.trash(file_id)
                    except DriveError:
                        LOGGER.debug("could not trash Drive write-test file %s", file_id)
    return results


def _open_store(storage: StorageConfig) -> RecordStore | None:
    if not storage.db_path.expanduser().is_file():
        print(
            json.dumps(
                {"error": "database not found", "db_path": str(storage.db_path)},
                indent=2,
                sort_keys=True,
            )
        )
        return None
    return RecordStore(storage.db_path)


def _status(
    storage: StorageConfig,
    drive: DriveArchiveConfig,
    args: argparse.Namespace,
    factory: Callable[[DriveArchiveConfig], DriveGateway] | None,
) -> int:
    store = _open_store(storage)
    if store is None:
        return 1
    try:
        outbox = ArchiveOutbox(store)
        counts = outbox.count_by_state()
        awaiting = outbox.list_by_states(
            (ArchiveStatus.PENDING, ArchiveStatus.RETRY, ArchiveStatus.UPLOADING),
            limit=10,
        )
        payload: dict[str, object] = {
            "drive": {
                "enabled": drive.enabled,
                "account_email": drive.account_email,
                "root_folder_configured": bool(drive.root_folder_id),
                "credentials_present": drive.credentials_file.is_file(),
                "token_present": drive.token_file.is_file(),
                "delete_local": drive.delete_local,
            },
            "outbox": counts,
            "verified": (
                int(counts.get(ArchiveStatus.VERIFIED.value, 0))
                + int(counts.get(ArchiveStatus.LOCAL_DELETED.value, 0))
            ),
            "oldest_awaiting": [
                {
                    "evidence_id": record.evidence_id,
                    "state": record.status.value,
                    "attempts": record.attempts,
                    "next_attempt_at": record.next_attempt_at.isoformat(),
                    "last_error": record.last_error,
                }
                for record in awaiting
            ],
        }
        ok = True
        if args.remote:
            gateway = _gateway(drive, factory)
            try:
                email = gateway.account_email()
                if drive.account_email and (
                    email.strip().lower() != drive.account_email.strip().lower()
                ):
                    raise DriveAuthError(
                        f"authorized account {email} does not match {drive.account_email}"
                    )
                root = gateway.get_file(drive.root_folder_id) if drive.root_folder_id else None
                payload["remote"] = {
                    "account": email,
                    "root_folder_id": drive.root_folder_id,
                    "root_found": root is not None,
                    "root_is_folder": root is not None and root.mime_type == _FOLDER_MIME,
                }
                ok = root is not None and root.mime_type == _FOLDER_MIME
            except DriveError as exc:
                payload["remote"] = {"error": f"{type(exc).__name__}: {exc}"}
                ok = False
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0 if ok else 1
    finally:
        store.close()


def _drain(
    storage: StorageConfig,
    drive: DriveArchiveConfig,
    args: argparse.Namespace,
    factory: Callable[[DriveArchiveConfig], DriveGateway] | None,
) -> int:
    if args.limit < 1:
        raise ValueError("--limit must be >= 1")
    batch_size = args.batch_size or drive.batch_size
    if batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    store = _open_store(storage)
    if store is None:
        return 1
    try:
        outbox = ArchiveOutbox(store)
        gateway = _gateway(drive, factory)
        service = ArchiveService(
            outbox,
            EvidenceRepository(store),
            PathManager(storage.evidence_root),
            gateway,
            root_folder_id=drive.root_folder_id,
            expected_account_email=drive.account_email,
            delete_local=drive.delete_local,
            max_attempts=drive.max_attempts,
            backoff_base_s=drive.backoff_base_s,
            backoff_max_s=drive.backoff_max_s,
        )
        email = service.preflight()
        queued = outbox.enqueue_missing(limit=args.limit)
        deleted = service.cleanup_verified(limit=args.limit)
        processed = failed = 0
        remaining = args.limit
        stopped_auth = False
        while remaining > 0:
            claimed = outbox.claim(
                limit=min(batch_size, remaining),
                lease_s=drive.lease_s,
                max_attempts=drive.max_attempts,
            )
            if not claimed:
                break
            for index, record in enumerate(claimed):
                outcome = service.process(record)
                processed += 1
                remaining -= 1
                if outcome.status is ArchiveStatus.FAILED:
                    failed += 1
                if outcome.local_deleted:
                    deleted += 1
                if outcome.auth_error:
                    for pending in claimed[index + 1 :]:
                        outbox.release(
                            pending.evidence_id,
                            error="drain paused after authentication failure",
                            next_attempt_at=datetime.now(timezone.utc),
                        )
                    stopped_auth = True
                    break
            if stopped_auth:
                break
        deleted += service.cleanup_verified(limit=args.limit)
        payload = {
            "account": email,
            "queued": queued,
            "processed": processed,
            "failed": failed,
            "local_deleted": deleted,
            "outbox": outbox.count_by_state(),
            "service": service.health(),
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 1 if failed or stopped_auth else 0
    finally:
        store.close()


def _retry(storage: StorageConfig, args: argparse.Namespace) -> int:
    if args.limit < 1:
        raise ValueError("--limit must be >= 1")
    store = _open_store(storage)
    if store is None:
        return 1
    try:
        outbox = ArchiveOutbox(store)
        count = outbox.retry_failed(limit=args.limit)
        print(json.dumps({"requeued": count, "outbox": outbox.count_by_state()}, indent=2))
        return 0
    finally:
        store.close()


def _enqueue(storage: StorageConfig, args: argparse.Namespace) -> int:
    if args.limit < 1:
        raise ValueError("--limit must be >= 1")
    store = _open_store(storage)
    if store is None:
        return 1
    try:
        outbox = ArchiveOutbox(store)
        count = outbox.enqueue_missing(limit=args.limit)
        print(json.dumps({"queued": count, "outbox": outbox.count_by_state()}, indent=2))
        return 0
    finally:
        store.close()


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())


__all__ = ["build_parser", "main"]
