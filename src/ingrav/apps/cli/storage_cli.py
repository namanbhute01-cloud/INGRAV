"""Operator CLI for Module 03 storage: CSV export and integrity health.

``ingrav-storage export`` regenerates the one combined ``detections.csv`` in
``{evidence_root}/detections`` with an atomic replace.  ``--full`` additionally
writes ``evidence_index.csv``, ``model_runs.csv`` and ``inbound_events.csv`` to
the export root for audit.  The combined detection file already carries the
evidence path/status and model provenance, so everyday use needs one file.

``ingrav-storage health`` prints row counts and checks that every evidence row
marked ``stored`` still points at a real file.  It never prints plate text.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from ingrav.foundation.storage.database.records import RecordStore
from ingrav.foundation.storage.exporters import StorageExporter, write_csv
from ingrav.foundation.storage.health import storage_health
from ingrav.foundation.storage.reset import (
    CONFIRMATION,
    apply_reset,
    build_plan,
)
from ingrav.runtime.storage_config import (
    StorageConfig,
    StorageConfigError,
    load_storage_config,
)
from ingrav.usecases.inbound_goods.pipeline import RECORD_TYPE
from ingrav.usecases.inbound_goods.templates.columns import INBOUND_COLUMNS
from ingrav.usecases.inbound_goods.transaction.lifecycle import CLOSED_STATE
from ingrav.usecases.inbound_goods.transaction.reducer import flatten_record

LOGGER = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the ``ingrav-storage`` parser."""
    parser = argparse.ArgumentParser(
        prog="ingrav-storage",
        description="Export Module 03 datasets and check evidence integrity",
    )
    parser.add_argument("--db", type=Path, default=None, help="SQLite database path")
    parser.add_argument("--evidence-root", type=Path, default=None, help="evidence image root")
    parser.add_argument("--export-root", type=Path, default=None, help="CSV export root")
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="regenerate the combined detections CSV")
    export.add_argument(
        "--full",
        action="store_true",
        help="also write evidence_index.csv, model_runs.csv and inbound_events.csv",
    )
    export.add_argument("--out", type=Path, default=None, help="export directory override")
    commands.add_parser("health", help="print row counts and missing-file checks")
    reset = commands.add_parser(
        "reset-detections",
        help="archive and clear unlinked detection rows/evidence (dry-run by default)",
    )
    reset.add_argument(
        "--dry-run",
        action="store_true",
        help="report what would change (default; never writes)",
    )
    reset.add_argument(
        "--apply",
        action="store_true",
        help="archive, back up and delete eligible detection data",
    )
    reset.add_argument(
        "--confirm",
        default=None,
        metavar="TOKEN",
        help=f"required with --apply: {CONFIRMATION}",
    )
    return parser


def export_inbound_events(store: RecordStore, path: str | Path) -> int:
    """Write closed inbound records with the use-case column contract."""
    records = store.list_records(
        record_type=RECORD_TYPE,
        state=CLOSED_STATE,
        limit=1_000_000,
    )
    write_csv(path, INBOUND_COLUMNS, [flatten_record(record) for record in records])
    return len(records)


def _export(args: argparse.Namespace, storage: StorageConfig) -> int:
    out = (args.out or storage.export_root).expanduser()
    if args.full:
        out.mkdir(parents=True, exist_ok=True)
    store = RecordStore(storage.db_path)
    failed = False
    try:
        exporter = StorageExporter(
            store,
            out,
            evidence_root=storage.evidence_root,
        )
        report = (
            exporter.export_all()
            if args.full
            else exporter.export_detection_dataset(
                (args.out / "detections.csv").expanduser() if args.out else None
            )
        )
        for item in report.files:
            print(f"{item.path.name}: {item.rows} row(s)")
            if item.missing_files:
                print(
                    f"  warning: {item.missing_files} stored evidence file(s) are missing",
                    file=sys.stderr,
                )
        for error in report.errors:
            print(f"error: {error}", file=sys.stderr)
            failed = True
        if args.full:
            try:
                rows = export_inbound_events(store, out / "inbound_events.csv")
            except Exception as exc:  # report and keep the other exports
                print(
                    f"error: inbound_events.csv: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                failed = True
            else:
                print(f"inbound_events.csv: {rows} row(s)")
    finally:
        store.close()
    return 1 if failed else 0


def _health(args: argparse.Namespace, storage: StorageConfig) -> int:
    payload = storage_health(storage)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload["ok"] else 1


def _reset(args: argparse.Namespace, storage: StorageConfig) -> int:
    if args.apply and args.dry_run:
        raise ValueError("choose exactly one of --dry-run or --apply")
    if not args.apply:
        plan = build_plan(storage)
        print(json.dumps(plan.summary(), indent=2, sort_keys=True))
        return 0
    plan = build_plan(storage)
    report = apply_reset(plan, confirm=args.confirm or "")
    print(json.dumps(report.as_dict(), indent=2, sort_keys=True))
    return 0 if report.ok else 1


def main(argv: Sequence[str] | None = None) -> int:
    """Run the storage CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    try:
        storage = load_storage_config()
    except StorageConfigError as exc:
        LOGGER.error("storage configuration error: %s", exc)
        return 2
    if args.db is not None:
        storage = _replace(storage, db_path=args.db)
    if args.evidence_root is not None:
        storage = _replace(storage, evidence_root=args.evidence_root)
    if args.export_root is not None:
        storage = _replace(storage, export_root=args.export_root)
    try:
        if args.command == "export":
            return _export(args, storage)
        if args.command == "reset-detections":
            return _reset(args, storage)
        return _health(args, storage)
    except Exception as exc:  # one clear operator-facing failure
        LOGGER.error("storage command failed: %s", exc)
        return 2


def _replace(storage: StorageConfig, **changes: object) -> StorageConfig:
    """Return a copy with one path overridden from the command line."""
    from dataclasses import replace

    return replace(storage, **changes)  # type: ignore[arg-type]


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())


__all__ = ["build_parser", "export_inbound_events", "main"]
