"""Operator command line for inbound-goods records.

The CLI is intentionally thin: every value is stored as given, and an unknown
weight, cover or plate stays ``PENDING`` until an operator or a rule explicitly
verifies it.  Exports are generated from SQLite and never edited by hand.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from ingrav.contracts.status import VerificationStatus
from ingrav.foundation.storage.database.records import RecordStore
from ingrav.foundation.storage.exporters import StorageExporter
from ingrav.runtime.env import load_env_file
from ingrav.runtime.storage_config import (
    StorageConfig,
    StorageConfigError,
    load_storage_config,
)
from ingrav.usecases.inbound_goods.transaction.service import InboundGoodsService, open_service

LOGGER = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the ``ingrav-inbound`` parser."""
    parser = argparse.ArgumentParser(
        prog="ingrav-inbound",
        description="Create, verify and export inbound-goods records",
    )
    parser.add_argument("--db", type=Path, default=None, help="SQLite database path")
    parser.add_argument("--evidence-root", type=Path, default=None, help="evidence image root")
    parser.add_argument("--export-root", type=Path, default=None, help="CSV/receipt root")
    parser.add_argument("--site-timezone", default=None, help="timezone for INV year")
    parser.add_argument("--quiet", action="store_true", help="only print IDs/results")
    commands = parser.add_subparsers(dest="command", required=True)

    create = commands.add_parser("create", help="create a PENDING inbound record")
    create.add_argument("--plate")
    create.add_argument("--vehicle-class")
    create.add_argument("--material", dest="material_expected")
    create.add_argument(
        "--camera",
        action="append",
        default=[],
        metavar="ROLE=CAMERA_ID",
        help="configured camera evidence role (repeatable)",
    )
    create.add_argument("--entry", help="ISO-8601 entry time (default: now)")

    show = commands.add_parser("show", help="print the operator receipt")
    show.add_argument("record_id")

    plate = commands.add_parser("plate", help="record a plate observation")
    plate.add_argument("record_id")
    plate.add_argument("--value", required=True)
    plate.add_argument(
        "--status", choices=[item.value for item in VerificationStatus], default="PENDING"
    )
    plate.add_argument("--source", default="operator")
    plate.add_argument("--confidence", type=float)

    weight = commands.add_parser("weight", help="record gross/tare weights")
    weight.add_argument("record_id")
    weight.add_argument("--gross", type=int, required=True)
    weight.add_argument("--tare", type=int, required=True)
    weight.add_argument(
        "--status", choices=[item.value for item in VerificationStatus], default="PENDING"
    )
    weight.add_argument("--source", default="weighbridge")

    cover = commands.add_parser("cover", help="record a cover observation")
    cover.add_argument("record_id")
    cover.add_argument("--colour", required=True)
    cover.add_argument("--coverage", type=float)
    cover.add_argument(
        "--status", choices=[item.value for item in VerificationStatus], default="PENDING"
    )

    verify = commands.add_parser("verify", help="explicitly verify vehicle identity")
    verify.add_argument("record_id")
    verify.add_argument("--plate")
    verify.add_argument("--source", default="operator")

    evidence = commands.add_parser("evidence", help="attach one image as evidence")
    evidence.add_argument("record_id")
    evidence.add_argument("--role", required=True)
    evidence.add_argument("--camera", required=True)
    evidence.add_argument("--image", type=Path, required=True)
    evidence.add_argument("--kind", default="first")

    checklist = commands.add_parser("checklist", help="set one checklist item")
    checklist.add_argument("record_id")
    checklist.add_argument("--item", required=True)
    checklist.add_argument(
        "--status", choices=[item.value for item in VerificationStatus], required=True
    )
    checklist.add_argument("--actor")

    close = commands.add_parser("close", help="close a record and write its manifest")
    close.add_argument("record_id")

    export = commands.add_parser("export", help="write CSV and receipt exports")
    export.add_argument(
        "--out", type=Path, default=None, help="export directory (default: storage root)"
    )

    sweep = commands.add_parser("sweep", help="finish or fail stale evidence writes")
    sweep.add_argument("--stale-minutes", type=int, default=15)

    commands.add_parser("health", help="print record/evidence counts")
    return parser


def _parse_cameras(values: Sequence[str]) -> dict[str, str]:
    cameras: dict[str, str] = {}
    for value in values:
        role, separator, camera_id = value.partition("=")
        if not separator or not role.strip() or not camera_id.strip():
            raise ValueError(f"invalid --camera value {value!r}; expected ROLE=CAMERA_ID")
        cameras[role.strip()] = camera_id.strip()
    return cameras


def _parse_time(value: str | None) -> datetime | None:
    if value is None:
        return None
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("--entry must include a UTC offset")
    return parsed


def _service(args: argparse.Namespace, storage: object) -> tuple[RecordStore, InboundGoodsService]:
    database_path = args.db or storage.db_path  # type: ignore[attr-defined]
    evidence_root = args.evidence_root or storage.evidence_root  # type: ignore[attr-defined]
    site_timezone = args.site_timezone or os.environ.get("APP_TIMEZONE", "Asia/Kolkata")
    return open_service(database_path, evidence_root, site_timezone=site_timezone)


def _say(args: argparse.Namespace, message: str) -> None:
    if not args.quiet:
        print(message)


def _run(args: argparse.Namespace, service: InboundGoodsService, storage: StorageConfig) -> int:
    if args.command == "create":
        record = service.create(
            entry_time=_parse_time(args.entry),
            cameras=_parse_cameras(args.camera),
            plate=args.plate,
            vehicle_class=args.vehicle_class,
            material_expected=args.material_expected,
        )
        print(record.record_id)
        return 0

    if args.command == "show":
        print(service.receipt(args.record_id))
        return 0

    if args.command == "plate":
        record = service.set_plate(
            args.record_id,
            args.value,
            status=args.status,
            source=args.source,
            confidence=args.confidence,
        )
        print(f"{record.record_id} plate={record.doc['truck']['plate']['status']}")
        return 0

    if args.command == "weight":
        record = service.set_weight(
            args.record_id,
            gross_kg=args.gross,
            tare_kg=args.tare,
            status=args.status,
            source=args.source,
        )
        weight = record.doc["weight"]
        print(f"{record.record_id} net={weight['net_kg']} status={weight['status']}")
        return 0

    if args.command == "cover":
        record = service.set_cover(
            args.record_id,
            colour=args.colour,
            coverage_pct=args.coverage,
            status=args.status,
        )
        print(f"{record.record_id} cover={record.doc['material']['cover']['status']}")
        return 0

    if args.command == "verify":
        record = service.verify_identity(args.record_id, plate=args.plate, source=args.source)
        print(f"{record.record_id} identity={record.doc['checklist']['identity']}")
        return 0

    if args.command == "evidence":
        image = _read_image(args.image)
        if image is None:
            LOGGER.error("cannot read image: %s", args.image)
            return 2
        evidence = service.attach_evidence(
            args.record_id,
            role=args.role,
            kind=args.kind,
            camera_id=args.camera,
            image_bgr=image,
        )
        print(f"{evidence.evidence_id} {evidence.status.value} {evidence.rel_path}")
        return 0 if evidence.status.value == "stored" else 1

    if args.command == "checklist":
        record = service.set_checklist_status(
            args.record_id, args.item, args.status, actor=args.actor
        )
        print(f"{record.record_id} {args.item}={record.doc['checklist'][args.item]}")
        return 0

    if args.command == "close":
        record = service.close(args.record_id)
        status = record.status.value if record.status else "UNKNOWN"
        print(f"{record.record_id} state={record.state} status={status}")
        return 0

    if args.command == "export":
        out = args.out or args.export_root or storage.export_root
        out.mkdir(parents=True, exist_ok=True)
        _say(args, f"events: {service.export_events(out / 'inbound_events.csv')}")
        exporter = StorageExporter(
            service.records,
            out,
            evidence_root=storage.evidence_root,
        )
        _say(
            args,
            f"evidence: {exporter.export_evidence_index(out / 'evidence_index.csv').path}",
        )
        _say(
            args,
            f"detections: {exporter.export_detections(out / 'detections.csv').path}",
        )
        receipt_dir = out / "receipts"
        for record in service.closed_records():
            service.export_receipt(record.record_id, receipt_dir / f"{record.record_id}.txt")
        _say(args, f"receipts: {receipt_dir} ({len(service.closed_records())} record(s))")
        return 0

    if args.command == "sweep":
        report = service.evidence.sweep(stale_minutes=args.stale_minutes)
        print(
            f"finalised={report['finalised']} failed={report['failed']} skipped={report['skipped']}"
        )
        return 0

    if args.command == "health":
        print(service.records.health())
        return 0

    raise AssertionError(f"unhandled command {args.command!r}")


def _read_image(path: Path) -> object | None:
    """Read one operator-supplied evidence image (apps layer owns OpenCV)."""
    import cv2

    if not path.is_file():
        return None
    return cv2.imread(str(path), cv2.IMREAD_COLOR)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    try:
        load_env_file(Path(".env"))
        storage = load_storage_config(data_dir=Path("./data"))
        if storage.backend == "none":
            LOGGER.error("storage backend is disabled (STORAGE_BACKEND=none)")
            return 2
        store, service = _service(args, storage)
    except (StorageConfigError, ValueError) as exc:
        LOGGER.error("configuration error: %s", exc)
        return 2
    except OSError as exc:
        LOGGER.error("cannot open storage: %s", exc)
        return 2
    try:
        return _run(args, service, storage)
    except KeyError as exc:
        LOGGER.error("unknown record or role: %s", exc)
        return 2
    except ValueError as exc:
        LOGGER.error("%s", exc)
        return 2
    finally:
        store.close()


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())


__all__ = ["build_parser", "main"]
