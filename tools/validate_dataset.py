#!/usr/bin/env python3
"""Validate a YOLO-format INGRAV vehicle dataset without modifying it."""

from __future__ import annotations

import argparse
import json
import sys

from ingrav.foundation.detection.evaluation.dataset import validate_dataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset",
        nargs="?",
        default="datasets/vehicle_detection_v1",
        help="dataset root containing dataset.yaml",
    )
    parser.add_argument("--json", default=None, help="write the full report JSON")
    parser.add_argument(
        "--require-images",
        action="store_true",
        help="treat an empty skeleton as a failure",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = validate_dataset(args.dataset)
    payload = report.as_dict()
    print(json.dumps(payload, indent=2, sort_keys=True))
    if args.json:
        report.write_json(args.json)
    if report.errors:
        return 1
    if args.require_images and report.images == 0:
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
