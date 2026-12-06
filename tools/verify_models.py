"""Verify the INGRAV model manifest and any locally present weights."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import yaml

REQUIRED_FIELDS = ("id", "role", "backend", "version", "licence", "source", "status")
VALID_STATUS = {"candidate", "default", "retired"}


def sha256_file(path: Path) -> str:
    """Return the lowercase SHA-256 hex digest of *path*."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_manifest(manifest_path: Path, root: Path | None = None) -> list[str]:
    """Return human-readable problems; an empty list means the manifest is valid."""
    root = root or manifest_path.parent.parent
    try:
        raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        return [f"cannot read manifest {manifest_path}: {exc}"]
    if not isinstance(raw, dict) or not isinstance(raw.get("models"), list):
        return ["manifest must contain a top-level 'models' list"]

    problems: list[str] = []
    seen: set[str] = set()
    for index, entry in enumerate(raw["models"]):
        location = f"models[{index}]"
        if not isinstance(entry, dict):
            problems.append(f"{location}: entry must be a mapping")
            continue
        for field in REQUIRED_FIELDS:
            if not entry.get(field):
                problems.append(f"{location}: missing required field {field!r}")
        model_id = entry.get("id")
        if isinstance(model_id, str):
            if model_id in seen:
                problems.append(f"{location}: duplicate id {model_id!r}")
            seen.add(model_id)
        status = entry.get("status")
        if status is not None and status not in VALID_STATUS:
            problems.append(f"{location}: invalid status {status!r}")

        file_value = entry.get("file")
        if file_value:
            file_path = Path(str(file_value))
            absolute = file_path if file_path.is_absolute() else root / file_path
            expected = entry.get("sha256")
            required = bool(entry.get("required", False))
            if not absolute.is_file():
                if required:
                    problems.append(f"{location}: required weights missing: {absolute}")
                elif status == "default":
                    problems.append(f"{location}: default model weights missing: {absolute}")
            elif expected and sha256_file(absolute) != str(expected).lower():
                problems.append(f"{location}: sha256 mismatch for {absolute}")
            elif not expected and status == "default":
                problems.append(f"{location}: default model has no sha256")

        report = entry.get("eval_report")
        if report:
            report_path = Path(str(report))
            absolute_report = report_path if report_path.is_absolute() else root / report_path
            if not absolute_report.is_file():
                problems.append(f"{location}: evaluation report missing: {absolute_report}")
    return problems


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("models/manifest.yaml"),
        help="path to the model manifest (default: models/manifest.yaml)",
    )
    parser.add_argument("--root", type=Path, default=Path("."), help="repository root")
    args = parser.parse_args(argv)
    problems = verify_manifest(args.manifest, args.root)
    if problems:
        for problem in problems:
            print(f"ERROR: {problem}", file=sys.stderr)
        return 1
    print(f"Model manifest valid: {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
