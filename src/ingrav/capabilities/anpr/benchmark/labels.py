"""Labelled plate crops for the Module 02 benchmark.

The canonical CSV is::

    file,plate_text,plate_width_px,notes

``plate_width_px`` and ``notes`` are optional.  Two optional extensions are
accepted for full-frame detector runs:

- ``plate_box``: ``x0,y0,x1,y1`` in full-frame pixels;
- ``vehicle_box``: the vehicle box used to build the detector search region;
- ``vehicle_id``: groups several crops of the same vehicle for post-vote
  accuracy;
- ``scenario``: a free-form condition label (for example ``day``/``night``).

``plate_text`` may be empty for a negative crop (no readable plate); such rows
are excluded from plate-text accuracy but still count against detection
precision when a plate is predicted.  A row may also carry ``plate_box`` with
an empty ``plate_text`` when the plate is visible but its text is not labelled:
that row is scored for detection (box correctness) but not for text accuracy.
A row with neither text nor a box is a negative frame and is included in
detector precision; text-labelled rows without a box are OCR-only crops and
are skipped by the detector run.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from ingrav.capabilities.anpr.text.normalize import normalise_text
from ingrav.contracts.types import PRect

_REQUIRED_COLUMNS = ("file", "plate_text")
_OPTIONAL_COLUMNS = (
    "plate_width_px",
    "notes",
    "plate_box",
    "vehicle_box",
    "vehicle_id",
    "scenario",
)
_KNOWN_COLUMNS = frozenset(_REQUIRED_COLUMNS + _OPTIONAL_COLUMNS)


@dataclass(frozen=True, slots=True)
class PlateLabel:
    """One labelled crop or full frame."""

    file: str
    plate_text: str
    text_expected: str
    plate_width_px: int | None = None
    notes: str = ""
    plate_box: PRect | None = None
    vehicle_box: PRect | None = None
    vehicle_id: str | None = None
    scenario: str | None = None

    def __post_init__(self) -> None:
        if not self.file.strip():
            raise ValueError("label file must not be empty")
        if self.text_expected != normalise_text(self.plate_text):
            raise ValueError("label text_expected must be the normalised plate_text")
        if self.plate_width_px is not None and self.plate_width_px < 1:
            raise ValueError("plate_width_px must be >= 1 when supplied")
        for name, box in (("plate_box", self.plate_box), ("vehicle_box", self.vehicle_box)):
            if box is not None and (box.w <= 0 or box.h <= 0):
                raise ValueError(f"{name} must have positive area")
        if self.vehicle_id is not None and not self.vehicle_id.strip():
            raise ValueError("vehicle_id must not be empty when supplied")

    @property
    def is_negative(self) -> bool:
        """True when the label explicitly expects no readable plate."""
        return not self.text_expected

    @property
    def is_frame(self) -> bool:
        """True when the row carries a plate box and needs the detector."""
        return self.plate_box is not None

    def measured_width(self) -> int | None:
        """Best available plate width: label override first, then the box."""
        if self.plate_width_px is not None:
            return self.plate_width_px
        if self.plate_box is not None:
            return round(self.plate_box.w)
        return None


def _parse_box(raw: str, *, where: str, column: str) -> PRect:
    parts = [part.strip() for part in raw.split(",")]
    if len(parts) != 4:
        raise ValueError(f"{where}: {column} must be x0,y0,x1,y1")
    try:
        x0, y0, x1, y1 = (float(part) for part in parts)
    except ValueError as exc:
        raise ValueError(f"{where}: {column} values must be numbers") from exc
    box = PRect(round(x0), round(y0), round(x1), round(y1))
    if box.w <= 0 or box.h <= 0:
        raise ValueError(f"{where}: {column} must have positive area")
    return box


def _parse_width(raw: str, *, where: str) -> int | None:
    text = raw.strip()
    if not text:
        return None
    try:
        value = int(text)
    except ValueError as exc:
        raise ValueError(f"{where}: plate_width_px must be an integer") from exc
    if value < 1:
        raise ValueError(f"{where}: plate_width_px must be >= 1")
    return value


def load_labels(path: str | Path) -> tuple[PlateLabel, ...]:
    """Read and validate a labels CSV.

    Duplicate ``file`` rows are rejected so one crop cannot be counted twice.
    Unknown columns are rejected to catch typos before a benchmark is trusted.
    """
    target = Path(path).expanduser()
    try:
        handle = target.open("r", encoding="utf-8-sig", newline="")
    except FileNotFoundError:
        raise
    with handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{target}: labels CSV has no header")
        columns = [name.strip().lower() for name in reader.fieldnames if name]
        unknown = sorted(set(columns) - _KNOWN_COLUMNS)
        if unknown:
            raise ValueError(f"{target}: unknown label column(s): {', '.join(unknown)}")
        missing = [name for name in _REQUIRED_COLUMNS if name not in columns]
        if missing:
            raise ValueError(f"{target}: missing required column(s): {', '.join(missing)}")

        labels: list[PlateLabel] = []
        seen: set[str] = set()
        for row_number, raw in enumerate(reader, start=2):
            normalised_row: dict[str, str] = {}
            for key, value in raw.items():
                if key is None:
                    continue
                normalised_row[key.strip().lower()] = (value or "").strip()
            file = normalised_row.get("file", "")
            if not file:
                raise ValueError(f"{target}:{row_number}: file must not be empty")
            if file in seen:
                raise ValueError(f"{target}:{row_number}: duplicate file {file!r}")
            seen.add(file)

            plate_text = normalised_row.get("plate_text", "")
            plate_box_raw = normalised_row.get("plate_box", "")
            vehicle_box_raw = normalised_row.get("vehicle_box", "")
            vehicle_id = normalised_row.get("vehicle_id", "") or None
            scenario = normalised_row.get("scenario", "") or None
            where = f"{target}:{row_number}"
            labels.append(
                PlateLabel(
                    file=file,
                    plate_text=plate_text,
                    text_expected=normalise_text(plate_text),
                    plate_width_px=_parse_width(
                        normalised_row.get("plate_width_px", ""), where=where
                    ),
                    notes=normalised_row.get("notes", ""),
                    plate_box=(
                        _parse_box(plate_box_raw, where=where, column="plate_box")
                        if plate_box_raw
                        else None
                    ),
                    vehicle_box=(
                        _parse_box(vehicle_box_raw, where=where, column="vehicle_box")
                        if vehicle_box_raw
                        else None
                    ),
                    vehicle_id=vehicle_id,
                    scenario=scenario,
                )
            )
    if not labels:
        raise ValueError(f"{target}: labels CSV has no data rows")
    return tuple(labels)


def resolve_label_file(root: str | Path, label: PlateLabel) -> Path:
    """Resolve a label's ``file`` against the benchmark image root."""
    path = Path(label.file).expanduser()
    if path.is_absolute():
        return path
    return Path(root).expanduser() / path
