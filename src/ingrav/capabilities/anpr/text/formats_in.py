"""Indian number-plate formats and validity-checked OCR correction.

The validator classifies a plate as ``standard``, ``bh``, ``relaxed`` or
``none``.  ``none`` is a classification, never a deletion: foreign, temporary,
defence and damaged plates are kept for operator review.

Confusable correction is applied only when the corrected candidate passes a
real format check.  The caller always retains the unmodified OCR string
(``PlateObservation.text_raw``).
"""

from __future__ import annotations

import re
from collections.abc import Set
from dataclasses import dataclass

from .normalize import normalise_text

VALID_FORMATS = frozenset({"standard", "bh", "relaxed", "none"})

# Two state letters, a 1-2 digit RTO, a 1-3 letter series and a 4 digit number.
_STANDARD_RE = re.compile(r"^([A-Z]{2})(\d{1,2})([A-Z]{1,3})(\d{4})$")
# Year, BH, 4 digit number, 1-2 letter series.
_BH_RE = re.compile(r"^(\d{2})(BH)(\d{4})([A-Z]{1,2})$")
# Deliberately permissive; anything that still looks plate-shaped is kept.
_RELAXED_RE = re.compile(r"^[A-Z]{2}\d{1,2}[A-Z]{0,3}\d{1,4}$")

_DIGIT_TO_DIGIT = {
    "O": "0",
    "Q": "0",
    "D": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "S": "5",
    "G": "6",
    "B": "8",
}
_DIGIT_TO_LETTER = {"0": "O", "1": "I", "2": "Z", "5": "S", "6": "G", "8": "B"}

_MIN_LEN = 6
_MAX_LEN = 11


@dataclass(frozen=True, slots=True)
class PlateFormat:
    """Result of format validation."""

    text: str
    kind: str
    state_code: str | None = None
    rto: str | None = None
    series: str | None = None
    number: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in VALID_FORMATS:
            raise ValueError(f"unknown plate format kind {self.kind!r}")

    @property
    def readable(self) -> bool:
        """True for every recognised plate shape, including relaxed ones."""
        return self.kind != "none"


@dataclass(frozen=True, slots=True)
class CorrectionResult:
    """Normalised text plus the untouched original OCR string."""

    text: str
    original: str
    format: PlateFormat
    corrected: bool

    def __post_init__(self) -> None:
        if self.text != normalise_text(self.text):
            raise ValueError("CorrectionResult.text must be normalised")
        if self.corrected and self.text == normalise_text(self.original):
            raise ValueError("corrected result must differ from the original")


def classify_text(raw: str, state_codes: Set[str]) -> PlateFormat:
    """Normalise *raw* and classify its Indian plate format.

    ``standard`` requires a known state/UT code.  A structurally standard plate
    with an unknown code is ``relaxed``; a plate that only matches the broader
    shape is also ``relaxed``.  Everything else is ``none`` (kept).
    """
    text = normalise_text(raw)
    if not _MIN_LEN <= len(text) <= _MAX_LEN:
        return PlateFormat(text=text, kind="none")

    match = _STANDARD_RE.fullmatch(text)
    if match is not None:
        state, rto, series, number = match.groups()
        kind = "standard" if state in state_codes else "relaxed"
        return PlateFormat(
            text=text,
            kind=kind,
            state_code=state,
            rto=rto,
            series=series,
            number=number,
        )

    match = _BH_RE.fullmatch(text)
    if match is not None:
        year, _, number, series = match.groups()
        return PlateFormat(
            text=text,
            kind="bh",
            state_code=None,
            rto=year,
            series=series,
            number=number,
        )

    if _RELAXED_RE.fullmatch(text) is not None:
        return PlateFormat(text=text, kind="relaxed")
    return PlateFormat(text=text, kind="none")


def _repair_slots(text: str, slots: str) -> tuple[str, int] | None:
    """Replace characters that are confusable for the expected slot class."""
    output: list[str] = []
    substitutions = 0
    for char, slot in zip(text, slots, strict=True):
        if slot == "D":
            if char.isdigit():
                output.append(char)
            elif char in _DIGIT_TO_DIGIT:
                output.append(_DIGIT_TO_DIGIT[char])
                substitutions += 1
            else:
                return None
        else:
            if "A" <= char <= "Z":
                output.append(char)
            elif char in _DIGIT_TO_LETTER:
                output.append(_DIGIT_TO_LETTER[char])
                substitutions += 1
            else:
                return None
    return "".join(output), substitutions


def _bh_candidates(text: str) -> list[tuple[int, str, PlateFormat]]:
    if len(text) not in (9, 10):
        return []
    slots = "DD" + "LL" + "DDDD" + "L" * (len(text) - 8)
    repaired = _repair_slots(text, slots)
    if repaired is None:
        return []
    candidate, substitutions = repaired
    if candidate[2:4] != "BH":
        return []
    match = _BH_RE.fullmatch(candidate)
    if match is None:
        return []
    year, _, number, series = match.groups()
    info = PlateFormat(
        text=candidate,
        kind="bh",
        rto=year,
        series=series,
        number=number,
    )
    return [(substitutions, candidate, info)]


def _standard_candidates(text: str, state_codes: Set[str]) -> list[tuple[int, str, PlateFormat]]:
    candidates: list[tuple[int, str, PlateFormat]] = []
    for rto_len in (2, 1):
        for series_len in (1, 2, 3):
            if len(text) != 2 + rto_len + series_len + 4:
                continue
            slots = "LL" + "D" * rto_len + "L" * series_len + "DDDD"
            repaired = _repair_slots(text, slots)
            if repaired is None:
                continue
            candidate, substitutions = repaired
            match = _STANDARD_RE.fullmatch(candidate)
            if match is None:
                continue
            state, rto, series, number = match.groups()
            # A standard-shaped plate with an unknown state code is `relaxed`,
            # which is still a valid candidate (architecture §9.7).  The state
            # code itself is never invented: only slot-class confusions are
            # repaired.
            kind = "standard" if state in state_codes else "relaxed"
            info = PlateFormat(
                text=candidate,
                kind=kind,
                state_code=state,
                rto=rto,
                series=series,
                number=number,
            )
            candidates.append((substitutions, candidate, info))
    return candidates


def correct_confusables(raw: str, state_codes: Set[str]) -> CorrectionResult:
    """Return a validity-checked correction of *raw*.

    The original string is preserved in :attr:`CorrectionResult.original`.
    If no candidate becomes a ``standard`` or ``bh`` plate, the normalised text
    is returned unchanged with ``corrected=False``.
    """
    normalised = normalise_text(raw)
    base = classify_text(normalised, state_codes)
    if base.kind in {"standard", "bh"}:
        return CorrectionResult(
            text=normalised,
            original=raw,
            format=base,
            corrected=False,
        )

    candidates = _bh_candidates(normalised) + _standard_candidates(normalised, state_codes)
    if not candidates:
        return CorrectionResult(
            text=normalised,
            original=raw,
            format=base,
            corrected=False,
        )
    substitutions, corrected, info = min(
        candidates,
        key=lambda item: (item[0], -len(item[2].rto or ""), len(item[2].series or "")),
    )
    if substitutions == 0:
        # Structurally valid but the base validation rejected it (for example an
        # unknown state): do not pretend that a correction changed the reading.
        return CorrectionResult(
            text=normalised,
            original=raw,
            format=base,
            corrected=False,
        )
    return CorrectionResult(
        text=corrected,
        original=raw,
        format=info,
        corrected=True,
    )
