"""Pure accuracy maths for the Module 02 benchmark.

Exact match and character error rate are computed on normalised plate text.
Nothing here knows about a model runtime, a camera, the clock or the operator
UI; the runner only appends values and reads back a report.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from ingrav.capabilities.anpr.registry.merge import edit_distance
from ingrav.capabilities.anpr.text.normalize import normalise_text
from ingrav.contracts.geometry import iou
from ingrav.contracts.types import PRect


def normalise_read(text: str) -> str:
    """Normalise an OCR result for comparison (uppercase, alphanumeric only)."""
    return normalise_text(text)


def exact_match(expected: str, actual: str) -> bool:
    """Compare two plate strings after normalisation."""
    return normalise_read(expected) == normalise_read(actual)


def character_error_rate(expected: str, actual: str) -> float:
    """Levenshtein errors divided by the expected length.

    An empty expected string uses ``max(len(expected), 1)`` as the denominator,
    so an unexpected reading is charged its own length rather than vanishing.
    """
    wanted = normalise_read(expected)
    got = normalise_read(actual)
    errors = edit_distance(wanted, got)
    return errors / max(len(wanted), 1)


@dataclass(frozen=True, slots=True)
class TextMetrics:
    """Per-crop or post-vote text accuracy."""

    samples: int
    exact_matches: int
    character_errors: int
    characters: int

    def __post_init__(self) -> None:
        for value in (
            self.samples,
            self.exact_matches,
            self.character_errors,
            self.characters,
        ):
            if value < 0:
                raise ValueError("text metric counters must be >= 0")
        if self.exact_matches > self.samples:
            raise ValueError("exact_matches cannot exceed samples")

    @property
    def exact_match_rate(self) -> float:
        return self.exact_matches / self.samples if self.samples else 0.0

    @property
    def cer(self) -> float:
        return self.character_errors / max(self.characters, 1)

    def as_dict(self) -> dict[str, float | int]:
        """JSON-friendly representation."""
        return {
            "samples": self.samples,
            "exact_matches": self.exact_matches,
            "exact_match_rate": round(self.exact_match_rate, 4),
            "character_errors": self.character_errors,
            "characters": self.characters,
            "cer": round(self.cer, 4),
        }


@dataclass
class AccuracyAccumulator:
    """Accumulate per-crop exact matches and CER."""

    samples: int = 0
    exact_matches: int = 0
    character_errors: int = 0
    characters: int = 0

    def add(self, expected: str, actual: str) -> None:
        """Add one labelled read."""
        wanted = normalise_read(expected)
        got = normalise_read(actual)
        self.samples += 1
        if wanted == got:
            self.exact_matches += 1
        self.character_errors += edit_distance(wanted, got)
        self.characters += len(wanted)

    def report(self) -> TextMetrics:
        return TextMetrics(
            samples=self.samples,
            exact_matches=self.exact_matches,
            character_errors=self.character_errors,
            characters=self.characters,
        )


def vote_text(readings: Sequence[tuple[str, float]]) -> str | None:
    """Choose the confidence-weighted majority reading.

    Ties are resolved deterministically by vote count, then length, then
    lexical order.  An empty-majority vote returns ``None``.
    """
    scores: dict[str, float] = {}
    counts: dict[str, int] = {}
    for raw, confidence in readings:
        text = normalise_read(raw)
        weight = float(confidence)
        if not math.isfinite(weight) or weight < 0.0:
            weight = 0.0
        scores[text] = scores.get(text, 0.0) + weight
        counts[text] = counts.get(text, 0) + 1
    if not scores:
        return None
    winner = max(scores, key=lambda text: (scores[text], counts[text], len(text), text))
    return winner or None


@dataclass(frozen=True, slots=True)
class VoteMetrics:
    """Post-vote accuracy over groups with more than one crop."""

    groups: int
    readings: int
    exact_matches: int
    character_errors: int
    characters: int

    @property
    def exact_match_rate(self) -> float:
        return self.exact_matches / self.groups if self.groups else 0.0

    @property
    def cer(self) -> float:
        return self.character_errors / max(self.characters, 1)

    def as_dict(self) -> dict[str, float | int]:
        return {
            "groups": self.groups,
            "readings": self.readings,
            "exact_matches": self.exact_matches,
            "exact_match_rate": round(self.exact_match_rate, 4),
            "character_errors": self.character_errors,
            "characters": self.characters,
            "cer": round(self.cer, 4),
        }


@dataclass
class _VoteGroup:
    expected: str
    readings: list[tuple[str, float]] = field(default_factory=list)


@dataclass
class VoteAccumulator:
    """Group reads by vehicle and compare the majority vote to the label."""

    _groups: dict[str, _VoteGroup] = field(default_factory=dict)

    def add(self, group: str, expected: str, actual: str, confidence: float = 1.0) -> None:
        """Add one read; all rows in a group must share the expected text."""
        name = group.strip()
        if not name:
            raise ValueError("vote group must not be empty")
        wanted = normalise_read(expected)
        existing = self._groups.get(name)
        if existing is None:
            existing = _VoteGroup(expected=wanted)
            self._groups[name] = existing
        elif existing.expected != wanted:
            raise ValueError(f"vote group {name!r} has conflicting expected texts")
        existing.readings.append((normalise_read(actual), float(confidence)))

    def report(self) -> VoteMetrics | None:
        """Metrics over groups with at least two reads, or ``None``."""
        multi = [group for group in self._groups.values() if len(group.readings) >= 2]
        if not multi:
            return None
        exact = 0
        errors = 0
        characters = 0
        readings = 0
        for group in multi:
            voted = vote_text(group.readings) or ""
            readings += len(group.readings)
            if voted == group.expected:
                exact += 1
            errors += edit_distance(group.expected, voted)
            characters += len(group.expected)
        return VoteMetrics(
            groups=len(multi),
            readings=readings,
            exact_matches=exact,
            character_errors=errors,
            characters=characters,
        )


def match_boxes(
    predicted: Sequence[PRect],
    expected: Sequence[PRect],
    *,
    iou_threshold: float = 0.5,
) -> tuple[tuple[int, int], ...]:
    """Greedily match predicted boxes to expected boxes by descending IoU."""
    if not 0.0 < iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be in (0, 1]")
    candidates: list[tuple[float, int, int]] = []
    for predicted_index, predicted_box in enumerate(predicted):
        for expected_index, expected_box in enumerate(expected):
            overlap = iou(predicted_box, expected_box)
            if overlap >= iou_threshold:
                candidates.append((overlap, predicted_index, expected_index))
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    used_predicted: set[int] = set()
    used_expected: set[int] = set()
    matches: list[tuple[int, int]] = []
    for _overlap, predicted_index, expected_index in candidates:
        if predicted_index in used_predicted or expected_index in used_expected:
            continue
        used_predicted.add(predicted_index)
        used_expected.add(expected_index)
        matches.append((predicted_index, expected_index))
    return tuple(matches)


@dataclass(frozen=True, slots=True)
class DetectionReport:
    """Detection recall on the legible set and box precision."""

    legible: int
    detected: int
    predictions: int
    true_positives: int

    def __post_init__(self) -> None:
        for value in (self.legible, self.detected, self.predictions, self.true_positives):
            if value < 0:
                raise ValueError("detection counters must be >= 0")
        if self.detected > self.legible:
            raise ValueError("detected cannot exceed legible")
        if self.true_positives > self.predictions:
            raise ValueError("true_positives cannot exceed predictions")

    @property
    def recall(self) -> float | None:
        return self.detected / self.legible if self.legible else None

    @property
    def precision(self) -> float | None:
        return self.true_positives / self.predictions if self.predictions else None

    @property
    def false_positives(self) -> int:
        return self.predictions - self.true_positives

    def as_dict(self) -> dict[str, float | int | None]:
        return {
            "legible": self.legible,
            "detected": self.detected,
            "recall": round(self.recall, 4) if self.recall is not None else None,
            "predictions": self.predictions,
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "precision": round(self.precision, 4) if self.precision is not None else None,
        }
