"""Weighted temporal consensus over plate observations.

Pure: observations in, a best reading out.  No clock, no I/O, no model.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ingrav.capabilities.anpr.text.normalize import normalise_text
from ingrav.contracts.types import PlateObservation

DEFAULT_SHARPNESS_REF = 100.0


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return min(max(value, low), high)


def observation_weight(
    observation: PlateObservation,
    *,
    sharpness_ref: float = DEFAULT_SHARPNESS_REF,
) -> float:
    """Per-observation vote weight from OCR confidence and crop quality."""
    text = normalise_text(observation.text_norm)
    if not text:
        return 0.0
    width_factor = _clamp(observation.quality.width_px / 120.0)
    if sharpness_ref <= 0:
        raise ValueError("sharpness_ref must be > 0")
    sharpness_factor = _clamp(observation.quality.sharpness / sharpness_ref)
    return _clamp(observation.ocr_confidence) * width_factor * sharpness_factor


def hamming_distance(left: str, right: str) -> int:
    """Hamming distance for equal-length strings; ``inf`` otherwise."""
    if len(left) != len(right):
        return 2**31 - 1
    return sum(1 for a, b in zip(left, right, strict=True) if a != b)


@dataclass(frozen=True, slots=True)
class ConsensusResult:
    """Best exact text, agreement and optional character-level vote."""

    text: str | None
    weight: float
    agreement: float
    total_weight: float
    frames_used: int
    alternatives: tuple[tuple[str, float], ...] = ()
    char_vote_text: str | None = None
    char_vote_support: float = 0.0
    char_vote_used: bool = False

    def __post_init__(self) -> None:
        if not 0.0 <= self.agreement <= 1.0:
            raise ValueError("agreement must be in [0, 1]")
        if self.weight < 0 or self.total_weight < 0:
            raise ValueError("weights must be >= 0")
        if self.frames_used < 0:
            raise ValueError("frames_used must be >= 0")


@dataclass(frozen=True, slots=True)
class _Group:
    text: str
    weight: float
    count: int


def _groups(observations: Sequence[PlateObservation], sharpness_ref: float) -> list[_Group]:
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for observation in observations:
        text = normalise_text(observation.text_norm)
        weight = observation_weight(observation, sharpness_ref=sharpness_ref)
        if not text or weight <= 0.0:
            continue
        totals[text] = totals.get(text, 0.0) + weight
        counts[text] = counts.get(text, 0) + 1
    return [_Group(text=text, weight=weight, count=counts[text]) for text, weight in totals.items()]


def _char_vote(
    observations: Sequence[PlateObservation],
    best: str,
    *,
    max_hamming: int,
    sharpness_ref: float,
) -> tuple[str, float]:
    """Per-position weighted vote over equal-length candidates near *best*."""
    pool: list[tuple[str, float]] = []
    for observation in observations:
        text = normalise_text(observation.text_norm)
        weight = observation_weight(observation, sharpness_ref=sharpness_ref)
        if not text or weight <= 0.0 or len(text) != len(best):
            continue
        if hamming_distance(text, best) <= max_hamming:
            pool.append((text, weight))
    if not pool:
        return best, 0.0

    characters: list[str] = []
    for position in range(len(best)):
        per_char: dict[str, float] = {}
        for text, weight in pool:
            char = text[position]
            per_char[char] = per_char.get(char, 0.0) + weight
        top_weight = max(per_char.values())
        tied = sorted(char for char, weight in per_char.items() if weight == top_weight)
        if best[position] in tied:
            characters.append(best[position])
        else:
            characters.append(tied[0])
    support = sum(weight for _, weight in pool)
    return "".join(characters), support


def aggregate(
    observations: Sequence[PlateObservation],
    *,
    char_vote: bool = True,
    max_hamming: int = 2,
    top_k: int = 3,
    sharpness_ref: float = DEFAULT_SHARPNESS_REF,
    is_valid_format: Callable[[str], bool] | None = None,
) -> ConsensusResult:
    """Aggregate observations into a best text and alternatives.

    Exact weighted voting determines ``text``/``agreement``.  When enabled, a
    character vote may replace it only if the result is accepted by
    ``is_valid_format`` (when supplied) and its supporting weight is at least
    the exact winner's weight.
    """
    if max_hamming < 0:
        raise ValueError("max_hamming must be >= 0")
    if top_k < 0:
        raise ValueError("top_k must be >= 0")
    groups = _groups(observations, sharpness_ref)
    if not groups:
        return ConsensusResult(
            text=None,
            weight=0.0,
            agreement=0.0,
            total_weight=0.0,
            frames_used=0,
        )

    groups.sort(key=lambda group: (-group.weight, -group.count, group.text))
    best = groups[0]
    total = sum(group.weight for group in groups)
    agreement = _clamp(best.weight / total) if total > 0 else 0.0
    alternatives = tuple((group.text, group.weight) for group in groups[1 : 1 + top_k])
    frames_used = sum(group.count for group in groups)

    char_text: str | None = None
    char_support = 0.0
    used = False
    if char_vote:
        char_text, char_support = _char_vote(
            observations,
            best.text,
            max_hamming=max_hamming,
            sharpness_ref=sharpness_ref,
        )
        valid = is_valid_format(char_text) if is_valid_format is not None else True
        if char_text != best.text and valid and char_support >= best.weight:
            used = True

    final_text = char_text if used and char_text is not None else best.text
    final_weight = best.weight
    if final_text != best.text:
        final_weight = max(
            (group.weight for group in groups if group.text == final_text),
            default=best.weight,
        )
    return ConsensusResult(
        text=final_text,
        weight=final_weight,
        agreement=agreement,
        total_weight=total,
        frames_used=frames_used,
        alternatives=alternatives,
        char_vote_text=char_text,
        char_vote_support=char_support,
        char_vote_used=used,
    )
