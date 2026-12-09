"""Pure registry merge, dedupe and manual-correction rules.

Same-pass rows are owned by the track id.  Re-entry is merged only on an exact
plate match inside the dedupe window; near matches (edit distance 1 by default)
are *flagged*, never silently merged.  Unreadable passes always create a row.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime

from ingrav.capabilities.anpr.text.normalize import normalise_text
from ingrav.capabilities.anpr.types import MergeAction, MergeDecision, PlateAuditEntry
from ingrav.contracts.types import PlateReading, PlateRecord, PlateStatus


def edit_distance(left: str, right: str) -> int:
    """Levenshtein distance between two strings."""
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, start=1):
        current = [i]
        for j, right_char in enumerate(right, start=1):
            insertion = current[j - 1] + 1
            deletion = previous[j] + 1
            substitution = previous[j - 1] + (left_char != right_char)
            current.append(min(insertion, deletion, substitution))
        previous = current
    return previous[-1]


def _within_window(reading_ts: datetime, record_ts: datetime, window_s: float) -> bool:
    delta = (reading_ts - record_ts).total_seconds()
    return 0.0 <= delta <= window_s


def decide_merge(
    reading: PlateReading,
    camera_id: str,
    existing: Sequence[PlateRecord],
    *,
    dedupe_window_s: float = 900.0,
    flag_edit_distance: int = 1,
) -> MergeDecision:
    """Choose create / merge / near-match flag for one finished reading."""
    if dedupe_window_s < 0:
        raise ValueError("dedupe_window_s must be >= 0")
    if flag_edit_distance < 0:
        raise ValueError("flag_edit_distance must be >= 0")

    if reading.status is PlateStatus.UNREADABLE or reading.text_final is None:
        return MergeDecision(action=MergeAction.CREATE_UNREADABLE, reason="unreadable")

    text = normalise_text(reading.text_final)
    if not text:
        return MergeDecision(action=MergeAction.CREATE_UNREADABLE, reason="empty_text")

    reading_ts = reading.last_seen or reading.first_seen
    if reading_ts is None:
        raise ValueError("reading must carry first_seen or last_seen")

    same_camera = [
        record
        for record in existing
        if record.camera_id == camera_id
        and _within_window(reading_ts, record.last_seen, dedupe_window_s)
    ]

    exact = [
        record
        for record in same_camera
        if record.text_final is not None and normalise_text(record.text_final) == text
    ]
    if exact:
        target = max(exact, key=lambda record: (record.last_seen, record.plate_id))
        return MergeDecision(
            action=MergeAction.MERGE,
            target_plate_id=target.plate_id,
            reason="exact_reentry",
        )

    if flag_edit_distance:
        near: list[tuple[int, datetime, int, PlateRecord]] = []
        for record in same_camera:
            if record.text_final is None:
                continue
            distance = edit_distance(text, normalise_text(record.text_final))
            if 0 < distance <= flag_edit_distance:
                near.append((distance, record.last_seen, record.plate_id, record))
        if near:
            distance, _, _, record = min(near, key=lambda item: (item[0], item[1], item[2]))
            return MergeDecision(
                action=MergeAction.CREATE,
                possible_duplicate_of=record.plate_id,
                reason=f"near_match_distance_{distance}",
            )

    return MergeDecision(action=MergeAction.CREATE, reason="new")


def merge_record(record: PlateRecord, reading: PlateReading) -> PlateRecord:
    """Return *record* updated with one exact re-entry reading."""
    if reading.text_final is None:
        raise ValueError("cannot merge an unreadable reading by text")
    track_ids = list(record.track_ids)
    if reading.track_id not in track_ids:
        track_ids.append(reading.track_id)

    if record.status is PlateStatus.MANUAL:
        status = PlateStatus.MANUAL
    elif record.status is PlateStatus.CONFIRMED or reading.status is PlateStatus.CONFIRMED:
        status = PlateStatus.CONFIRMED
    else:
        status = PlateStatus.PROVISIONAL

    latest_confidence = max(record.confidence, reading.confidence)
    if reading.confidence >= record.confidence:
        alternatives = reading.alternatives
    else:
        alternatives = record.alternatives

    return replace(
        record,
        text_auto=record.text_auto or reading.text_final,
        text_final=record.text_final if record.status is PlateStatus.MANUAL else reading.text_final,
        status=status,
        confidence=latest_confidence,
        sightings=record.sightings + 1,
        track_ids=tuple(track_ids),
        last_seen=max(record.last_seen, reading.last_seen or record.last_seen),
        alternatives=alternatives,
        best_plate_crop=reading.best_plate_crop or record.best_plate_crop,
        best_vehicle_crop=reading.best_vehicle_crop or record.best_vehicle_crop,
    )


def apply_manual_correction(
    record: PlateRecord,
    new_text: str,
    *,
    actor: str,
    ts: datetime,
) -> tuple[PlateRecord, PlateAuditEntry]:
    """Correct a row without losing the original ``text_auto`` value."""
    if not actor:
        raise ValueError("actor must not be empty")
    if ts.tzinfo is None or ts.utcoffset() is None:
        raise ValueError("correction timestamp must be timezone-aware")
    text = normalise_text(new_text)
    if not text:
        raise ValueError("corrected plate text must contain letters or digits")

    corrected = replace(
        record,
        text_final=text,
        status=PlateStatus.MANUAL,
        confidence=1.0,
        corrected_by=actor,
        corrected_at=ts,
    )
    audit = PlateAuditEntry(
        plate_id=record.plate_id,
        action="manual_correction",
        old_value=record.text_final,
        new_value=text,
        actor=actor,
        ts=ts,
    )
    return corrected, audit
