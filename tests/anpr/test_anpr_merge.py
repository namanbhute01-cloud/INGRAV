"""A-07: registry merge, dedupe and manual correction."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta

import pytest

from anpr_core.registry.merge import (
    apply_manual_correction,
    decide_merge,
    edit_distance,
    merge_record,
)
from anpr_core.types import MergeAction, MergeDecision, PlateAuditEntry
from conftest import BASE_TS, reading, record
from ingrav_contracts.types import PlateStatus


def test_edit_distance() -> None:
    assert edit_distance("ABC", "ABC") == 0
    assert edit_distance("", "ABC") == 3
    assert edit_distance("ABC", "") == 3
    assert edit_distance("KA01AB1234", "KA01AB1284") == 1
    assert edit_distance("KA01AB1234", "KA01AB1200") == 2


def test_exact_reentry_merges_inside_window() -> None:
    existing = [record(plate_id=5, last_seen=BASE_TS - timedelta(seconds=100))]
    decision = decide_merge(reading(), "cam-1", existing, dedupe_window_s=900)
    assert decision.action is MergeAction.MERGE
    assert decision.target_plate_id == 5


def test_exact_reentry_outside_window_creates_new() -> None:
    existing = [record(plate_id=5, last_seen=BASE_TS - timedelta(seconds=901))]
    decision = decide_merge(reading(), "cam-1", existing, dedupe_window_s=900)
    assert decision.action is MergeAction.CREATE
    assert decision.possible_duplicate_of is None


def test_multiple_exact_matches_pick_most_recent() -> None:
    existing = [
        record(plate_id=5, last_seen=BASE_TS - timedelta(seconds=300)),
        record(plate_id=6, last_seen=BASE_TS - timedelta(seconds=100)),
    ]
    decision = decide_merge(reading(), "cam-1", existing)
    assert decision.target_plate_id == 6


def test_exact_match_is_normalised_and_camera_scoped() -> None:
    existing = [record(plate_id=5, text="mh-12 ab 1234")]
    assert decide_merge(reading(), "cam-1", existing).action is MergeAction.MERGE
    assert decide_merge(reading(), "cam-2", existing).action is MergeAction.CREATE


def test_near_match_is_flagged_but_never_merged() -> None:
    existing = [record(plate_id=5, text="KA01AB1234")]
    decision = decide_merge(reading(text="KA01AB1284"), "cam-1", existing)
    assert decision.action is MergeAction.CREATE
    assert decision.possible_duplicate_of == 5
    assert "near_match" in decision.reason


def test_near_match_beyond_flag_distance_is_not_flagged() -> None:
    existing = [record(plate_id=5, text="KA01AB1234")]
    decision = decide_merge(reading(text="KA01AB1200"), "cam-1", existing)
    assert decision.action is MergeAction.CREATE
    assert decision.possible_duplicate_of is None


def test_unreadable_reading_always_creates_a_record() -> None:
    existing = [record(plate_id=5, text="MH12AB1234")]
    decision = decide_merge(reading(text=None, status=PlateStatus.UNREADABLE), "cam-1", existing)
    assert decision.action is MergeAction.CREATE_UNREADABLE
    assert decision.target_plate_id is None


def test_empty_text_reading_is_unreadable() -> None:
    decision = decide_merge(reading(text="", status=PlateStatus.CONFIRMED), "cam-1", [])
    assert decision.action is MergeAction.CREATE_UNREADABLE


def test_merge_requires_a_timestamp() -> None:
    missing = replace(reading(), first_seen=None, last_seen=None)
    with pytest.raises(ValueError, match="first_seen"):
        decide_merge(missing, "cam-1", [])
    with pytest.raises(ValueError, match="dedupe_window_s"):
        decide_merge(reading(), "cam-1", [], dedupe_window_s=-1)
    with pytest.raises(ValueError, match="flag_edit_distance"):
        decide_merge(reading(), "cam-1", [], flag_edit_distance=-1)


def test_merge_record_updates_sightings_and_tracks() -> None:
    existing = record(plate_id=5, sightings=2, track_ids=(1,), confidence=0.7)
    incoming = reading(track_id=2, confidence=0.9, plate_crop="new.jpg")
    merged = merge_record(existing, incoming)
    assert merged.sightings == 3
    assert merged.track_ids == (1, 2)
    assert merged.confidence == pytest.approx(0.9)
    assert merged.text_auto == "MH12AB1234"
    assert merged.status is PlateStatus.CONFIRMED
    assert merged.last_seen == BASE_TS
    assert merged.best_plate_crop == "new.jpg"


def test_merge_record_preserves_manual_text_and_status() -> None:
    existing = replace(
        record(plate_id=5, text="MH12AB9999", status=PlateStatus.MANUAL),
        text_auto="MH12AB1234",
        corrected_by="operator",
        corrected_at=BASE_TS,
    )
    merged = merge_record(existing, reading(text="MH12AB9999"))
    assert merged.text_final == "MH12AB9999"
    assert merged.text_auto == "MH12AB1234"
    assert merged.status is PlateStatus.MANUAL
    assert merged.corrected_by == "operator"


def test_merge_record_status_and_alternatives() -> None:
    existing = record(
        plate_id=5,
        status=PlateStatus.PROVISIONAL,
        confidence=0.5,
        alternatives=(("OLD", 1.0),),
    )
    incoming = reading(status=PlateStatus.PROVISIONAL, confidence=0.4, alternatives=(("X", 1.0),))
    merged = merge_record(existing, incoming)
    assert merged.status is PlateStatus.PROVISIONAL
    assert merged.alternatives == (("OLD", 1.0),)

    higher = record(plate_id=6, confidence=0.5, alternatives=(("OLD", 1.0),))
    merged_high = merge_record(higher, reading(confidence=0.9, alternatives=(("NEW", 1.0),)))
    assert merged_high.alternatives == (("NEW", 1.0),)


def test_merge_record_requires_readable_text() -> None:
    with pytest.raises(ValueError, match="unreadable"):
        merge_record(record(), reading(text=None, status=PlateStatus.UNREADABLE))


def test_manual_correction_preserves_auto_text_and_audits() -> None:
    existing = record(plate_id=5, text="MH12AB1234", text_auto="MH12AB1234")
    corrected, audit = apply_manual_correction(
        existing, " mh-12-ab-9999 ", actor="operator", ts=BASE_TS
    )
    assert corrected.text_final == "MH12AB9999"
    assert corrected.text_auto == "MH12AB1234"
    assert corrected.status is PlateStatus.MANUAL
    assert corrected.confidence == 1.0
    assert corrected.corrected_by == "operator"
    assert corrected.corrected_at == BASE_TS
    assert audit.plate_id == 5
    assert audit.action == "manual_correction"
    assert audit.old_value == "MH12AB1234"
    assert audit.new_value == "MH12AB9999"
    assert audit.actor == "operator"


def test_manual_correction_validation() -> None:
    existing = record()
    with pytest.raises(ValueError, match="letters or digits"):
        apply_manual_correction(existing, " -- ", actor="operator", ts=BASE_TS)
    with pytest.raises(ValueError, match="actor"):
        apply_manual_correction(existing, "MH12AB9999", actor="", ts=BASE_TS)
    with pytest.raises(ValueError, match="timezone-aware"):
        apply_manual_correction(
            existing,
            "MH12AB9999",
            actor="operator",
            ts=BASE_TS.replace(tzinfo=None),
        )


def test_decision_and_audit_invariants() -> None:
    with pytest.raises(ValueError, match="target_plate_id"):
        MergeDecision(action=MergeAction.MERGE)
    with pytest.raises(ValueError, match="possible_duplicate_of"):
        MergeDecision(action=MergeAction.CREATE, possible_duplicate_of=-1)
    with pytest.raises(ValueError, match="plate_id"):
        PlateAuditEntry(-1, "x", None, None, "op", BASE_TS)
    with pytest.raises(ValueError, match="action"):
        PlateAuditEntry(1, "", None, None, "op", BASE_TS)
    with pytest.raises(ValueError, match="actor"):
        PlateAuditEntry(1, "x", None, None, "", BASE_TS)
    with pytest.raises(ValueError, match="timezone-aware"):
        PlateAuditEntry(1, "x", None, None, "op", BASE_TS.replace(tzinfo=None))
