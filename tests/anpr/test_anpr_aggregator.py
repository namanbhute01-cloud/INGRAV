"""A-06: aggregator lifecycle, unreadable passes, buffer cap and early stop."""

from __future__ import annotations

import pytest

from anpr_core.aggregate.aggregator import AnprAggregator, ConsensusPolicy
from conftest import BASE_TS, STATE_CODES, observation, quality
from ingrav_contracts.types import PlateStatus


def _aggregator(**overrides: object) -> AnprAggregator:
    values: dict[str, object] = {
        "min_frames": 3,
        "min_agreement": 0.60,
        "min_weight": 0.0,
        "char_vote": False,
        "buffer_cap": 40,
        "stop_after_confirmed_extra": 2,
    }
    values.update(overrides)
    return AnprAggregator(ConsensusPolicy(**values), STATE_CODES)  # type: ignore[arg-type]


def test_live_provisional_to_confirmed_and_finalise_idempotent() -> None:
    aggregator = _aggregator()
    readings = [aggregator.add(observation("MH12AB1234", ocr_conf=0.9)) for _ in range(3)]
    assert readings[0].status is PlateStatus.PROVISIONAL
    assert readings[0].frames_used == 1
    assert readings[1].status is PlateStatus.PROVISIONAL
    assert readings[2].status is PlateStatus.CONFIRMED
    assert readings[2].text_final == "MH12AB1234"
    assert readings[2].agreement == pytest.approx(1.0)
    assert readings[2].first_seen == BASE_TS
    assert readings[2].last_seen == BASE_TS
    assert not aggregator.should_stop(1)

    final = aggregator.finalise(1)
    assert final.status is PlateStatus.CONFIRMED
    assert aggregator.finalise(1) == final
    assert aggregator.is_finalised(1)
    assert aggregator.live_reading(1) == final

    with pytest.raises(ValueError, match="already finalised"):
        aggregator.add(observation("MH12AB1234"))


def test_disagreement_or_insufficient_frames_stays_provisional() -> None:
    strict = _aggregator(min_agreement=0.8)
    for text in ("MH12AB1234", "MH12AB1234", "MH12AB1284"):
        strict.add(observation(text, ocr_conf=0.9))
    assert strict.live_reading(1).status is PlateStatus.PROVISIONAL  # type: ignore[union-attr]

    slow = _aggregator(min_frames=5)
    slow.add(observation("MH12AB1234"))
    slow.add(observation("MH12AB1234"))
    final = slow.finalise(1)
    assert final.status is PlateStatus.PROVISIONAL
    assert final.text_final == "MH12AB1234"


def test_unreadable_finalisation_keeps_record_fields() -> None:
    aggregator = _aggregator(min_frames=1)
    aggregator.add(observation("", ocr_conf=0.4, crop="plate.jpg"))
    final = aggregator.finalise(1)
    assert final.status is PlateStatus.UNREADABLE
    assert final.text_final is None
    assert final.valid_format == "none"
    assert final.best_plate_crop == "plate.jpg"


def test_no_observation_track_still_finalises_unreadable() -> None:
    aggregator = _aggregator()
    aggregator.ensure_track(7)
    final = aggregator.finalise(7, fallback_ts=BASE_TS)
    assert final.status is PlateStatus.UNREADABLE
    assert final.frames_used == 0
    assert final.first_seen == BASE_TS

    aggregator.ensure_track(8)
    with pytest.raises(ValueError, match="fallback_ts"):
        aggregator.finalise(8)


def test_unknown_format_text_is_preserved_as_provisional() -> None:
    # The format classifier is India-specific.  A clearly read foreign plate
    # must stay visible for the operator instead of being thrown away.
    aggregator = _aggregator(min_frames=1, min_weight=0.0)
    aggregator.add(observation("WD9123A", ocr_conf=0.99))
    assert aggregator.live_reading(1).status is PlateStatus.PROVISIONAL  # type: ignore[union-attr]
    final = aggregator.finalise(1)
    assert final.status is PlateStatus.PROVISIONAL
    assert final.text_final == "WD9123A"
    assert final.valid_format == "none"
    assert final.confidence == pytest.approx(0.99)


def test_early_stop_after_confirmed_extra_budget() -> None:
    aggregator = _aggregator(min_frames=2, stop_after_confirmed_extra=1)
    aggregator.add(observation("MH12AB1234"))
    aggregator.add(observation("MH12AB1234"))
    assert aggregator.live_reading(1).status is PlateStatus.CONFIRMED  # type: ignore[union-attr]
    assert not aggregator.should_stop(1)
    aggregator.add(observation("MH12AB1234"))
    assert aggregator.should_stop(1)
    assert aggregator.should_stop(999)


def test_buffer_cap_keeps_best_observations() -> None:
    aggregator = _aggregator(buffer_cap=5)
    for index in range(10):
        aggregator.add(observation("MH12AB1234", frame_seq=index, ocr_conf=0.5))
    buffered = aggregator.observations(1)
    assert len(buffered) == 5
    assert [obs.frame_seq for obs in buffered] == [5, 6, 7, 8, 9]


def test_best_plate_and_vehicle_crops() -> None:
    aggregator = _aggregator()
    aggregator.add(observation("MH12AB1234", width=60, crop="small.jpg"))
    aggregator.add(observation("MH12AB1234", width=120, crop="big.jpg"))
    aggregator.add(observation("MH12AB1234", width=90, crop="medium.jpg"))
    reading_value = aggregator.live_reading(1)
    assert reading_value.best_plate_crop == "big.jpg"  # type: ignore[union-attr]

    aggregator.set_vehicle_crop(1, "vehicle.jpg")
    assert aggregator.finalise(1).best_vehicle_crop == "vehicle.jpg"


def test_character_vote_lifecycle() -> None:
    aggregator = _aggregator(char_vote=True, min_agreement=0.3)
    aggregator.add(observation("KA01AB1234", ocr_conf=0.9))
    aggregator.add(observation("KA01AB1285", ocr_conf=0.5))
    reading_value = aggregator.add(observation("KA01AB1286", ocr_conf=0.5))
    assert reading_value.text_final == "KA01AB1284"
    assert reading_value.status is PlateStatus.CONFIRMED


def test_track_management_and_validation() -> None:
    aggregator = _aggregator()
    with pytest.raises(ValueError, match="track_id"):
        aggregator.add(observation("MH12AB1234", track_id=None))
    with pytest.raises(ValueError, match="track_id"):
        aggregator.ensure_track(-1)

    aggregator.add(observation("MH12AB1234"))
    assert aggregator.track_ids() == (1,)
    aggregator.forget(1)
    assert aggregator.track_ids() == ()
    aggregator.add(observation("MH12AB1234"))
    aggregator.reset()
    assert aggregator.track_ids() == ()


def test_policy_validation() -> None:
    with pytest.raises(ValueError, match="min_frames"):
        ConsensusPolicy(min_frames=0)
    with pytest.raises(ValueError, match="min_agreement"):
        ConsensusPolicy(min_agreement=1.5)
    with pytest.raises(ValueError, match="min_weight"):
        ConsensusPolicy(min_weight=-1)
    with pytest.raises(ValueError, match="buffer_cap"):
        ConsensusPolicy(buffer_cap=0)
    with pytest.raises(ValueError, match="stop_after_confirmed_extra"):
        ConsensusPolicy(stop_after_confirmed_extra=-1)


def test_quality_fields_are_carried_into_readings() -> None:
    aggregator = _aggregator(min_frames=1)
    reading_value = aggregator.add(
        observation("MH12AB1234", plate_quality=quality(width=100, sharpness=80.0))
    )
    assert reading_value.confidence == pytest.approx(0.6)
    assert reading_value.frames_used == 1
