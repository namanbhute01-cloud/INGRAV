"""A-08: scheduler cadence, OCR interval, budget and crop selection."""

from __future__ import annotations

from datetime import timedelta

import pytest

from anpr_core.scheduler import OcrScheduler, SchedulePolicy, crop_quality_score
from conftest import BASE_TS, observation, quality


def _policy(**overrides: object) -> SchedulePolicy:
    values: dict[str, object] = {
        "detect_every_n_samples": 1,
        "ocr_min_interval_s": 0.3,
        "max_ocr_per_track": 5,
        "buffer_cap": 40,
    }
    values.update(overrides)
    return SchedulePolicy(**values)  # type: ignore[arg-type]


def test_detector_cadence() -> None:
    scheduler = OcrScheduler(_policy(detect_every_n_samples=3))
    assert [scheduler.should_detect(1, BASE_TS) for _ in range(7)] == [
        True,
        False,
        False,
        True,
        False,
        False,
        True,
    ]


def test_ocr_interval() -> None:
    scheduler = OcrScheduler(_policy(ocr_min_interval_s=0.3))
    scheduler.offer_candidate(1, observation("", frame_seq=1))
    assert scheduler.next_ocr(1, BASE_TS) is not None

    scheduler.offer_candidate(1, observation("", frame_seq=2))
    assert scheduler.next_ocr(1, BASE_TS + timedelta(seconds=0.2)) is None
    assert scheduler.next_ocr(1, BASE_TS + timedelta(seconds=0.3)) is not None


def test_ocr_budget_and_stop() -> None:
    scheduler = OcrScheduler(_policy(max_ocr_per_track=2, ocr_min_interval_s=0))
    for index in range(3):
        scheduler.offer_candidate(1, observation("", frame_seq=index))
    assert scheduler.next_ocr(1, BASE_TS) is not None
    assert scheduler.next_ocr(1, BASE_TS + timedelta(seconds=1)) is not None
    assert scheduler.next_ocr(1, BASE_TS + timedelta(seconds=2)) is None
    assert scheduler.attempts(1) == 2
    assert scheduler.pending(1) == 1

    scheduler.offer_candidate(2, observation("", track_id=2))
    assert scheduler.next_ocr(2, BASE_TS, stop=True) is None


def test_best_quality_crop_is_chosen_before_latest() -> None:
    scheduler = OcrScheduler(_policy(ocr_min_interval_s=0))
    scheduler.offer_candidate(
        1,
        observation(
            "",
            frame_seq=1,
            plate_quality=quality(width=60, sharpness=60.0),
        ),
    )
    scheduler.offer_candidate(
        1,
        observation(
            "",
            frame_seq=2,
            plate_quality=quality(width=120, sharpness=100.0),
        ),
    )
    chosen = scheduler.next_ocr(1, BASE_TS)
    assert chosen is not None
    assert chosen.frame_seq == 2
    assert scheduler.pending(1) == 1


def test_rejected_quality_is_not_buffered() -> None:
    scheduler = OcrScheduler(_policy())
    rejected = observation("", plate_quality=quality(passed=False))
    assert scheduler.offer_candidate(1, rejected) is False
    assert scheduler.pending(1) == 0
    assert scheduler.next_ocr(1, BASE_TS) is None


def test_buffer_cap_keeps_best_scores() -> None:
    scheduler = OcrScheduler(_policy(buffer_cap=2, ocr_min_interval_s=0))
    scheduler.offer_candidate(
        1, observation("", frame_seq=1, plate_quality=quality(width=60, sharpness=60.0))
    )
    scheduler.offer_candidate(
        1, observation("", frame_seq=2, plate_quality=quality(width=120, sharpness=100.0))
    )
    scheduler.offer_candidate(
        1, observation("", frame_seq=3, plate_quality=quality(width=90, sharpness=100.0))
    )
    assert scheduler.pending(1) == 2
    assert scheduler.next_ocr(1, BASE_TS).frame_seq == 2  # type: ignore[union-attr]
    assert scheduler.next_ocr(1, BASE_TS).frame_seq == 3  # type: ignore[union-attr]


def test_track_validation_and_reset() -> None:
    scheduler = OcrScheduler(_policy())
    with pytest.raises(ValueError, match="different track"):
        scheduler.offer_candidate(1, observation("", track_id=2))
    with pytest.raises(ValueError, match="track_id"):
        scheduler.should_detect(-1, BASE_TS)

    scheduler.offer_candidate(1, observation(""))
    assert scheduler.pending(1) == 1
    scheduler.reset(1)
    assert scheduler.pending(1) == 0
    scheduler.offer_candidate(2, observation("", track_id=2))
    scheduler.reset_all()
    assert scheduler.pending(2) == 0


def test_naive_timestamps_are_rejected() -> None:
    scheduler = OcrScheduler(_policy())
    naive = BASE_TS.replace(tzinfo=None)
    with pytest.raises(ValueError, match="timezone-aware"):
        scheduler.should_detect(1, naive)
    with pytest.raises(ValueError, match="timezone-aware"):
        scheduler.next_ocr(1, naive)
    with pytest.raises(ValueError, match="timezone-aware"):
        scheduler.offer_candidate(1, observation("", ts=naive))


def test_crop_quality_score() -> None:
    good = crop_quality_score(quality(width=120, sharpness=100.0, brightness=128.0))
    assert good == pytest.approx(1.0)
    dark = crop_quality_score(quality(width=120, sharpness=100.0, brightness=0.0))
    assert dark == pytest.approx(0.0)
    with pytest.raises(ValueError, match="sharpness_ref"):
        crop_quality_score(quality(), sharpness_ref=0)


def test_policy_validation() -> None:
    with pytest.raises(ValueError, match="detect_every_n_samples"):
        SchedulePolicy(detect_every_n_samples=0)
    with pytest.raises(ValueError, match="ocr_min_interval_s"):
        SchedulePolicy(ocr_min_interval_s=-1)
    with pytest.raises(ValueError, match="max_ocr_per_track"):
        SchedulePolicy(max_ocr_per_track=0)
    with pytest.raises(ValueError, match="buffer_cap"):
        SchedulePolicy(buffer_cap=0)
    with pytest.raises(ValueError, match="sharpness_ref"):
        SchedulePolicy(sharpness_ref=0)
