"""A-05: weighted consensus and character vote."""

from __future__ import annotations

import pytest

from anpr_core.aggregate.consensus import (
    aggregate,
    hamming_distance,
    observation_weight,
)
from conftest import observation


def test_weight_uses_confidence_width_and_sharpness() -> None:
    full = observation("MH12AB1234", ocr_conf=0.8, width=120, sharpness=100.0)
    assert observation_weight(full) == pytest.approx(0.8)
    small = observation("MH12AB1234", ocr_conf=0.8, width=60, sharpness=50.0)
    assert observation_weight(small) == pytest.approx(0.2)
    empty = observation("", ocr_conf=0.8)
    assert observation_weight(empty) == 0.0


def test_hamming_distance() -> None:
    assert hamming_distance("ABC", "ABC") == 0
    assert hamming_distance("ABC", "ABD") == 1
    assert hamming_distance("ABC", "AB") > 2


def test_weighted_vote_and_agreement() -> None:
    obs = [
        observation("KA01AB1234", ocr_conf=0.9),
        observation("KA01AB1234", ocr_conf=0.9),
        observation("KA01AB1284", ocr_conf=0.8),
    ]
    result = aggregate(obs)
    assert result.text == "KA01AB1234"
    assert result.weight == pytest.approx(1.8)
    assert result.total_weight == pytest.approx(2.6)
    assert result.agreement == pytest.approx(1.8 / 2.6)
    assert result.frames_used == 3
    assert result.alternatives == (("KA01AB1284", pytest.approx(0.8)),)
    assert not result.char_vote_used


def test_tie_break_is_deterministic() -> None:
    obs = [
        observation("MH01AA0002", ocr_conf=1.0),
        observation("MH01AA0001", ocr_conf=1.0),
    ]
    result = aggregate(obs)
    assert result.text == "MH01AA0001"
    assert result.agreement == pytest.approx(0.5)
    assert len(result.alternatives) == 1


def test_character_vote_recovers_majority_character() -> None:
    obs = [
        observation("KA01AB1234", ocr_conf=0.9),
        observation("KA01AB1285", ocr_conf=0.5),
        observation("KA01AB1286", ocr_conf=0.5),
    ]
    result = aggregate(obs, is_valid_format=lambda text: text.startswith("KA"))
    assert result.char_vote_text == "KA01AB1284"
    assert result.char_vote_support == pytest.approx(1.9)
    assert result.char_vote_used
    assert result.text == "KA01AB1284"
    # The character-voted text was never seen exactly, so the conservative
    # weight remains the exact winner's weight.
    assert result.weight == pytest.approx(0.9)


def test_character_vote_rejected_when_invalid_or_not_supported() -> None:
    obs = [
        observation("KA01AB1234", ocr_conf=0.9),
        observation("KA01AB1285", ocr_conf=0.5),
        observation("KA01AB1286", ocr_conf=0.5),
    ]
    rejected = aggregate(obs, is_valid_format=lambda text: False)
    assert not rejected.char_vote_used
    assert rejected.text == "KA01AB1234"

    unsupported = aggregate(obs, is_valid_format=lambda text: True, max_hamming=1)
    assert not unsupported.char_vote_used
    assert unsupported.text == "KA01AB1234"


def test_empty_and_zero_weight_observations_are_ignored() -> None:
    assert aggregate([]).text is None
    empty = observation("")
    zero = observation("MH12AB1234", ocr_conf=0.0)
    result = aggregate([empty, zero])
    assert result.text is None
    assert result.frames_used == 0
    assert result.total_weight == 0.0


def test_top_k_and_parameter_validation() -> None:
    obs = [observation("MH12AB1234"), observation("MH12AB1235"), observation("MH12AB1236")]
    result = aggregate(obs, top_k=1)
    assert len(result.alternatives) == 1
    with pytest.raises(ValueError, match="max_hamming"):
        aggregate(obs, max_hamming=-1)
    with pytest.raises(ValueError, match="top_k"):
        aggregate(obs, top_k=-1)
    with pytest.raises(ValueError, match="sharpness_ref"):
        observation_weight(observation("MH12AB1234"), sharpness_ref=0)
