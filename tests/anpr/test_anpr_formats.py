"""A-02/A-03: Indian formats, state codes and confusable correction."""

from __future__ import annotations

from pathlib import Path

import pytest

from anpr_core.text.formats_in import (
    CorrectionResult,
    PlateFormat,
    classify_text,
    correct_confusables,
)
from anpr_core.text.normalize import normalise_text
from anpr_core.text.state_codes import (
    load_state_codes,
    load_state_codes_from,
    state_codes_subset,
)
from conftest import STATE_CODES


def test_state_code_file_loads_current_and_legacy_codes() -> None:
    codes = load_state_codes()
    assert {"MH", "KA", "DL", "TS", "LA"} <= codes
    assert {"OR", "UA", "DN"} <= codes
    assert all(len(code) == 2 and code.isalpha() for code in codes)
    assert state_codes_subset(["mh", "ka"]) == frozenset({"MH", "KA"})
    assert load_state_codes_from({"codes": ["mh"], "legacy": ["or"]}) == frozenset({"MH", "OR"})


def test_state_code_loader_rejects_bad_data(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("codes: [M1]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid state code"):
        load_state_codes(bad)

    empty = tmp_path / "empty.yaml"
    empty.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no state codes"):
        load_state_codes(empty)

    not_mapping = tmp_path / "list.yaml"
    not_mapping.write_text("- MH\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_state_codes(not_mapping)

    wrong_type = tmp_path / "wrong.yaml"
    wrong_type.write_text("codes: nope\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a list"):
        load_state_codes(wrong_type)

    with pytest.raises(ValueError, match="invalid state code"):
        state_codes_subset(["M1"])


@pytest.mark.parametrize(
    ("text", "kind", "state", "rto", "series", "number"),
    [
        ("MH12AB1234", "standard", "MH", "12", "AB", "1234"),
        ("DL1CAB1234", "standard", "DL", "1", "CAB", "1234"),
        ("KA01A1234", "standard", "KA", "01", "A", "1234"),
        ("up32ab1234", "standard", "UP", "32", "AB", "1234"),
        ("22BH1234AB", "bh", None, "22", "AB", "1234"),
        ("07BH1234A", "bh", None, "07", "A", "1234"),
        ("ZZ12AB1234", "relaxed", "ZZ", "12", "AB", "1234"),
        ("MH12AB123", "relaxed", None, None, None, None),
        ("MH12A123", "relaxed", None, None, None, None),
        ("HELLO", "none", None, None, None, None),
        ("TEMP123", "none", None, None, None, None),
        ("MH12AB12345", "none", None, None, None, None),
        ("MH12AB", "none", None, None, None, None),
    ],
)
def test_format_table(
    text: str,
    kind: str,
    state: str | None,
    rto: str | None,
    series: str | None,
    number: str | None,
) -> None:
    info = classify_text(text, STATE_CODES)
    assert info.kind == kind
    assert info.state_code == state
    assert info.rto == rto
    assert info.series == series
    assert info.number == number
    assert info.text == text.upper().replace(" ", "")
    assert info.readable is (kind != "none")


def test_unknown_state_is_relaxed_not_rejected() -> None:
    info = classify_text("ZZ12AB1234", frozenset())
    assert info.kind == "relaxed"
    assert info.state_code == "ZZ"
    assert info.readable


def test_non_standard_plate_is_kept_as_none() -> None:
    info = classify_text("TEMP1234", STATE_CODES)
    assert info.kind == "none"
    assert not info.readable
    assert info.text == "TEMP1234"


def test_plate_format_rejects_unknown_kind() -> None:
    with pytest.raises(ValueError, match="unknown plate format"):
        PlateFormat(text="MH12AB1234", kind="maybe")


@pytest.mark.parametrize(
    ("raw", "expected", "corrected"),
    [
        ("MH12AB123O", "MH12AB1230", True),  # O -> 0 in digit slot
        ("MH12A81234", "MH12AB1234", True),  # 8 -> B in letter slot
        ("MHL2AB1234", "MH12AB1234", True),  # L -> 1 in digit slot
        ("22BH1234A8", "22BH1234AB", True),  # 8 -> B in series slot
        ("MH12AB1234", "MH12AB1234", False),  # already valid
        ("ZZ12A81234", "ZZ12AB1234", True),  # unknown state stays relaxed
        ("MH12A8123", "MH12A8123", False),  # still not a valid plate shape
        ("NOTAPLATE", "NOTAPLATE", False),  # no plausible slot structure
    ],
)
def test_confusable_correction_only_when_valid(raw: str, expected: str, corrected: bool) -> None:
    result = correct_confusables(raw, STATE_CODES)
    assert isinstance(result, CorrectionResult)
    assert result.text == expected
    assert result.corrected is corrected
    assert result.original == raw
    if corrected:
        assert result.format.kind in {"standard", "bh", "relaxed"}
    else:
        assert result.text == normalise_text(result.original)


def test_confusable_correction_preserves_raw_and_normalises() -> None:
    result = correct_confusables(" mh-12 ab 123o ", STATE_CODES)
    assert result.original == " mh-12 ab 123o "
    assert result.text == "MH12AB1230"
    assert result.corrected


def test_correction_result_invariants() -> None:
    info = classify_text("MH12AB1234", STATE_CODES)
    with pytest.raises(ValueError, match="must be normalised"):
        CorrectionResult(text="mh12ab1234", original="mh12ab1234", format=info, corrected=False)
    with pytest.raises(ValueError, match="must differ"):
        CorrectionResult(text="MH12AB1234", original="MH12AB1234", format=info, corrected=True)
