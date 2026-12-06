"""A-01: text normalisation."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from anpr_core.text.normalize import is_normalised, normalise_text

ALLOWED = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")


def test_normalise_uppercases_and_removes_separators() -> None:
    assert normalise_text("  mh-12 ab 1234 ") == "MH12AB1234"
    assert normalise_text("ka.01/ab\\1234") == "KA01AB1234"
    assert normalise_text("dl1cab1234\n") == "DL1CAB1234"
    assert normalise_text("") == ""
    assert normalise_text("... ---") == ""


def test_normalise_drops_non_ascii_without_transliteration() -> None:
    assert normalise_text("MH\u0967\u0968AB1234") == "MHAB1234"
    assert normalise_text("ß") == ""
    assert normalise_text("\uff21\uff22\uff11\uff12") == ""


def test_is_normalised() -> None:
    assert is_normalised("MH12AB1234")
    assert not is_normalised("mh12ab1234")
    assert not is_normalised("MH-12")
    assert not is_normalised("")


def test_non_string_rejected() -> None:
    with pytest.raises(TypeError):
        normalise_text(b"MH12AB1234")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        normalise_text(None)  # type: ignore[arg-type]


@given(st.text())
@settings(max_examples=200)
def test_properties_idempotent_charset_safe_never_lengthens(raw: str) -> None:
    result = normalise_text(raw)
    assert set(result) <= ALLOWED
    assert len(result) <= len(raw)
    assert normalise_text(result) == result
