"""Unit tests for privacy_normalize — V5.1 fix coverage."""

from brainai_core.domain.privacy_normalize import (
    normalize_basic, normalize_confusable, normalize_to_cyrillic,
)


def test_basic_nfkc_fullwidth():
    assert "password" in normalize_basic("ｐａｓｓｗｏｒｄ")


def test_basic_casefold():
    assert normalize_basic("PASSWORD") == "password"


def test_basic_replaces_invisibles_with_space():
    out = normalize_basic("password​is hunter2")
    assert "password is" in out
    assert "passwordis" not in out


def test_basic_soft_hyphen_replaced():
    out = normalize_basic("PASSWORD­is hunter2")
    assert "password is" in out


def test_basic_unicode_hyphen_to_ascii():
    out = normalize_basic("sk‐abcdefghijklmnopqrst")
    assert "sk-abcdefghijklmnopqrst" in out


def test_basic_preserves_cyrillic():
    assert "пароль" in normalize_basic("ПАРОЛЬ qwerty")


def test_confusable_cyrillic_to_latin():
    out = normalize_confusable("my pаssword is hunter2")
    assert "password" in out


def test_confusable_greek_to_latin():
    out = normalize_confusable("my pαssword is hunter2")
    assert "password" in out


def test_to_cyrillic_latin_a_to_russian():
    out = normalize_to_cyrillic("пaроль: hunter2")
    assert "пароль" in out


def test_to_cyrillic_does_not_break_latin_is_connector():
    out = normalize_to_cyrillic("пaроль is qwerty12345")
    assert " is " in out


def test_to_cyrillic_narrow_fold_only():
    out = normalize_to_cyrillic("witsyt")
    assert out == "witsyt"
