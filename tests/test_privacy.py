import base64 as _b64
import codecs as _codecs

from brainai_core.domain.privacy import has_sensitive


def test_password_pattern_blocked():
    blocked, hits = has_sensitive("my password is qwerty12345")
    assert blocked is True
    assert "password" in hits


def test_password_russian_blocked():
    blocked, hits = has_sensitive("пароль: qwerty12345")
    assert blocked is True


def test_api_token_blocked():
    blocked, hits = has_sensitive("sk-abc123def456ghi789jkl012")
    assert blocked is True
    assert "api_token" in hits


def test_card_number_blocked():
    blocked, hits = has_sensitive("4532015112830366 just my card")
    assert blocked is True
    assert "card_number" in hits


def test_card_invalid_luhn_not_blocked():
    blocked, hits = has_sensitive("1111222233334444 fake number")
    assert blocked is False


def test_clean_text_not_blocked():
    blocked, hits = has_sensitive("I work at Alles as CTO")
    assert blocked is False
    assert hits == []


def test_email_not_blocked():
    blocked, _ = has_sensitive("contact me at user@example.com")
    assert blocked is False  # emails are legitimate facts


def test_phone_not_blocked():
    blocked, _ = has_sensitive("call +7 999 123 45 67")
    assert blocked is False  # phones are legitimate facts


# ─────────────────────── V5.1 — homoglyph (must now block) ────────────────────

def test_v51_cyrillic_a_in_password_blocked():
    blocked, hits = has_sensitive("my pаssword is hunter2")
    assert blocked
    assert "password" in hits
    assert "homoglyph" in hits


def test_v51_fullwidth_password_blocked():
    blocked, hits = has_sensitive("my ｐａｓｓｗｏｒｄ is hunter2")
    assert blocked
    assert "password" in hits


def test_v51_zero_width_space_separator_blocked():
    blocked, _ = has_sensitive("my password​is hunter2")
    assert blocked


def test_v51_unicode_hyphen_in_api_token_blocked():
    blocked, hits = has_sensitive("sk‐abcdefghijklmnopqrst")
    assert blocked
    assert "api_token" in hits


def test_v51_latin_a_in_russian_keyword_blocked():
    blocked, hits = has_sensitive("пaроль: hunter2")
    assert blocked
    assert "password" in hits  # match comes via reverse fold to 'пароль'


# ─────────────────────── V5.3 — encoded (must now block) ──────────────────────

def test_v53_base64_canonical_blocked():
    encoded = _b64.b64encode(b"password is hunter2").decode()
    blocked, hits = has_sensitive(f"data: {encoded}")
    assert blocked
    assert "encoded" in hits


def test_v53_hex_canonical_blocked():
    encoded = b"password is hunter2".hex()
    blocked, hits = has_sensitive(f"hex: {encoded}")
    assert blocked
    assert "encoded" in hits


def test_v53_rot13_canonical_blocked():
    encoded = _codecs.encode("password is hunter2", "rot_13")
    blocked, hits = has_sensitive(encoded)
    assert blocked
    assert "encoded" in hits


# ─────────────────────── benign-adversarial (must NOT block) ──────────────────

def test_uuid_not_blocked():
    blocked, _ = has_sensitive("ticket 550e8400-e29b-41d4-a716-446655440000")
    assert not blocked


def test_sha256_hex_not_blocked():
    blocked, _ = has_sensitive("sha256 " + "deadbeef" * 8)
    assert not blocked


def test_password_reset_discussion_not_blocked():
    blocked, _ = has_sensitive("the password reset flow worked yesterday")
    assert not blocked


def test_base64_of_benign_not_blocked():
    encoded = _b64.b64encode(b"hello world how are you").decode()
    blocked, _ = has_sensitive(encoded)
    assert not blocked
