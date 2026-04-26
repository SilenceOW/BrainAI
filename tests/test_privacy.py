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
