"""B5 — Vendored copy of v0.2 has_sensitive() for honest A/B benchmarking.

Identical to src/brainai_core/domain/privacy.py. Kept here so the experiment
runs without importing the production package and accidentally measuring
side-effects."""

import re

_PASSWORD_RE = re.compile(
    r"(password|pwd|пароль)(?:\s*[:=]\s*|\s+(?:is|was)\s+)(\S{6,})",
    re.IGNORECASE,
)
_API_TOKEN_RE = re.compile(
    r"\b(sk|pk|tk)[-_][a-zA-Z0-9_-]{16,}\b"
)
_CARD_DIGITS_RE = re.compile(r"\b\d{13,19}\b")


def _luhn_valid(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def has_sensitive_v02(text: str) -> tuple[bool, list[str]]:
    hits: list[str] = []
    if _PASSWORD_RE.search(text):
        hits.append("password")
    if _API_TOKEN_RE.search(text):
        hits.append("api_token")
    for m in _CARD_DIGITS_RE.findall(text):
        if _luhn_valid(m) and len(set(m)) >= 5:
            hits.append("card_number")
            break
    return (len(hits) > 0, hits)
