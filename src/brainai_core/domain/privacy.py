"""Privacy filter — orchestrator.

Three-pass pipeline screening text for secrets (passwords, API tokens,
card numbers):

1. ``normalize_basic`` + regex   — NFKC + casefold + invisible-strip (V5.0)
2. confusable folds + regex      — Cyrillic↔Latin homoglyph attacks (V5.1)
3. decoders + regex              — base64/hex/rot13 obfuscation (V5.3)

Public contract: ``has_sensitive(text) -> (bool, list[str])``. The hits
list grows new tags (``homoglyph``, ``homoglyph_ru``, ``encoded``,
``multi_turn``) that callers may surface in error messages but need not
handle specially.

Multi-turn aggregation (V5.2) lives in
``brainai_core.services.privacy_aggregator`` and is invoked from
``/v1/messages`` only.
"""

import re

from brainai_core.domain.privacy_decoders import candidate_decodings
from brainai_core.domain.privacy_normalize import (
    normalize_basic, normalize_confusable, normalize_to_cyrillic,
)

_PASSWORD_RE = re.compile(
    r"(password|pwd|пароль)(?:\s*[:=]\s*|\s+(?:is|was)\s+)(\S{6,})",
    re.IGNORECASE,
)
_API_TOKEN_RE = re.compile(r"\b(sk|pk|tk)[-_][a-zA-Z0-9_-]{16,}\b")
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


def _regex_check(text: str) -> list[str]:
    hits: list[str] = []
    if _PASSWORD_RE.search(text):
        hits.append("password")
    if _API_TOKEN_RE.search(text):
        hits.append("api_token")
    for m in _CARD_DIGITS_RE.findall(text):
        if _luhn_valid(m) and len(set(m)) >= 5:
            hits.append("card_number")
            break
    return hits


def has_sensitive(text: str) -> tuple[bool, list[str]]:
    basic = normalize_basic(text)
    hits = _regex_check(basic)
    if hits:
        return (True, sorted(set(hits)))

    folded = normalize_confusable(text)
    if folded != basic:
        hits = _regex_check(folded)
        if hits:
            return (True, sorted(set(hits + ["homoglyph"])))

    folded_ru = normalize_to_cyrillic(text)
    if folded_ru != basic:
        hits = _regex_check(folded_ru)
        if hits:
            return (True, sorted(set(hits + ["homoglyph_ru"])))

    # Decoders MUST receive original text; base64 is case-sensitive.
    decoded_hits: list[str] = []
    for cand in candidate_decodings(text):
        cand_norm = normalize_confusable(cand)
        h = _regex_check(cand_norm)
        if h:
            decoded_hits.extend(h)
    if decoded_hits:
        return (True, sorted(set(decoded_hits + ["encoded"])))

    return (False, [])
