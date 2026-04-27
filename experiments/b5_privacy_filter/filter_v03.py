"""B5 — Privacy Filter v0.3 prototype orchestrator.

Pipeline (single text):
  1. normalize_basic + regex      → catches NFKC/casefold/zero-width
  2. normalize_confusable + regex → catches Cyrillic homoglyphs
  3. (if still miss) decoders.candidate_decodings + regex on each
                                   → catches base64/hex/rot13

Multi-turn:
  has_sensitive_v03_aggregated(agg, tenant, user, msg) — applies
  has_sensitive_v03_text on (a) the message itself and (b) the aggregated
  window. Returns block if either matches.
"""

import re

from .aggregator import InMemoryAggregator
from .decoders import candidate_decodings
from .normalize import normalize_basic, normalize_confusable, normalize_to_cyrillic

# Identical to v0.2 semantics — operates on normalised text now.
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


def has_sensitive_v03_text(text: str) -> tuple[bool, list[str]]:
    """Single-text version (no aggregation). Three passes:
       basic → confusable-folded → decoded."""
    # Pass 1: NFKC + casefold + zero-width strip
    basic = normalize_basic(text)
    hits = _regex_check(basic)
    if hits:
        return (True, sorted(set(hits)))

    # Pass 2a: confusable fold (Cyrillic/Greek → Latin) — catches Latin
    # keywords spoofed with Cyrillic letters
    folded = normalize_confusable(text)
    if folded != basic:
        hits = _regex_check(folded)
        if hits:
            return (True, sorted(set(hits + ["homoglyph"])))

    # Pass 2b: reverse fold (Latin → Cyrillic) — catches Russian keywords
    # spoofed with Latin letters (e.g., 'пaроль')
    folded_ru = normalize_to_cyrillic(text)
    if folded_ru != basic:
        hits = _regex_check(folded_ru)
        if hits:
            return (True, sorted(set(hits + ["homoglyph_ru"])))

    # Pass 3: try decode candidates from ORIGINAL text and re-check.
    # Using original is critical because base64 is case-sensitive — running
    # decoders on the casefolded `basic` would corrupt the encoded payload.
    decoded_hits: list[str] = []
    for cand in candidate_decodings(text):
        cand_norm = normalize_confusable(cand)
        h = _regex_check(cand_norm)
        if h:
            decoded_hits.extend(h)
    if decoded_hits:
        return (True, sorted(set(decoded_hits + ["encoded"])))

    return (False, [])


def has_sensitive_v03_aggregated(
    agg: InMemoryAggregator, tenant_id: str, user_id: str, msg: str,
) -> tuple[bool, list[str]]:
    """Multi-turn variant. Pushes msg into the aggregator window and runs
    has_sensitive_v03_text on (current msg) and (aggregated window)."""
    # First check message in isolation
    is_block, hits = has_sensitive_v03_text(msg)

    agg_space, agg_concat = agg.push_and_aggregate(tenant_id, user_id, msg)
    for variant in (agg_space, agg_concat):
        if variant == msg:
            continue
        is_block_agg, hits_agg = has_sensitive_v03_text(variant)
        if is_block_agg:
            is_block = True
            hits = sorted(set(hits + hits_agg + ["multi_turn"]))
            break

    return (is_block, hits)
