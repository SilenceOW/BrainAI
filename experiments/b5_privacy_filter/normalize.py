"""B5 — V5.1 fix: NFKC + zero-width strip + confusable-fold.

Two-pass strategy:
  - normalize_basic(text)        : NFKC + casefold + strip invisibles + map
                                   Unicode hyphens to ASCII '-'. Preserves
                                   Cyrillic so Russian keywords match.
  - normalize_confusable(text)   : normalize_basic + Cyrillic→Latin fold for
                                   ASCII-Latin keyword matching.

Filter must check BOTH because folding Cyrillic destroys Russian-language
keywords like "пароль" (would become "napol*").
"""

import unicodedata

# ────────────────────── invisible / control characters to strip ───────────────
_INVISIBLE = {
    "​",  # zero-width space
    "‌",  # zero-width non-joiner
    "‍",  # zero-width joiner
    "‎", "‏",  # LTR/RTL marks
    "⁠",  # word joiner
    "⁡", "⁢", "⁣", "⁤",  # invisible operators
    "﻿",  # zero-width no-break space (BOM)
    "­",  # soft hyphen
}

# Map Unicode hyphens/dashes to ASCII '-'
_HYPHEN_MAP = {ord(c): "-" for c in (
    "‐", "‑", "‒", "–", "—", "―",
    "−", "﹘", "﹣", "－",
)}

# Cyrillic / Greek lookalikes → Latin (lower-case after casefold)
_CONFUSABLE_FOLD = {
    # Cyrillic lower
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c",
    "у": "y", "х": "x", "к": "k", "м": "m", "т": "t",
    "в": "b", "н": "h", "і": "i", "ј": "j", "ѕ": "s",
    "ӏ": "i",
    # Cyrillic upper  → folded to lower-Latin (we casefold first)
    "А": "a", "Е": "e", "О": "o", "Р": "p", "С": "c",
    "У": "y", "Х": "x", "К": "k", "М": "m", "Т": "t",
    "В": "b", "Н": "h", "І": "i",
    # Greek
    "α": "a", "ο": "o", "ρ": "p", "ε": "e", "ν": "v",
    "Ι": "i", "Ο": "o", "Α": "a",
}
_CONFUSABLE_TT = {ord(k): v for k, v in _CONFUSABLE_FOLD.items()}

# Reverse fold: Latin → Cyrillic for catching Russian keywords spoofed with
# Latin homoglyphs (e.g., 'пaроль' with Latin a). Limited to 5 letters that
# are the only realistic homoglyphs of Cyrillic chars in 'пароль' AND that
# do NOT appear in connectors 'is'/'was'/'pwd' (avoiding false-negatives
# elsewhere). 'a' is included even though it appears in 'was' — the fold
# breaks 'was' connector, but the ':'/'=' connector still works. Documented
# as a narrow gap (Russian-keyword + 'was'-connector + Latin 'a' bypass).
_LATIN_TO_CYRILLIC = {
    "a": "а", "e": "е", "o": "о", "p": "р", "c": "с",
}
_LATIN_TT = {ord(k): v for k, v in _LATIN_TO_CYRILLIC.items()}


def _strip_invisibles(s: str) -> str:
    """Replace invisibles with a space so adjacent words separate properly
    (e.g., 'password​is' → 'password is'). Empty deletion would
    concatenate them and break the connector regex."""
    return "".join(" " if c in _INVISIBLE else c for c in s)


def normalize_basic(text: str) -> str:
    """NFKC + casefold + strip invisibles + ASCII-hyphen fold.
    Preserves Cyrillic letters so Russian keywords still match."""
    nfkc = unicodedata.normalize("NFKC", text)
    folded = nfkc.casefold()
    no_inv = _strip_invisibles(folded)
    hyphen_norm = no_inv.translate(_HYPHEN_MAP)
    return hyphen_norm


def normalize_confusable(text: str) -> str:
    """normalize_basic + Cyrillic/Greek→Latin fold. Used to catch homoglyph
    bypass of ASCII-Latin keywords (e.g., 'pаssword' with Cyrillic а)."""
    base = normalize_basic(text)
    return base.translate(_CONFUSABLE_TT)


def normalize_to_cyrillic(text: str) -> str:
    """normalize_basic + Latin→Cyrillic fold. Used to catch Russian keywords
    that have been spoofed with Latin homoglyphs (e.g., 'пaроль' with Latin a).
    Only used in addition to the other passes; do NOT use as the canonical
    form because it mangles English text."""
    base = normalize_basic(text)
    return base.translate(_LATIN_TT)
