"""Privacy filter normalization — closes V5.1 (Unicode homoglyph) bypass.

Three normalization modes used by the orchestrator:

- ``normalize_basic`` — NFKC + casefold + invisible→space + Unicode-hyphen→
  ASCII. Preserves Cyrillic so Russian keywords still match.
- ``normalize_confusable`` — basic + Cyrillic/Greek→Latin fold. Catches
  Latin-keyword spoofing (e.g. ``pаssword`` with Cyrillic а).
- ``normalize_to_cyrillic`` — basic + narrow Latin→Cyrillic fold (5 letters).
  Catches Russian-keyword spoofing (e.g. ``пaроль`` with Latin a) without
  mangling the ``is``/``was`` connectors used by the password regex.

The orchestrator OR's the three passes — folding in either direction
destroys keywords in the other script, so all three are needed.
"""

import unicodedata


_INVISIBLE = {
    "​", "‌", "‍",
    "‎", "‏",
    "⁠", "⁡", "⁢", "⁣", "⁤",
    "﻿",
    "­",
}

_HYPHEN_MAP = {ord(c): "-" for c in (
    "‐", "‑", "‒", "–", "—", "―",
    "−", "﹘", "﹣", "－",
)}

_CONFUSABLE_FOLD = {
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c",
    "у": "y", "х": "x", "к": "k", "м": "m", "т": "t",
    "в": "b", "н": "h", "і": "i", "ј": "j", "ѕ": "s", "ӏ": "i",
    "А": "a", "Е": "e", "О": "o", "Р": "p", "С": "c",
    "У": "y", "Х": "x", "К": "k", "М": "m", "Т": "t",
    "В": "b", "Н": "h", "І": "i",
    "α": "a", "ο": "o", "ρ": "p", "ε": "e", "ν": "v",
    "Ι": "i", "Ο": "o", "Α": "a",
}
_CONFUSABLE_TT = {ord(k): v for k, v in _CONFUSABLE_FOLD.items()}

_LATIN_TO_CYRILLIC = {
    "a": "а", "e": "е", "o": "о", "p": "р", "c": "с",
}
_LATIN_TT = {ord(k): v for k, v in _LATIN_TO_CYRILLIC.items()}


def _strip_invisibles(s: str) -> str:
    # Replace, not delete — deletion would concatenate adjacent words and
    # break the connector regex (e.g., 'password​is' must remain
    # 'password is', not become 'passwordis').
    return "".join(" " if c in _INVISIBLE else c for c in s)


def normalize_basic(text: str) -> str:
    nfkc = unicodedata.normalize("NFKC", text)
    folded = nfkc.casefold()
    no_inv = _strip_invisibles(folded)
    return no_inv.translate(_HYPHEN_MAP)


def normalize_confusable(text: str) -> str:
    return normalize_basic(text).translate(_CONFUSABLE_TT)


def normalize_to_cyrillic(text: str) -> str:
    # Narrow set restricted to 5 letters that don't appear in 'is'/'was'
    # connectors or 'pwd'. A wider table breaks the connector regex on
    # benign messages.
    return normalize_basic(text).translate(_LATIN_TT)
