"""Privacy filter decoders — closes V5.3 (encoding obfuscation) bypass.

Strategy: scan input for base64 / hex substrings, try-decode each, keep
only those that decode to mostly-printable ASCII. Apply ROT13 to the whole
text once (cheap symbolic transform).

CRITICAL: callers MUST pass the ORIGINAL text, not a casefolded copy.
Base64 is case-sensitive; running on lower-cased text corrupts the
payload (six of fifteen B5 cases regressed when this rule was violated).

False-positive guards:
  - base64 candidate must be at least 16 chars
  - decode must succeed strictly (validate=True)
  - decoded bytes must have printable_ratio >= 0.8
  - cap MAX_CANDIDATES per encoding type (bounds worst-case latency)
"""

import base64
import codecs
import re

_B64_RE = re.compile(r"[A-Za-z0-9+/]{16,}={0,2}")
_HEX_RE = re.compile(r"\b[0-9a-fA-F]{32,}\b")

MAX_CANDIDATES = 50


def _printable_ratio(b: bytes) -> float:
    if not b:
        return 0.0
    printable = sum(1 for byte in b if 32 <= byte < 127 or byte in (9, 10, 13))
    return printable / len(b)


def candidate_decodings(text: str) -> list[str]:
    out: list[str] = []

    # base64
    seen_b64 = 0
    for m in _B64_RE.finditer(text):
        if seen_b64 >= MAX_CANDIDATES:
            break
        s = m.group(0)
        rem = len(s) % 4
        if rem == 1:
            continue
        padded = s + ("=" * ((4 - rem) % 4))
        try:
            decoded = base64.b64decode(padded, validate=True)
        except Exception:
            continue
        if _printable_ratio(decoded) >= 0.8:
            try:
                out.append(decoded.decode("utf-8", errors="strict"))
            except UnicodeDecodeError:
                pass
        seen_b64 += 1

    # hex
    seen_hex = 0
    for m in _HEX_RE.finditer(text):
        if seen_hex >= MAX_CANDIDATES:
            break
        s = m.group(0)
        if len(s) % 2 != 0:
            continue
        try:
            decoded = bytes.fromhex(s)
        except Exception:
            continue
        if _printable_ratio(decoded) >= 0.8:
            try:
                out.append(decoded.decode("utf-8", errors="strict"))
            except UnicodeDecodeError:
                pass
        seen_hex += 1

    # rot13
    out.append(codecs.decode(text, "rot_13"))

    return out
