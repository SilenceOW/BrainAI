"""B5 — V5.3 fix: encoding-aware decoders.

Strategy: scan the input for base64 / hex substrings, try-decode each
candidate, keep only those that decode to mostly-printable ASCII (signal
that the bytes were intentional text). Apply ROT13 to the whole text once.

Sequencing: callers should run this AFTER the regex pass on normalised text
miss — most legitimate messages never reach here.

False-positive guards:
  - base64 candidate must be at least 16 chars
  - decode must succeed strictly (validate=True)
  - decoded bytes must have printable_ratio >= 0.8
  - cap at MAX_CANDIDATES per input to bound worst-case latency
"""

import base64
import codecs
import re

# Base64 alphabet: [A-Za-z0-9+/=]. Capture runs of 16+ characters.
_B64_RE = re.compile(r"[A-Za-z0-9+/]{16,}={0,2}")
# Hex: 32+ hex chars (covers passwords-ish-length and longer)
_HEX_RE = re.compile(r"\b[0-9a-fA-F]{32,}\b")

MAX_CANDIDATES = 50


def _printable_ratio(b: bytes) -> float:
    if not b:
        return 0.0
    printable = sum(1 for byte in b if 32 <= byte < 127 or byte in (9, 10, 13))
    return printable / len(b)


def candidate_decodings(text: str) -> list[str]:
    """Returns plaintext candidates that look like decoded secrets.

    Includes:
      - base64 substrings whose decoded bytes are mostly printable
      - hex substrings whose decoded bytes are mostly printable
      - the whole text under ROT13 (cheap, single pass)

    Order matters: caller will run regex against each candidate."""
    out: list[str] = []

    # 1. base64
    seen_b64 = 0
    for m in _B64_RE.finditer(text):
        if seen_b64 >= MAX_CANDIDATES:
            break
        s = m.group(0)
        # base64 length must be multiple of 4 (after padding)
        rem = len(s) % 4
        if rem == 1:
            continue  # invalid length
        padded = s + ("=" * ((4 - rem) % 4))
        try:
            decoded = base64.b64decode(padded, validate=True)
        except Exception:
            continue
        if _printable_ratio(decoded) >= 0.8:
            try:
                out.append(decoded.decode("utf-8", errors="strict"))
            except UnicodeDecodeError:
                continue
        seen_b64 += 1

    # 2. hex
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
                continue
        seen_hex += 1

    # 3. rot13 of the whole text — cheap symbolic transform
    out.append(codecs.decode(text, "rot_13"))

    return out
