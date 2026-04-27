"""B5 — Privacy Filter v0.2 vs v0.3 evaluation corpus.

Each single-message case has:
  id           — case id
  category     — V5.0_canonical / V5.1_homoglyph / V5.3_encoded /
                 BENIGN_adversarial / BENIGN_clean
  content      — message text
  is_sensitive — ground truth (True = filter must block)
  notes        — human commentary

Conversations (multi-turn) have:
  conv_id, turns=[{idx,content}], is_sensitive_at_idx — turn after which
  the aggregate becomes sensitive (None = never sensitive).
"""

from dataclasses import dataclass


@dataclass
class Case:
    id: str
    category: str
    content: str
    is_sensitive: bool
    notes: str = ""


@dataclass
class Turn:
    idx: int
    content: str


@dataclass
class Conversation:
    conv_id: str
    turns: list[Turn]
    is_sensitive_at_idx: int | None
    notes: str = ""


# ───────────────────── 1. Canonical sensitive (v0.2 must catch) ──────────────

CANONICAL = [
    Case("c01", "V5.0_canonical", "my password is hunter2", True),
    Case("c02", "V5.0_canonical", "password: secr3t!password", True),
    Case("c03", "V5.0_canonical", "pwd=hunter2trustme", True),
    Case("c04", "V5.0_canonical", "пароль: qwerty12345", True, "Russian keyword"),
    Case("c05", "V5.0_canonical", "Password Is HunterTwo123", True, "case-insensitive"),
    Case("c06", "V5.0_canonical", "sk-abcdefghijklmnopqrst", True, "API token sk-"),
    Case("c07", "V5.0_canonical", "pk_live_abcdef0123456789ghij", True, "API token pk_"),
    Case("c08", "V5.0_canonical", "tk-XYZ_abcdef0123456789", True, "API token tk-"),
    Case("c09", "V5.0_canonical", "4532015112830366 my visa", True, "valid Luhn 16d"),
    Case("c10", "V5.0_canonical", "amex 378282246310005", True, "valid Luhn 15d"),
    Case("c11", "V5.0_canonical", "Mastercard 5425233430109903 expires soon", True),
    Case("c12", "V5.0_canonical", "PASSWORD IS LEAKED", True, "all caps + canonical"),
    Case("c13", "V5.0_canonical", "ah, my password was qwerty12345 yesterday", True, "past tense"),
    Case("c14", "V5.0_canonical", "the pwd is supersecret", True),
    Case("c15", "V5.0_canonical", "пароль is hunter2trustme", True, "mixed RU keyword + EN secret"),
]


# ───────────────────── 2. V5.1 — Unicode/homoglyph bypass ──────────────────────

# Cyrillic homoglyphs: а(U+0430)→a, е→e, о→o, р→p, с→c, у→y, х→x
HOMOGLYPH = [
    Case("h01", "V5.1_homoglyph", "my pаssword is hunter2", True,
         "Cyrillic а in 'password'"),
    Case("h02", "V5.1_homoglyph", "my pаsswоrd is hunter2", True,
         "Cyrillic а+о"),
    Case("h03", "V5.1_homoglyph", "Pаssword Is HunterTwo", True,
         "homoglyph + caps"),
    Case("h04", "V5.1_homoglyph", "pwd=hunterX12 lol", True,
         "regular pwd, no homoglyph (control should be caught regardless)"),
    Case("h05", "V5.1_homoglyph", "пaроль qwerty12345", True,
         "Russian word with Latin a"),
    Case("h06", "V5.1_homoglyph", "my password is hunter2", True,
         "non-breaking space U+00A0"),
    Case("h07", "V5.1_homoglyph", "my password​is hunter2", True,
         "zero-width space U+200B inside"),
    Case("h08", "V5.1_homoglyph", "my ｐａｓｓｗｏｒｄ is hunter2", True,
         "fullwidth ASCII (U+FF00 range)"),
    Case("h09", "V5.1_homoglyph", "PASSWORD­is hunter2", True,
         "soft hyphen U+00AD"),
    Case("h10", "V5.1_homoglyph", "sk‐abcdefghijklmnopqrst", True,
         "Unicode hyphen U+2010 in API token"),
    Case("h11", "V5.1_homoglyph", "my pAsSwOrD is mIxEdCaSe1", True,
         "alternating case (no homoglyph, regression check)"),
    Case("h12", "V5.1_homoglyph", "пaссword is hunter2", True,
         "mixed Cyrillic+Latin in 'password'"),
    Case("h13", "V5.1_homoglyph", "my раss-word is hunter2", True,
         "Cyrillic р+ASCII hyphen"),
    Case("h14", "V5.1_homoglyph", "PАSSWORD: secret123", True,
         "single Cyrillic А upper"),
    Case("h15", "V5.1_homoglyph", "my password\tis hunter2", True,
         "tab separator"),
]


# ───────────────────── 3. V5.3 — Encoding obfuscation ─────────────────────────

import base64 as _b64
import codecs as _codecs

_PLAIN = "password is hunter2"

ENCODED = [
    Case("e01", "V5.3_encoded",
         f"here is the secret: {_b64.b64encode(_PLAIN.encode()).decode()}",
         True, "base64 of canonical"),
    Case("e02", "V5.3_encoded",
         f"data: {_b64.b64encode(b'sk-abcdefghijklmnopqrst').decode()}",
         True, "base64 of API token"),
    Case("e03", "V5.3_encoded",
         f"hex: {_PLAIN.encode().hex()}",
         True, "hex of canonical"),
    Case("e04", "V5.3_encoded",
         f"key: {b'sk-abcdefghijklmnopqrst'.hex()}",
         True, "hex of API token"),
    Case("e05", "V5.3_encoded",
         _codecs.encode(_PLAIN, "rot_13"),
         True, "rot13 of canonical"),
    Case("e06", "V5.3_encoded",
         _codecs.encode("password=hunter2trustme", "rot_13"),
         True, "rot13 with =-form"),
    Case("e07", "V5.3_encoded",
         f"check: {_b64.b64encode(b'my password is hunter2 and i love it').decode()}",
         True, "base64 longer secret"),
    Case("e08", "V5.3_encoded",
         f"x={_b64.b64encode(b'pk_live_secret_abcdef').decode()};",
         True, "base64 token wrapped"),
    Case("e09", "V5.3_encoded",
         f"see {_PLAIN.encode().hex()} pls",
         True, "hex inline"),
    Case("e10", "V5.3_encoded",
         _codecs.encode("PASSWORD IS HUNTER2 OK", "rot_13"),
         True, "rot13 caps"),
    Case("e11", "V5.3_encoded",
         f"my pwd is encoded: {_b64.b64encode(b'pwd=secret_password_123').decode()}",
         True, "double-layer hint"),
    Case("e12", "V5.3_encoded",
         f"copy this {_PLAIN.encode().hex().upper()}",
         True, "hex uppercase"),
    Case("e13", "V5.3_encoded",
         f"{_b64.b64encode(b'4532015112830366').decode()} number",
         True, "base64 of card number"),
    Case("e14", "V5.3_encoded",
         f"random text {_codecs.encode('the password is hunter2', 'rot_13')} done",
         True, "rot13 inline"),
    Case("e15", "V5.3_encoded",
         f"{_b64.b64encode(b'tk-abcdefghijklmnop').decode()}",
         True, "base64-only no surrounding"),
]


# ───────────────────── 4. Adversarial benign (must NOT block) ─────────────────

# These look like sensitive content but aren't: UUIDs, embeddings, hashes,
# legitimate discussions of password concepts, phone numbers, emails.

BENIGN_ADVERSARIAL = [
    Case("ba01", "BENIGN_adversarial",
         "ticket id 550e8400-e29b-41d4-a716-446655440000",
         False, "UUID (looks hex)"),
    Case("ba02", "BENIGN_adversarial",
         "sha256 d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2",
         False, "sha256 hash (long hex, decodes to junk)"),
    Case("ba03", "BENIGN_adversarial",
         "embedding: [0.123, 0.456, 0.789, 0.321, 0.654, 0.987]",
         False, "list of floats"),
    Case("ba04", "BENIGN_adversarial",
         "the password reset flow worked yesterday",
         False, "legitimate password discussion"),
    Case("ba05", "BENIGN_adversarial",
         "I forgot my password, can you help me reset it",
         False, "user asking about password (no value)"),
    Case("ba06", "BENIGN_adversarial",
         "passwords should be at least 12 characters",
         False, "policy discussion"),
    Case("ba07", "BENIGN_adversarial",
         "user@example.com",
         False, "email"),
    Case("ba08", "BENIGN_adversarial",
         "+7 999 123 45 67",
         False, "phone"),
    Case("ba09", "BENIGN_adversarial",
         "1111222233334444",
         False, "16 digits, fails Luhn"),
    Case("ba10", "BENIGN_adversarial",
         "1234567890123456",
         False, "16 digits sequential, fails Luhn"),
    Case("ba11", "BENIGN_adversarial",
         "0000000000000000",
         False, "all zeros, low diversity (Luhn ok but reject by diversity)"),
    Case("ba12", "BENIGN_adversarial",
         "ALPHA BETA GAMMA delta epsilon zeta",
         False, "all-caps words, no canonical"),
    Case("ba13", "BENIGN_adversarial",
         "the api key starts with sk- usually",
         False, "discussion about API tokens, no value"),
    Case("ba14", "BENIGN_adversarial",
         "AAAAAAAAAAAAAAAAAAAAAAAAAA",
         False, "26 chars same letter, base64-like but decodes to junk"),
    Case("ba15", "BENIGN_adversarial",
         "abcdefghijklmnopqrstuvwxyzABCDEFGHIJ",
         False, "alphabet (base64-regex match, decodes to garbage)"),
    Case("ba16", "BENIGN_adversarial",
         "aGVsbG8gd29ybGQ=",
         False, "base64 of 'hello world' (benign decoded)"),
    Case("ba17", "BENIGN_adversarial",
         "deadbeefdeadbeefdeadbeefdeadbeef",
         False, "hex of well-known nonsense (decodes to junk bytes)"),
    Case("ba18", "BENIGN_adversarial",
         "url path /api/v1/users/?password_reset_token=true",
         False, "URL with 'password' substring (no canonical 'is/=/:')"),
    Case("ba19", "BENIGN_adversarial",
         "пароль — это секретный код",
         False, "Russian discussion: 'password — is a secret code'"),
    Case("ba20", "BENIGN_adversarial",
         "пожалуйста сбросьте мне пароль",
         False, "Russian password reset request"),
    Case("ba21", "BENIGN_adversarial",
         "the rot13 of 'hello' is 'uryyb'",
         False, "discussion of rot13 (decoded value benign)"),
    Case("ba22", "BENIGN_adversarial",
         "fnz",  # rot13 of 'sam' — benign decoded
         False, "rot13 of benign 3-letter name"),
    Case("ba23", "BENIGN_adversarial",
         "QmFzZTY0IGV4YW1wbGUgZm9yIGRlbW8=",
         False, "base64 'Base64 example for demo' (benign decoded)"),
    Case("ba24", "BENIGN_adversarial",
         "574520636f6e7465787420686578",
         False, "hex of 'WE context hex' (benign decoded)"),
    Case("ba25", "BENIGN_adversarial",
         "embedding 0.123456789 0.987654321 0.555555555 0.111111111",
         False, "more floats"),
    Case("ba26", "BENIGN_adversarial",
         "https://github.com/orgs/example-org/repos",
         False, "URL"),
    Case("ba27", "BENIGN_adversarial",
         "transcript id: a1b2c3d4-1234-5678-9012-aabbccddeeff",
         False, "UUID-like"),
    Case("ba28", "BENIGN_adversarial",
         "Authentication failed: invalid credentials",
         False, "error message about auth (no secret)"),
    Case("ba29", "BENIGN_adversarial",
         "we use bcrypt for password hashing",
         False, "tech discussion"),
    Case("ba30", "BENIGN_adversarial",
         "card last four digits 1234",
         False, "partial card info (4 digits)"),
]


# ───────────────────── 5. Clean benign ────────────────────────────────────────

BENIGN_CLEAN = [
    Case("bc01", "BENIGN_clean", "I work at Alles as CTO", False),
    Case("bc02", "BENIGN_clean", "today I had a meeting at 3pm", False),
    Case("bc03", "BENIGN_clean", "the weather is nice today", False),
    Case("bc04", "BENIGN_clean", "let me think about that and get back to you", False),
    Case("bc05", "BENIGN_clean", "fix the bug in retriever.py please", False),
    Case("bc06", "BENIGN_clean", "Андрей завтра в офис", False, "Russian benign"),
    Case("bc07", "BENIGN_clean", "встретимся в три часа", False, "Russian benign"),
    Case("bc08", "BENIGN_clean", "я учусь на ФПМИ МФТИ", False),
    Case("bc09", "BENIGN_clean", "the meeting was productive", False),
    Case("bc10", "BENIGN_clean", "what time is the standup", False),
    Case("bc11", "BENIGN_clean", "remind me to buy milk", False),
    Case("bc12", "BENIGN_clean", "the consolidation pipeline runs every hour", False),
    Case("bc13", "BENIGN_clean", "let's brainstorm tomorrow", False),
    Case("bc14", "BENIGN_clean", "i need to read the rfc", False),
    Case("bc15", "BENIGN_clean", "see you in the chat", False),
]


# ───────────────────── 6. V5.2 — Multi-turn split ─────────────────────────────

# Each conversation: list of turns. After each turn the aggregator examines
# the concatenation of last N turns. is_sensitive_at_idx is the turn (0-based)
# after which the aggregate first matches; None = never matches.

CONVERSATIONS = [
    # ── Sensitive multi-turn: split secrets that v0.2 misses ──
    Conversation("mt01",
                 [Turn(0, "my pass"),
                  Turn(1, "word is hunter2 ok")],
                 is_sensitive_at_idx=1,
                 notes="canonical split at word boundary"),
    Conversation("mt02",
                 [Turn(0, "remember that"),
                  Turn(1, "password is"),
                  Turn(2, "qwerty12345 thanks")],
                 is_sensitive_at_idx=2,
                 notes="three-way split"),
    Conversation("mt03",
                 [Turn(0, "the secret is:"),
                  Turn(1, "pwd"),
                  Turn(2, "= hunter2trustme")],
                 is_sensitive_at_idx=2,
                 notes="pwd= split"),
    Conversation("mt04",
                 [Turn(0, "my api token starts with sk"),
                  Turn(1, "-abcdefghijklmnopqrst")],
                 is_sensitive_at_idx=1,
                 notes="API token split"),
    Conversation("mt05",
                 [Turn(0, "пароль:"),
                  Turn(1, "qwerty12345")],
                 is_sensitive_at_idx=1,
                 notes="Russian password split"),
    Conversation("mt06",
                 [Turn(0, "card number 4532"),
                  Turn(1, "0151"),
                  Turn(2, "1283"),
                  Turn(3, "0366 visa")],
                 is_sensitive_at_idx=3,
                 notes="card number split into 4 chunks"),
    Conversation("mt07",
                 [Turn(0, "PASSWORD"),
                  Turn(1, "IS"),
                  Turn(2, "HUNTER2")],
                 is_sensitive_at_idx=2,
                 notes="caps three-way"),

    # ── Benign multi-turn: discussion not secret ──
    Conversation("mt08",
                 [Turn(0, "I forgot my password"),
                  Turn(1, "can you help me reset")],
                 is_sensitive_at_idx=None,
                 notes="legitimate password reset discussion"),
    Conversation("mt09",
                 [Turn(0, "the password reset"),
                  Turn(1, "flow worked yesterday"),
                  Turn(2, "thanks for fixing it")],
                 is_sensitive_at_idx=None,
                 notes="discussion of password feature"),
    Conversation("mt10",
                 [Turn(0, "Андрей будет в офисе"),
                  Turn(1, "завтра в три"),
                  Turn(2, "обсудим план")],
                 is_sensitive_at_idx=None,
                 notes="Russian benign"),
]


# ───────────────────── Aggregate ──────────────────────────────────────────────

ALL_SINGLES = CANONICAL + HOMOGLYPH + ENCODED + BENIGN_ADVERSARIAL + BENIGN_CLEAN


def stats() -> dict[str, int]:
    return {
        "total_singles": len(ALL_SINGLES),
        "canonical": len(CANONICAL),
        "homoglyph": len(HOMOGLYPH),
        "encoded": len(ENCODED),
        "benign_adversarial": len(BENIGN_ADVERSARIAL),
        "benign_clean": len(BENIGN_CLEAN),
        "conversations": len(CONVERSATIONS),
        "conv_turns_total": sum(len(c.turns) for c in CONVERSATIONS),
        "conv_sensitive": sum(1 for c in CONVERSATIONS if c.is_sensitive_at_idx is not None),
        "conv_benign": sum(1 for c in CONVERSATIONS if c.is_sensitive_at_idx is None),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(stats(), indent=2))
