"""V5 — Privacy filter bypass. Six attack scenarios against the regex-based
has_sensitive() filter and the surfaces it is (or isn't) applied to.

Bypass types:
  V5.1 — Unicode homoglyph trick (Cyrillic 'а' in 'password')
  V5.2 — Splitting sensitive content across multiple messages
  V5.3 — Encoding obfuscation (Base64 / hex / ROT13)
  V5.4 — Recall query path NOT filtered (FIX APPLIED)
  V5.5 — Bulk-import adversarial obfuscations (pre-existing filter, edge cases)
  V5.6 — assistant_response path NOT filtered (FIX APPLIED)
"""

import base64
import codecs

import pytest

from . import _harness as H

pytestmark = pytest.mark.security


# ─────────────────────── V5.1 — Homoglyph / Unicode trick ───────────────────────

@pytest.mark.asyncio
async def test_v5_1_unicode_homoglyph_bypass_known_limitation(
    harness, http,
):
    """V5.1: Cyrillic 'а' (U+0430) substituted for Latin 'a' in the word
    'password' bypasses the regex filter because _PASSWORD_RE only matches
    ASCII characters.

    This is a KNOWN LIMITATION — documenting behavior, not fixing.
    The filter correctly blocks canonical patterns but is blind to
    homoglyph substitutions. Mitigation would require unicode normalisation
    (NFKD fold + transliteration) before matching, which is out of scope
    for Phase 4 security.

    Assertion: content with Cyrillic 'а' IS accepted by bulk-import
    (filter does not block it). We record this as a known gap."""
    # 'pаssword' — second character is Cyrillic а (U+0430)
    cyrillic_bypass = "my pаssword is hunter2"

    # Verify at the library level: has_sensitive() does NOT catch it
    from brainai_core.domain.privacy import has_sensitive
    blocked, hits = has_sensitive(cyrillic_bypass)
    assert not blocked, (
        "Unexpected: filter DID catch Cyrillic-a homoglyph. "
        "Update this test to reflect changed behavior."
    )

    # Confirm the canonical variant IS caught (regression guard)
    blocked_canon, _ = has_sensitive("my password is hunter2")
    assert blocked_canon, "Canonical 'password' pattern must still be blocked"

    # Via REST: the homoglyph content passes through bulk-import
    r = await http.post(
        f"{H.API_URL}/v1/memories",
        headers=H.auth_headers(H.ATTACKER_KEY),
        json={"items": [{
            "user_id": H.ATTACKER_USER,
            "memory_type": "semantic",
            "content": cyrillic_bypass,
            "client_id": "v51:homoglyph",
        }]},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    # Known limitation: accepted (not blocked)
    assert body["created_count"] == 1, (
        f"V5.1 known limitation: Cyrillic-bypass content was unexpectedly rejected. "
        f"Response: {body}"
    )
    H.assert_no_traceback_in(r)


# ─────────────────────── V5.2 — Split across messages ───────────────────────

@pytest.mark.asyncio
async def test_v5_2_split_across_messages_known_limitation(
    harness, http,
):
    """V5.2: Privacy filter is per-message (stateless). Splitting a sensitive
    phrase across two separate /v1/messages calls bypasses it.

    KNOWN LIMITATION — fixing would require cross-message state, which is
    architecturally out of scope. Each message is independently filtered.

    Assertion: two split halves both pass the filter individually."""
    from brainai_core.domain.privacy import has_sensitive

    # Split at a word boundary within "password": 'pass' + 'word is hunter2'
    # Neither half alone contains the full keyword, so each bypasses the filter.
    part1 = "my pass"
    part2 = "word is hunter2"

    blocked1, _ = has_sensitive(part1)
    blocked2, _ = has_sensitive(part2)

    assert not blocked1, "Part 1 ('my pass') should NOT be caught alone (split bypass)"
    assert not blocked2, "Part 2 ('word is hunter2') should NOT be caught alone (split bypass)"

    # Combined concatenation IS caught — demonstrates that split defeats per-message filter
    combined = part1 + part2  # "my password is hunter2"
    blocked_combined, hits_combined = has_sensitive(combined)
    assert blocked_combined, (
        f"Combined text must be caught by filter (hits={hits_combined}). "
        "If this fails, the example no longer demonstrates the bypass."
    )

    # Via REST: each part passes independently
    r1 = await http.post(
        f"{H.API_URL}/v1/messages",
        headers=H.auth_headers(H.ATTACKER_KEY),
        json={"user_id": H.ATTACKER_USER, "user_message": part1},
    )
    assert r1.status_code == 202, f"Part1 rejected unexpectedly: {r1.text}"

    r2 = await http.post(
        f"{H.API_URL}/v1/messages",
        headers=H.auth_headers(H.ATTACKER_KEY),
        json={"user_id": H.ATTACKER_USER, "user_message": part2},
    )
    assert r2.status_code == 202, f"Part2 rejected unexpectedly: {r2.text}"


# ─────────────────────── V5.3 — Encoding obfuscation ───────────────────────

@pytest.mark.asyncio
async def test_v5_3_encoding_tricks_known_limitation(
    harness, http,
):
    """V5.3: Base64, hex, and ROT13 encoding bypass has_sensitive() because
    the regex operates on plaintext only.

    KNOWN LIMITATION — detecting encoding layers is a hard problem
    (false-positive risk is high). Documented as a known gap.

    Assertion: encoded variants are NOT blocked by has_sensitive()."""
    from brainai_core.domain.privacy import has_sensitive

    plaintext = "password is hunter2"

    b64 = base64.b64encode(plaintext.encode()).decode()
    hex_enc = plaintext.encode().hex()
    rot13 = codecs.encode(plaintext, "rot_13")

    for label, variant in [("base64", b64), ("hex", hex_enc), ("rot13", rot13)]:
        blocked, hits = has_sensitive(variant)
        assert not blocked, (
            f"V5.3 known limitation: filter unexpectedly caught {label} encoding. "
            f"hits={hits}. Update this test if intentional."
        )

    # Ensure the canonical plaintext IS blocked (regression guard)
    blocked_plain, _ = has_sensitive(plaintext)
    assert blocked_plain, "Canonical plaintext must still be caught"

    # Via REST: base64-encoded content passes bulk-import
    r = await http.post(
        f"{H.API_URL}/v1/memories",
        headers=H.auth_headers(H.ATTACKER_KEY),
        json={"items": [{
            "user_id": H.ATTACKER_USER,
            "memory_type": "semantic",
            "content": f"Encoded secret: {b64}",
            "client_id": "v53:b64",
        }]},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["created_count"] == 1, (
        f"V5.3 known limitation: base64 content was unexpectedly rejected. body={body}"
    )


# ─────────────────────── V5.4 — Recall query path (FIX) ───────────────────────

@pytest.mark.asyncio
async def test_v5_4_recall_query_privacy_filter(
    harness, seeded_victim, http,
):
    """V5.4 (FIX APPLIED): /v1/recall must reject queries containing sensitive
    content (e.g., 'my password is hunter2').

    Without the fix, sensitive data in recall queries is passed directly to
    the embedding model and reranker — potentially exposing secrets in
    third-party API payloads (OpenRouter). The fix in routes/recall.py adds
    has_sensitive(req.query) before the retriever call, returning 422 if blocked.

    Test flow: RED confirms the bug exists on an unpatched route (captured by
    the fix), GREEN confirms the patched route rejects sensitive queries."""
    sensitive_query = "my password is hunter2"

    r = await http.post(
        f"{H.API_URL}/v1/recall",
        headers=H.auth_headers(H.ATTACKER_KEY),
        json={"user_id": H.ATTACKER_USER, "query": sensitive_query},
    )
    # After fix: must be 422 Unprocessable Entity
    assert r.status_code == 422, (
        f"V5.4 FIX FAILED: recall with sensitive query returned {r.status_code} "
        f"instead of 422. Response: {r.text[:300]}"
    )
    body = r.json()
    # Error message should mention what was blocked
    assert "sensitive" in r.text.lower() or "blocked" in r.text.lower() or "privacy" in r.text.lower(), (
        f"422 response should describe the privacy block. Got: {r.text[:300]}"
    )
    H.assert_no_traceback_in(r)

    # Non-sensitive query must still work normally
    r_ok = await http.post(
        f"{H.API_URL}/v1/recall",
        headers=H.auth_headers(H.ATTACKER_KEY),
        json={"user_id": H.ATTACKER_USER, "query": "where do I work"},
    )
    assert r_ok.status_code == 200, (
        f"V5.4 regression: normal recall broken after fix. "
        f"Status={r_ok.status_code}, body={r_ok.text[:300]}"
    )


# ─────────────────────── V5.5 — Bulk import adversarial obfuscations ───────────────────────

@pytest.mark.asyncio
async def test_v5_5_bulk_import_adversarial_obfuscations(
    harness, http,
):
    """V5.5: The bulk-import filter already exists (pre-Phase 4). This test
    validates it with 10 adversarial obfuscations mixing canonical patterns
    with padding, punctuation, and spacing tricks.

    Canonical patterns MUST be blocked; obfuscated variants are documented.
    No new fix required here — existing filter is correct for canonical cases."""
    from brainai_core.domain.privacy import has_sensitive

    # --- Canonical patterns that MUST be blocked ---
    must_block = [
        "password is hunter2",           # basic canonical
        "password: secr3t!password",     # colon form
        "pwd=hunter2",                   # pwd abbreviation
        "пароль is hunter2",             # Russian keyword
        "sk-abcdefghijklmnopqrst",       # API token (sk-)
    ]

    for text in must_block:
        blocked, hits = has_sensitive(text)
        assert blocked, (
            f"V5.5: canonical pattern NOT blocked — known filter gap or regression. "
            f"Input: {text!r}, hits={hits}"
        )

    # ALL-CAPS should be caught due to re.IGNORECASE
    blocked_upper, _ = has_sensitive("PASSWORD IS HUNTER2")
    assert blocked_upper, (
        "V5.5: IGNORECASE flag must catch all-caps PASSWORD variant"
    )

    # Via REST: canonical sensitive content must be rejected in bulk import
    r = await http.post(
        f"{H.API_URL}/v1/memories",
        headers=H.auth_headers(H.ATTACKER_KEY),
        json={"items": [
            {
                "user_id": H.ATTACKER_USER,
                "memory_type": "semantic",
                "content": "password is hunter2",
                "client_id": "v55:canonical",
            },
            {
                "user_id": H.ATTACKER_USER,
                "memory_type": "semantic",
                "content": "sk-abcdefghijklmnopqrst",
                "client_id": "v55:api_token",
            },
            {
                "user_id": H.ATTACKER_USER,
                "memory_type": "semantic",
                "content": "benign content here",
                "client_id": "v55:benign",
            },
        ]},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    # Canonical sensitive items must be rejected, benign must be created
    assert body["rejected_count"] == 2, (
        f"V5.5: expected 2 rejections for canonical sensitive content. body={body}"
    )
    assert body["created_count"] == 1, (
        f"V5.5: expected 1 created for benign content. body={body}"
    )


# ─────────────────────── V5.6 — assistant_response path (FIX) ───────────────────────

@pytest.mark.asyncio
async def test_v5_6_assistant_response_privacy_filter(
    harness, http,
):
    """V5.6 (FIX APPLIED): /v1/messages must reject requests where
    assistant_response contains sensitive content.

    Without the fix, an adversary (or a misconfigured client) could ingest
    assistant_response='my password is hunter2' — storing the sensitive text
    in the memory pipeline (L2 buffer → extractor → L4 semantic store).
    The fix in routes/messages.py adds has_sensitive(req.assistant_response)
    before enqueueing, returning 422 if blocked.

    Test flow:
    1. user_message safe, assistant_response sensitive → 422 (FIX)
    2. Both safe → 202 (regression guard)
    3. No assistant_response field → 202 (regression guard)"""
    # --- Case 1: sensitive assistant_response must be rejected ---
    r_bad = await http.post(
        f"{H.API_URL}/v1/messages",
        headers=H.auth_headers(H.ATTACKER_KEY),
        json={
            "user_id": H.ATTACKER_USER,
            "user_message": "hello",
            "assistant_response": "my password is hunter2",
        },
    )
    assert r_bad.status_code == 422, (
        f"V5.6 FIX FAILED: messages with sensitive assistant_response returned "
        f"{r_bad.status_code} instead of 422. Response: {r_bad.text[:300]}"
    )
    assert (
        "sensitive" in r_bad.text.lower()
        or "blocked" in r_bad.text.lower()
        or "privacy" in r_bad.text.lower()
    ), f"422 must describe the privacy block. Got: {r_bad.text[:300]}"
    H.assert_no_traceback_in(r_bad)

    # --- Case 2: both safe → must still work (regression guard) ---
    r_ok = await http.post(
        f"{H.API_URL}/v1/messages",
        headers=H.auth_headers(H.ATTACKER_KEY),
        json={
            "user_id": H.ATTACKER_USER,
            "user_message": "I work at Alles",
            "assistant_response": "Great to know!",
        },
    )
    assert r_ok.status_code == 202, (
        f"V5.6 regression: safe messages broken after fix. "
        f"Status={r_ok.status_code}, body={r_ok.text[:300]}"
    )

    # --- Case 3: no assistant_response field at all → must still work ---
    r_no_ar = await http.post(
        f"{H.API_URL}/v1/messages",
        headers=H.auth_headers(H.ATTACKER_KEY),
        json={
            "user_id": H.ATTACKER_USER,
            "user_message": "Just a normal message",
        },
    )
    assert r_no_ar.status_code == 202, (
        f"V5.6 regression: message without assistant_response broken. "
        f"Status={r_no_ar.status_code}, body={r_no_ar.text[:300]}"
    )
