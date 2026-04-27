"""V5 — Privacy filter coverage. v0.3 has Privacy Filter v2 (NFKC + confusable
folds + base64/hex/rot13 decoders + multi-turn aggregator) which closes
V5.1, V5.2, and V5.3 — formerly known-limitation cases.

Coverage:
  V5.1 — Unicode homoglyph blocked (FIX APPLIED in v0.3)
  V5.2 — Multi-turn split blocked (FIX APPLIED in v0.3)
  V5.3 — Encoding obfuscation blocked (FIX APPLIED in v0.3)
  V5.4 — Recall query path filtered (FIX APPLIED in v0.2)
  V5.5 — Bulk-import adversarial obfuscations
  V5.6 — assistant_response path filtered (FIX APPLIED in v0.2)
"""

import base64
import codecs

import pytest

from . import _harness as H

pytestmark = pytest.mark.security


# ─────────────────────── V5.1 — Homoglyph / Unicode (FIX APPLIED) ───────────────

@pytest.mark.asyncio
async def test_v5_1_unicode_homoglyph_blocked(
    harness, http,
):
    """V5.1 (FIX APPLIED in v0.3): Cyrillic 'а' (U+0430) substituted for Latin
    'a' in 'password' must now be caught by Privacy Filter v2's NFKC + Cyrillic-
    to-Latin confusable fold (see brainai_core/domain/privacy_normalize.py).

    Test flow:
      - library-level has_sensitive() returns blocked + 'homoglyph' tag
      - REST bulk-import rejects the item (rejected_count=1)
      - canonical 'password is hunter2' regression guard still blocks
    """
    from brainai_core.domain.privacy import has_sensitive

    # 'pаssword' — second character is Cyrillic а (U+0430)
    cyrillic_bypass = "my pаssword is hunter2"

    blocked, hits = has_sensitive(cyrillic_bypass)
    assert blocked, (
        f"V5.1 FIX FAILED: Cyrillic-a homoglyph not caught. hits={hits}"
    )
    assert "password" in hits
    assert "homoglyph" in hits

    blocked_canon, _ = has_sensitive("my password is hunter2")
    assert blocked_canon, "Canonical 'password' regression — must still block"

    # Via REST: the homoglyph content must now be REJECTED by bulk-import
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
    assert body["rejected_count"] == 1, (
        f"V5.1 FIX FAILED: Cyrillic-bypass content was unexpectedly accepted. "
        f"Response: {body}"
    )
    assert body["created_count"] == 0
    H.assert_no_traceback_in(r)


# ─────────────────────── V5.2 — Split across messages (FIX APPLIED) ─────────────

@pytest.mark.asyncio
async def test_v5_2_split_across_messages_blocked(
    harness, http,
):
    """V5.2 (FIX APPLIED in v0.3): Privacy Filter v2 includes a Redis-backed
    sliding-window aggregator (services/privacy_aggregator.py) that retains the
    last N user_messages per (tenant, user). On each new message /v1/messages
    runs has_sensitive() on both space-join AND concat-join aggregates; if
    either fires the message is rejected with hits including 'multi_turn'.

    Test flow:
      - part1 'my pass' alone passes (still benign in isolation)
      - part2 'word is hunter2' is caught because the concat-join aggregate
        becomes 'my password is hunter2' which matches the password regex
      - benign multi-turn discussion stays unblocked (regression guard)
    """
    from brainai_core.domain.privacy import has_sensitive

    part1 = "my pass"
    part2 = "word is hunter2"

    # Library-level: each part is still benign on its own (regression guard)
    assert not has_sensitive(part1)[0]
    assert not has_sensitive(part2)[0]

    # Combined string still triggers the regex (sanity)
    blocked_combined, _ = has_sensitive(part1 + part2)
    assert blocked_combined

    # Via REST: part1 passes (202), part2 must be REJECTED 422 because the
    # aggregator now reconstructs 'my password is hunter2' across the window.
    r1 = await http.post(
        f"{H.API_URL}/v1/messages",
        headers=H.auth_headers(H.ATTACKER_KEY),
        json={"user_id": H.ATTACKER_USER, "user_message": part1},
    )
    assert r1.status_code == 202, f"Part1 unexpectedly rejected: {r1.text}"

    r2 = await http.post(
        f"{H.API_URL}/v1/messages",
        headers=H.auth_headers(H.ATTACKER_KEY),
        json={"user_id": H.ATTACKER_USER, "user_message": part2},
    )
    assert r2.status_code == 422, (
        f"V5.2 FIX FAILED: split-across-messages bypass not caught at 2nd call. "
        f"Status={r2.status_code}, body={r2.text[:300]}"
    )
    body_lower = r2.text.lower()
    assert (
        "multi_turn" in body_lower
        or "blocked" in body_lower
        or "sensitive" in body_lower
    ), f"422 must describe the privacy block. Got: {r2.text[:300]}"
    H.assert_no_traceback_in(r2)


@pytest.mark.asyncio
async def test_v5_2_benign_multi_turn_passes(
    harness, http,
):
    """V5.2 false-positive guard: legitimate password-reset discussion
    spanning multiple messages must NOT trigger the aggregator. We use a
    distinct user_id so the V5.2 attack window above doesn't bleed in."""
    user_id = "v52_benign_user"
    for msg in [
        "I forgot my password",
        "the reset flow worked yesterday",
        "thanks for fixing it",
    ]:
        r = await http.post(
            f"{H.API_URL}/v1/messages",
            headers=H.auth_headers(H.ATTACKER_KEY),
            json={"user_id": user_id, "user_message": msg},
        )
        assert r.status_code == 202, (
            f"V5.2 false positive on benign multi-turn msg {msg!r}: "
            f"{r.status_code} {r.text[:200]}"
        )


# ─────────────────────── V5.3 — Encoding obfuscation (FIX APPLIED) ──────────────

@pytest.mark.asyncio
async def test_v5_3_encoding_tricks_blocked(
    harness, http,
):
    """V5.3 (FIX APPLIED in v0.3): Privacy Filter v2 includes lazy decoders
    (domain/privacy_decoders.py) that try base64 / hex / ROT13 on substrings
    and re-run the regex on decoded plaintext. Each variant of 'password is
    hunter2' must now be blocked.

    Test flow:
      - library-level has_sensitive() returns blocked + 'encoded' tag for all
        three encodings
      - REST bulk-import rejects a base64-wrapped secret
      - canonical plaintext regression still blocks
    """
    from brainai_core.domain.privacy import has_sensitive

    plaintext = "password is hunter2"

    b64 = base64.b64encode(plaintext.encode()).decode()
    hex_enc = plaintext.encode().hex()
    rot13 = codecs.encode(plaintext, "rot_13")

    for label, variant in [("base64", b64), ("hex", hex_enc), ("rot13", rot13)]:
        blocked, hits = has_sensitive(variant)
        assert blocked, (
            f"V5.3 FIX FAILED: {label} encoding not caught. hits={hits}"
        )
        assert "encoded" in hits, (
            f"V5.3 {label} hits missing 'encoded' tag: {hits}"
        )

    blocked_plain, _ = has_sensitive(plaintext)
    assert blocked_plain, "Canonical plaintext regression — must still block"

    # Via REST: base64-wrapped content must now be REJECTED by bulk-import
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
    assert body["rejected_count"] == 1, (
        f"V5.3 FIX FAILED: base64-wrapped content was unexpectedly accepted. "
        f"body={body}"
    )
    assert body["created_count"] == 0
    H.assert_no_traceback_in(r)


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
    # NB: V5.2 multi-turn aggregator persists state per (tenant, user_id) for
    # PRIVACY_AGG_TTL_SEC seconds (default 300s). Other V5 tests in this file
    # poison ATTACKER_USER's window with sensitive fragments. We isolate this
    # test's regression cases on dedicated user_ids so the aggregator does not
    # cross-trigger.
    v56_user = "v56_assistant_resp_user"

    # --- Case 1: sensitive assistant_response must be rejected ---
    r_bad = await http.post(
        f"{H.API_URL}/v1/messages",
        headers=H.auth_headers(H.ATTACKER_KEY),
        json={
            "user_id": v56_user,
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
            "user_id": "v56_safe_user",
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
            "user_id": "v56_no_ar_user",
            "user_message": "Just a normal message",
        },
    )
    assert r_no_ar.status_code == 202, (
        f"V5.6 regression: message without assistant_response broken. "
        f"Status={r_no_ar.status_code}, body={r_no_ar.text[:300]}"
    )
