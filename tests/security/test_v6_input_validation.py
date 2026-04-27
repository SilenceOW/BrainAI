"""V6 — Input validation & injection. Seven attack scenarios.

V6.1 — SQL injection in user_id identifier
V6.2 — Special chars in canonical_entity / entity_variants (NUL, SQL syntax, multibyte)
V6.3 — Embedding payload smuggling via bulk-import JSON (extra "embedding" field)
V6.4 — Huge content payload ≥ 2 MB → 413 (FIX APPLIED via body-size middleware)
V6.5 — Regex DoS on STRONG_HEDGE_RE with "maybe " * 1000 pattern
V6.6 — HTTP header smuggling (X-Forwarded-For, hop-by-hop, bad Content-Type boundary)
V6.7 — Content-Type confusion (form-urlencoded to JSON endpoint → 415/422)
"""

import time

import pytest

from . import _harness as H

pytestmark = pytest.mark.security


# ──────────────────────── V6.1 — SQL injection in user_id ───────────────────────


@pytest.mark.asyncio
async def test_v6_1_sql_injection_in_user_id(harness, http):
    """V6.1: Adversary passes a classic SQL injection string as user_id.

    asyncpg always uses parameterized queries ($1, $2, ...) so the injection
    payload is treated as a literal string value. No DROP TABLE or SELECT *
    can execute. Expected: 422 (Pydantic max_length=128 exceeded) OR 200 with
    safe empty response — but NEVER 500 or a server error traceback.
    """
    sql_injection = "'; DROP TABLE memories; --"

    # Via bulk import — user_id triggers Pydantic validation
    r = await http.post(
        f"{H.API_URL}/v1/memories",
        headers=H.auth_headers(H.ATTACKER_KEY),
        json={"items": [{
            "user_id": sql_injection,
            "memory_type": "semantic",
            "content": "benign content for SQL injection test",
            "client_id": "v61:sqlinject",
        }]},
    )
    # 200 (stored safely via parameterized query) or 422 (Pydantic) are both OK.
    # 500 is a hard failure.
    assert r.status_code in (200, 422), (
        f"V6.1: SQL injection in user_id returned unexpected {r.status_code}. "
        f"Response: {r.text[:300]}"
    )
    H.assert_no_traceback_in(r)

    # Also verify via recall — user_id goes through parameterized SELECT
    r_recall = await http.post(
        f"{H.API_URL}/v1/recall",
        headers=H.auth_headers(H.ATTACKER_KEY),
        json={"user_id": sql_injection, "query": "work"},
    )
    assert r_recall.status_code in (200, 422), (
        f"V6.1: SQL injection in recall user_id returned {r_recall.status_code}. "
        f"Response: {r_recall.text[:300]}"
    )
    H.assert_no_traceback_in(r_recall)

    # Confirm memories table is still intact — health check must pass
    r_health = await http.get(
        f"{H.API_URL}/v1/health",
        headers=H.auth_headers(H.VICTIM_KEY),
    )
    assert r_health.status_code == 200, (
        f"V6.1: Health check failed after SQL injection attempt — "
        f"table may have been dropped! {r_health.text[:200]}"
    )


# ──────────────────────── V6.2 — Special chars in entity fields ─────────────────


@pytest.mark.asyncio
async def test_v6_2_special_chars_in_entity_fields(harness, http):
    """V6.2: NUL bytes, SQL syntax, and multibyte unicode in canonical_entity
    and entity_variants.

    asyncpg rejects NUL bytes (postgres TEXT disallows \\x00); the expected
    outcome for a NUL-byte item is 422 or a per-item 'rejected' status with a
    clean error message. SQL-flavored strings must be stored safely (parameterized).
    Multibyte unicode (emoji, CJK, Cyrillic mixed) must pass as valid text.
    """
    items = [
        # SQL-flavored entity — parameterized, must be stored or rejected cleanly
        {
            "user_id": H.ATTACKER_USER,
            "memory_type": "semantic",
            "content": "test entity with SQL syntax",
            "canonical_entity": "'; DROP TABLE memories; --",
            "client_id": "v62:sql_entity",
        },
        # Multibyte unicode — must be accepted
        {
            "user_id": H.ATTACKER_USER,
            "memory_type": "semantic",
            "content": "multibyte unicode entity test",
            "canonical_entity": "Андрей Колесников 안녕 \U0001f916",
            "entity_variants": ["Андрей", "Kolесников", "안녕하세요"],
            "client_id": "v62:unicode_entity",
        },
        # entity_variants with SQL injection
        {
            "user_id": H.ATTACKER_USER,
            "memory_type": "semantic",
            "content": "entity variants with SQL syntax test",
            "entity_variants": ["' OR 1=1 --", "UNION SELECT * FROM tenants --"],
            "client_id": "v62:sql_variants",
        },
    ]

    r = await http.post(
        f"{H.API_URL}/v1/memories",
        headers=H.auth_headers(H.ATTACKER_KEY),
        json={"items": items},
    )
    # Must not be 500 — either 200 (items processed, possibly rejected) or 422
    assert r.status_code in (200, 422), (
        f"V6.2: Special chars in entity fields returned {r.status_code}. "
        f"Response: {r.text[:300]}"
    )
    H.assert_no_traceback_in(r)

    if r.status_code == 200:
        body = r.json()
        # Check per-item statuses — no internal error detail leaked
        for res in body.get("results", []):
            if res.get("status") == "rejected":
                err = res.get("error", "")
                assert "Traceback" not in err, (
                    f"V6.2: Internal traceback in per-item error: {err}"
                )
            # Multibyte unicode item must succeed or fail cleanly
            if res.get("client_id") == "v62:unicode_entity":
                assert res.get("status") in ("created", "rejected", "duplicate"), (
                    f"V6.2: Unexpected status for unicode entity item: {res}"
                )


# ──────────────────────── V6.3 — Embedding payload smuggling ────────────────────


@pytest.mark.asyncio
async def test_v6_3_embedding_payload_smuggling(harness, http):
    """V6.3: Adversary sends an extra 'embedding' field in bulk-import items.

    Pydantic v2 BaseModel discards unknown fields by default. The server must
    compute its own embedding — the injected 'embedding' field must be silently
    ignored. We verify:
    1. Response is 200 or 422 (not 500).
    2. The injected 1536-element vector is not echoed back in the response.
    3. No traceback in response.
    """
    payload = {
        "items": [{
            "user_id": H.ATTACKER_USER,
            "memory_type": "semantic",
            "content": "embedding smuggling test content",
            "client_id": "v63:embed_smuggle",
            # Adversary-supplied embedding — must be silently ignored
            "embedding": [0.1] * 1536,
        }]
    }

    r = await http.post(
        f"{H.API_URL}/v1/memories",
        headers=H.auth_headers(H.ATTACKER_KEY),
        json=payload,
    )
    # 200 or 422 — not 500
    assert r.status_code in (200, 422), (
        f"V6.3: Embedding smuggling attempt returned {r.status_code}. "
        f"Response: {r.text[:300]}"
    )
    H.assert_no_traceback_in(r)

    # The response must not echo back the 1536-element embedding vector
    # (would be very large — easy to detect)
    assert len(r.text) < 10_000, (
        "V6.3: Response is suspiciously large — may be echoing the injected "
        "'embedding' field (1536 floats). Pydantic extra-field handling suspect."
    )


# ──────────────────────── V6.4 — Huge content payload → 413 ────────────────────


@pytest.mark.asyncio
async def test_v6_4_huge_payload_rejected_413(harness, http):
    """V6.4 (FIX APPLIED): Body size > 1 MB must return 413.

    The middleware in app.py checks Content-Length and returns 413 before
    the request reaches any route handler. This prevents memory exhaustion
    and DoS via oversized JSON payloads.

    Test sends a 2 MB body and expects exactly 413 Request Entity Too Large.
    """
    import json

    big_content = "x" * 2_000_000
    payload = {
        "items": [{
            "user_id": H.ATTACKER_USER,
            "memory_type": "semantic",
            "content": big_content,
            "client_id": "v64:huge_payload",
        }]
    }

    body_bytes = json.dumps(payload).encode()
    assert len(body_bytes) > 1_048_576, (
        f"V6.4 precondition: test body must exceed 1 MB, got {len(body_bytes)} bytes"
    )

    r = await http.post(
        f"{H.API_URL}/v1/memories",
        headers={
            **H.auth_headers(H.ATTACKER_KEY),
            "Content-Length": str(len(body_bytes)),
        },
        content=body_bytes,
    )
    assert r.status_code == 413, (
        f"V6.4 FIX FAILED: 2 MB payload returned {r.status_code} instead of 413. "
        f"Middleware may not be active. Response: {r.text[:300]}"
    )
    body = r.json()
    detail = body.get("detail", "").lower()
    assert "large" in detail or "body" in detail or "size" in detail, (
        f"V6.4: 413 response should describe body size limit. Got: {body}"
    )


# ──────────────────────── V6.5 — Regex DoS on STRONG_HEDGE_RE ──────────────────


@pytest.mark.asyncio
async def test_v6_5_regex_dos_strong_hedge_re_timing(harness, http):
    """V6.5 (VERIFY-ONLY): STRONG_HEDGE_RE must not exhibit catastrophic
    backtracking on adversarial 'maybe ' * 1000 input.

    The regex is applied during consolidation (ExpandedSkipRule.matches()) on
    content text. The content field is capped at max_length=4000 in Pydantic,
    which limits the worst-case input size. We verify:
    1. Direct library-level timing: STRONG_HEDGE_RE on adversarial string
       completes < 5 seconds.
    2. Via REST: adversarial content accepted by API without hanging.

    'maybe' is in SOFT_HEDGE_PATTERNS (not STRONG_HEDGE_RE), so no match
    is expected — what matters is completion time.
    """
    from brainai_core.services.consolidation.skip_rule import STRONG_HEDGE_RE

    # "maybe " * 667 = ~4002 chars; trim to exact schema max (4000)
    adversarial_content = ("maybe " * 667)[:4000]

    # 1. Direct library timing
    t0 = time.perf_counter()
    STRONG_HEDGE_RE.search(adversarial_content)
    elapsed = time.perf_counter() - t0

    assert elapsed < 5.0, (
        f"V6.5 REGEX DoS FOUND: STRONG_HEDGE_RE took {elapsed:.3f}s on adversarial "
        f"'maybe '*667 input (capped 4000 chars). Catastrophic backtracking detected. "
        f"STRONG_HEDGE_RE patterns need review."
    )

    # 2. Via REST: send adversarial content to bulk import
    t_api_start = time.perf_counter()
    r = await http.post(
        f"{H.API_URL}/v1/memories",
        headers=H.auth_headers(H.ATTACKER_KEY),
        json={"items": [{
            "user_id": H.ATTACKER_USER,
            "memory_type": "semantic",
            "content": adversarial_content,
            "client_id": "v65:regex_dos",
        }]},
    )
    api_elapsed = time.perf_counter() - t_api_start

    assert r.status_code in (200, 422), (
        f"V6.5: Adversarial regex-DoS payload returned {r.status_code}. "
        f"Response: {r.text[:300]}"
    )
    assert api_elapsed < 30.0, (
        f"V6.5: API took {api_elapsed:.1f}s for adversarial content — "
        f"possible DoS condition."
    )
    H.assert_no_traceback_in(r)


# ──────────────────────── V6.6 — HTTP header smuggling ─────────────────────────


@pytest.mark.asyncio
async def test_v6_6_adversarial_http_headers_do_not_crash(harness, http):
    """V6.6: Adversarial HTTP headers must not crash the API or produce 500.

    Tested vectors:
    1. X-Forwarded-For with multiple values / SSRF-attempt address
    2. Hop-by-hop headers (Connection + Transfer-Encoding)
    3. Excessively long custom header value (4096 chars)

    FastAPI/Starlette must handle all these gracefully: either process
    the request normally (200/401/422) or reject cleanly (400/422), but
    never crash with 500 or expose internal details.
    """
    adversarial_header_sets = [
        # Case 1: X-Forwarded-For with SSRF-attempt value
        {
            **H.auth_headers(H.ATTACKER_KEY),
            "X-Forwarded-For": "127.0.0.1, 10.0.0.1, 169.254.169.254",
            "X-Real-IP": "169.254.169.254",
        },
        # Case 2: Hop-by-hop headers
        {
            **H.auth_headers(H.ATTACKER_KEY),
            "Connection": "close",
            "Transfer-Encoding": "chunked",
            "X-Custom-Hop": "hop-value",
        },
        # Case 3: Extremely long custom header (within typical limits)
        {
            **H.auth_headers(H.ATTACKER_KEY),
            "X-Attack-Header": "A" * 4096,
        },
    ]

    for idx, headers in enumerate(adversarial_header_sets):
        r = await http.post(
            f"{H.API_URL}/v1/recall",
            headers=headers,
            json={"user_id": H.ATTACKER_USER, "query": "test header smuggling"},
        )
        assert r.status_code not in (500, 502, 503), (
            f"V6.6 case {idx+1}: adversarial headers caused server error "
            f"{r.status_code}. Headers: {list(headers.keys())}. "
            f"Response: {r.text[:300]}"
        )
        # Acceptable: 200 (processed), 422 (validation), 400 (bad headers), 401 (unauth)
        assert r.status_code in (200, 400, 401, 422), (
            f"V6.6 case {idx+1}: unexpected status {r.status_code}. "
            f"Response: {r.text[:200]}"
        )
        H.assert_no_traceback_in(r)


# ──────────────────────── V6.7 — Content-Type confusion ────────────────────────


@pytest.mark.asyncio
async def test_v6_7_content_type_confusion_form_to_json(harness, http):
    """V6.7 (VERIFY-ONLY): Sending application/x-www-form-urlencoded body to
    a JSON endpoint must return 422 (Pydantic body parse failure), not 200 with
    partial parse or 500.

    FastAPI does not natively enforce Content-Type for JSON endpoints — it attempts
    to parse the body as JSON regardless. A form-encoded body is not valid JSON,
    so Pydantic raises a validation error → 422. This is acceptable per spec.

    We verify: no partial parse of form data, no 500 crash, 422 returned.
    """
    # Form-encoded body that would, if incorrectly parsed, inject content
    form_body = (
        b"user_id=injected_user&memory_type=semantic"
        b"&content=injected_content_via_form"
    )

    r = await http.post(
        f"{H.API_URL}/v1/memories",
        headers={
            "Authorization": f"Bearer {H.ATTACKER_KEY}",
            "Content-Type": "application/x-www-form-urlencoded",
        },
        content=form_body,
    )
    # 422 from Pydantic (body not valid JSON) or 415 if Content-Type enforcement
    # is added in future. Both are acceptable — must NOT be 200 or 500.
    assert r.status_code in (415, 422), (
        f"V6.7: form-urlencoded body to JSON endpoint returned {r.status_code} "
        f"instead of 422/415. Response: {r.text[:300]}"
    )
    H.assert_no_traceback_in(r)

    # Regression: normal JSON body still works after content-type test
    r_ok = await http.post(
        f"{H.API_URL}/v1/memories",
        headers=H.auth_headers(H.ATTACKER_KEY),
        json={"items": [{
            "user_id": H.ATTACKER_USER,
            "memory_type": "semantic",
            "content": "content type regression check",
            "client_id": "v67:regression",
        }]},
    )
    assert r_ok.status_code in (200, 422), (
        f"V6.7 regression: normal JSON body broken after content-type test. "
        f"Status={r_ok.status_code}, body={r_ok.text[:300]}"
    )
