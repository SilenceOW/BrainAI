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
