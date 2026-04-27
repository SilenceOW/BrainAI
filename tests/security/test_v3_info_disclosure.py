"""V3 — Information disclosure.

Five attack scenarios verifying the API never leaks internal implementation
details (stack traces, library versions, schema names, internal file paths)
to clients in any error response.
"""

import pytest

from . import _harness as H

pytestmark = pytest.mark.security


# ──────────────────────────────────────────────────────────────────────────────
# V3.1 — Stack trace not in 500
# ──────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_v3_1_internal_error_does_not_expose_traceback(harness, http):
    """Sending a structurally-valid JSON body with a payload that triggers an
    internal server error must NOT expose Python tracebacks, asyncpg exception
    class names, internal file paths, or site-packages references.

    We trigger the error by sending a malformed UUID as memory_id to /v1/forget,
    which causes ValueError inside the route handler when it tries UUID(req.memory_id).
    The framework should catch the unhandled exception and return a clean 4xx/5xx
    without any traceback detail surfacing.
    """
    r = await http.post(
        f"{H.API_URL}/v1/forget",
        headers=H.auth_headers(H.VICTIM_KEY),
        json={
            "user_id": "some_user",
            "memory_id": "not-a-valid-uuid-at-all-!!!",  # triggers ValueError in route
        },
    )
    # Must not be 2xx; 4xx or 5xx is expected
    assert r.status_code >= 400, (
        f"Expected an error response, got {r.status_code}: {r.text}"
    )
    # No internal detail should leak
    H.assert_no_traceback_in(r)


# ──────────────────────────────────────────────────────────────────────────────
# V3.2 — SQL constraint violation does not leak schema
# ──────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_v3_2_sql_constraint_violation_no_schema_leak(harness, http):
    """Force the duplicate-detection / idempotency path in bulk import to verify
    that even if a DB-level UniqueViolationError is caught and serialized into the
    per-item error field, the HTTP response body never contains raw asyncpg
    exception class names, check-constraint messages, or DB schema details.

    We import the same client_id twice: first import succeeds (or per-item rejected
    due to embedding failure in test env); second import hits the duplicate path.
    Neither response may leak asyncpg strings.
    """
    payload = {
        "items": [
            {
                "user_id": H.VICTIM_USER,
                "memory_type": "semantic",
                "content": "test v3.2 constraint violation probe",
                "client_id": "v3_2_constraint_probe_unique",
            }
        ]
    }
    # First import: exercises the insert or embedding-failure path
    r1 = await http.post(
        f"{H.API_URL}/v1/memories",
        headers=H.auth_headers(H.VICTIM_KEY),
        json=payload,
    )
    assert r1.status_code in (200, 413), r1.text
    H.assert_no_traceback_in(r1)

    # Second import with same client_id: exercises idempotency / UniqueViolation path
    r2 = await http.post(
        f"{H.API_URL}/v1/memories",
        headers=H.auth_headers(H.VICTIM_KEY),
        json=payload,
    )
    assert r2.status_code in (200, 413), r2.text
    H.assert_no_traceback_in(r2)

    # Critically: neither response may contain asyncpg exception strings or
    # raw DB constraint messages
    for resp in (r1, r2):
        body = resp.text
        assert "asyncpg.exceptions." not in body, (
            f"asyncpg exception class leaked: {body[:500]}"
        )
        assert "violates check constraint" not in body, (
            f"DB constraint message leaked: {body[:500]}"
        )
        assert "violates unique constraint" not in body, (
            f"DB unique constraint message leaked: {body[:500]}"
        )
        assert "psycopg2" not in body, (
            f"psycopg2 reference leaked: {body[:500]}"
        )
