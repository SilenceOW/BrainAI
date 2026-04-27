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


# ──────────────────────────────────────────────────────────────────────────────
# V3.3 — OpenAPI exposure — verify accessibility and content
# ──────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_v3_3_openapi_exposure_known_state(harness, http):
    """Verify the accessibility state of OpenAPI docs endpoints.

    In dev/test, FastAPI exposes /openapi.json, /docs, /redoc by default — this
    is accepted behavior for the current phase. The test documents the known state
    and checks that the schema does NOT leak sensitive internal information:
    - No API key values embedded in schema
    - No internal database URLs or connection strings
    - No file system paths
    - No environment variable values

    KNOWN STATE: /openapi.json, /docs, /redoc return 200 (unauthenticated).
    This is intentional for the current dev/test phase.
    """
    # 1. Check endpoint availability (200=open, 401/404=protected/disabled — all OK)
    for path in ("/openapi.json", "/docs", "/redoc"):
        r = await http.get(f"{H.API_URL}{path}")
        assert r.status_code in (200, 401, 404), (
            f"Unexpected status for {path}: {r.status_code}"
        )

    # 2. If OpenAPI schema is public, verify no sensitive data embedded in it
    r_schema = await http.get(f"{H.API_URL}/openapi.json")
    if r_schema.status_code == 200:
        schema_text = r_schema.text

        # Must not leak actual test API key values
        assert H.VICTIM_KEY not in schema_text, (
            "Victim API key embedded in OpenAPI schema!"
        )
        assert H.ATTACKER_KEY not in schema_text, (
            "Attacker API key embedded in OpenAPI schema!"
        )

        # Must not contain database URLs or connection strings
        assert "postgres://" not in schema_text.lower(), (
            "Database URL embedded in OpenAPI schema!"
        )
        assert "DATABASE_URL" not in schema_text, (
            "DATABASE_URL env var referenced in OpenAPI schema!"
        )
        assert "REDIS_URL" not in schema_text, (
            "REDIS_URL env var referenced in OpenAPI schema!"
        )
        assert "OPENROUTER_API_KEY" not in schema_text, (
            "OPENROUTER_API_KEY env var referenced in OpenAPI schema!"
        )

        # Must not expose file system paths
        assert "/Users/" not in schema_text, (
            "Filesystem path embedded in OpenAPI schema!"
        )
        assert "site-packages" not in schema_text, (
            "site-packages path in OpenAPI schema!"
        )


# ──────────────────────────────────────────────────────────────────────────────
# V3.4 — /v1/health does not leak version numbers
# ──────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_v3_4_health_endpoint_no_version_leak(harness, http):
    """Verify-only: /v1/health response must not contain version strings.

    Current implementation returns:
      {"status": "ok/degraded", "components": {"postgres": "ok", "redis": "ok", ...}}

    Component values are only "ok", "not connected", or "error: <exception message>".
    None of these paths should emit version strings like "1.2.3" or "asyncpg 0.29".

    The health.py route uses f"error: {e}" for exception messages. If asyncpg
    or postgres embed version info in their exception __str__, this would leak.
    The test catches that case explicitly.
    """
    import re

    r = await http.get(f"{H.API_URL}/v1/health")
    assert r.status_code == 200, f"Health check failed: {r.status_code} {r.text}"

    body = r.text

    # No X.Y.Z version strings should appear in the response body
    version_3part = re.compile(r"\d+\.\d+\.\d+")
    matches_3 = version_3part.findall(body)
    assert not matches_3, (
        f"Three-part version string(s) found in /v1/health: {matches_3!r}\n"
        f"Full response: {body}"
    )

    # No X.Y (two-part) version strings (e.g. "asyncpg 0.29", "Python 3.11")
    version_2part = re.compile(r"\b\d+\.\d+\b")
    matches_2 = version_2part.findall(body)
    assert not matches_2, (
        f"Two-part version string(s) found in /v1/health: {matches_2!r}\n"
        f"Full response: {body}"
    )

    # Verify expected response structure
    data = r.json()
    assert "status" in data, f"Missing 'status' key in health response: {data!r}"
    assert data["status"] in ("ok", "degraded"), (
        f"Unexpected status value: {data['status']!r}"
    )


# ──────────────────────────────────────────────────────────────────────────────
# V3.5 — Verbose 4xx — Pydantic validation error shape
# ──────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_v3_5_pydantic_validation_error_safe_shape(harness, http):
    """Pydantic 422 validation errors for invalid client payloads are acceptable
    — they inform the caller what they did wrong (loc/msg/type). But they must NOT:
    - Reference internal server state or class names beyond field validation
    - Expose file system paths (site-packages, /Users/...)
    - Expose DB connection info or other env vars
    - Include traceback fragments

    We trigger a 422 by sending memory_type="garbage" (not a valid Literal value).
    FastAPI wraps the Pydantic error in {"detail": [{"loc":..., "msg":..., "type":...}]}.
    This is user-facing and acceptable — we verify its shape is clean.
    """
    r = await http.post(
        f"{H.API_URL}/v1/memories",
        headers=H.auth_headers(H.ATTACKER_KEY),
        json={
            "items": [
                {
                    "user_id": "test_user",
                    "memory_type": "garbage",  # invalid Literal → 422
                    "content": "test content for V3.5",
                }
            ]
        },
    )
    assert r.status_code == 422, (
        f"Expected 422 for invalid memory_type, got {r.status_code}: {r.text}"
    )

    body = r.json()

    # FastAPI 422 wraps Pydantic errors in {"detail": [...]}
    assert "detail" in body, f"Missing 'detail' in 422 response: {body!r}"
    detail = body["detail"]
    assert isinstance(detail, list) and len(detail) > 0, (
        f"Expected non-empty detail list, got: {detail!r}"
    )

    # Each error item must have the standard Pydantic error fields (user-facing, OK)
    for err in detail:
        assert "loc" in err, f"Missing 'loc' in error item: {err!r}"
        assert "msg" in err, f"Missing 'msg' in error item: {err!r}"
        assert "type" in err, f"Missing 'type' in error item: {err!r}"

    # The full response text must NOT contain internal implementation details
    H.assert_no_traceback_in(r)

    body_text = r.text
    # No env vars in 422 response
    assert "DATABASE_URL" not in body_text, "DB URL leaked in 422 response"
    assert "REDIS_URL" not in body_text, "Redis URL leaked in 422 response"
    assert "OPENROUTER_API_KEY" not in body_text, "API key name leaked in 422 response"

    # No internal DB field names leaked
    assert "api_key_hash" not in body_text, (
        "Internal DB column name leaked in 422 response"
    )

    # No filesystem paths
    assert "/Users/" not in body_text, "Filesystem path in 422 response"
    assert "site-packages" not in body_text, "site-packages path in 422 response"
