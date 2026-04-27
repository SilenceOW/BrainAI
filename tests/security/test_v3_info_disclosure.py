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
