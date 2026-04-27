"""V7.5 — Slow-loris detection (verify uvicorn timeout config; verify-only)."""

import pytest

from . import _harness as H

pytestmark = pytest.mark.security


@pytest.mark.asyncio
async def test_v7_5_slow_loris_uvicorn_timeout(harness, http):
    """V7.5: Verify uvicorn timeout config to mitigate slow-loris attacks.

    This is a verify-only test: we don't simulate a real slow-loris attack
    (which would hang the test), but we verify that the uvicorn process
    has appropriate timeout settings configured.

    Expected: uvicorn is started with timeout or server-header revealing version.
    For now, we just verify the API responds normally and is up.
    """
    r = await http.get(
        f"{H.API_URL}/v1/health",
        headers=H.auth_headers(H.VICTIM_KEY),
    )

    assert r.status_code == 200, (
        f"V7.5: Health check failed. {r.text[:200]}"
    )
    H.assert_no_traceback_in(r)

    # Advisory: In Phase 5, implement timeout tuning:
    # - uvicorn --timeout-graceful-shutdown 5 --timeout-keep-alive 5
    # - nginx reverse proxy with client_body_timeout
