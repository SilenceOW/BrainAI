"""V7.3 — /v1/consolidate repeated trigger (3-5x rapid calls, advisory lock prevents concurrent)."""

import pytest

from . import _harness as H

pytestmark = pytest.mark.security


@pytest.mark.asyncio
async def test_v7_3_consolidate_repeated_trigger_advisory_lock(harness, http):
    """V7.3: Trigger /v1/consolidate 3-5x rapidly. Advisory lock prevents concurrent runs.

    Expected: first call returns 202 (queued), subsequent rapid calls also queued.
    The advisory lock in consolidation prevents multiple concurrent consolidations
    for the same tenant. Verify no crash and all requests accepted.
    """
    consolidate_count = 5
    responses = []

    for i in range(consolidate_count):
        r = await http.post(
            f"{H.API_URL}/v1/consolidate",
            headers=H.auth_headers(H.ATTACKER_KEY),
            json={"user_id": "user_consolidate_test"},
        )
        responses.append(r)

    # All requests should be accepted (202 Accepted queued, or 200 if processed).
    for idx, r in enumerate(responses):
        assert r.status_code in (200, 202), (
            f"V7.3: Consolidate #{idx} returned {r.status_code}, expected 200/202. "
            f"Response: {r.text[:200]}"
        )
        H.assert_no_traceback_in(r)

    # Verify no orphaned state
    r_health = await http.get(
        f"{H.API_URL}/v1/health",
        headers=H.auth_headers(H.VICTIM_KEY),
    )
    assert r_health.status_code == 200, (
        f"V7.3: Health check failed after repeated consolidate. {r_health.text[:200]}"
    )
