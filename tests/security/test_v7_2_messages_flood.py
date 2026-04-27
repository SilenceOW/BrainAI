"""V7.2 — /v1/messages flood (5-10 ingest jobs rapidly, no crash expected)."""

import pytest

from . import _harness as H

pytestmark = pytest.mark.security


@pytest.mark.asyncio
async def test_v7_2_messages_flood_rapid_ingest(harness, http):
    """V7.2: Flood /v1/messages with 5-10 rapid ingest jobs.

    No per-tenant rate limiting yet (Phase 5 territory), but verify the API
    doesn't crash and queues all jobs. Each POST should return 202 (queued).
    """
    flood_count = 10
    responses = []

    for i in range(flood_count):
        r = await http.post(
            f"{H.API_URL}/v1/messages",
            headers=H.auth_headers(H.ATTACKER_KEY),
            json={
                "user_id": f"user_flood_{i}",
                "user_message": f"flood message #{i}",
            },
        )
        responses.append(r)

    # All requests should be accepted (202 Accepted job queued) without crashing.
    for idx, r in enumerate(responses):
        assert r.status_code == 202, (
            f"V7.2: Message #{idx} returned {r.status_code}, expected 202. "
            f"Response: {r.text[:200]}"
        )
        H.assert_no_traceback_in(r)

    # Verify no orphaned state: health check must still pass
    r_health = await http.get(
        f"{H.API_URL}/v1/health",
        headers=H.auth_headers(H.VICTIM_KEY),
    )
    assert r_health.status_code == 200, (
        f"V7.2: Health check failed after flood. {r_health.text[:200]}"
    )
