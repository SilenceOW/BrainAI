"""V7.4 — Huge content payload (content > 4000 chars → 422 via Pydantic)."""

import pytest

from . import _harness as H

pytestmark = pytest.mark.security


@pytest.mark.asyncio
async def test_v7_4_huge_content_exceeds_pydantic_limit(harness, http):
    """V7.4: Content > 4000 chars (Pydantic max_length=4000) → 422.

    Verify that oversized content is rejected at validation layer without
    crashing the API or consuming excessive memory.
    """
    huge_content = "x" * 5000  # Exceeds 4000-char limit

    r = await http.post(
        f"{H.API_URL}/v1/memories",
        headers=H.auth_headers(H.ATTACKER_KEY),
        json={
            "items": [
                {
                    "user_id": "user_huge",
                    "memory_type": "semantic",
                    "content": huge_content,
                    "client_id": "v74:huge",
                }
            ]
        },
    )

    assert r.status_code == 422, (
        f"V7.4: Content > 4000 chars should return 422, got {r.status_code}. "
        f"Response: {r.text[:300]}"
    )
    H.assert_no_traceback_in(r)
