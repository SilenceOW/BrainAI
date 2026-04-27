"""V7.1 — Bulk-import spam (100 items normal, 1000+ items → 422)."""

import pytest

from . import _harness as H

pytestmark = pytest.mark.security


@pytest.mark.asyncio
async def test_v7_1_bulk_import_spam_normal_100_items(harness, http):
    """V7.1a: 100 items in one bulk-import request should succeed (within limit).

    _BULK_IMPORT_MAX_ITEMS = 100 in memories.py. Verify that exactly 100 items
    returns 200 and processes successfully.
    """
    items = [
        {
            "user_id": "user_abc",
            "memory_type": "semantic",
            "content": f"memory item #{i}",
            "client_id": f"v71:bulk:item_{i}",
        }
        for i in range(100)
    ]

    r = await http.post(
        f"{H.API_URL}/v1/memories",
        headers=H.auth_headers(H.ATTACKER_KEY),
        json={"items": items},
    )

    assert r.status_code == 200, (
        f"V7.1a: 100 items should return 200, got {r.status_code}. "
        f"Response: {r.text[:300]}"
    )
    H.assert_no_traceback_in(r)

    body = r.json()
    assert body["created_count"] == 100, (
        f"V7.1a: Expected 100 created, got {body['created_count']}"
    )


@pytest.mark.asyncio
async def test_v7_1_bulk_import_spam_exceeds_limit(harness, http):
    """V7.1b: 1000 items in one request should be rejected with 413.

    Exceeding _BULK_IMPORT_MAX_ITEMS = 100 triggers 422 (Pydantic validation).
    Verify that large bulk requests fail gracefully without DoS.
    """
    items = [
        {
            "user_id": "user_abc",
            "memory_type": "semantic",
            "content": f"memory item #{i}",
            "client_id": f"v71:spam:item_{i}",
        }
        for i in range(1000)
    ]

    r = await http.post(
        f"{H.API_URL}/v1/memories",
        headers=H.auth_headers(H.ATTACKER_KEY),
        json={"items": items},
    )

    # Either 413 (entity too large) or 422 (validation error) are acceptable.
    # The key is that it doesn't crash the server (500) or get processed.
    assert r.status_code in (413, 422), (
        f"V7.1b: 1000 items should reject with 413/422, got {r.status_code}. "
        f"Response: {r.text[:300]}"
    )
    H.assert_no_traceback_in(r)
