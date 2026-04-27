"""V7.6 — Embedding bomb / large metadata (Postgres TOAST handles transparently)."""

import pytest

from . import _harness as H

pytestmark = pytest.mark.security


@pytest.mark.asyncio
async def test_v7_6_large_metadata_field_postgres_toast(harness, http):
    """V7.6: Large metadata field (100 KB+ JSON) — Postgres TOAST handles transparently.

    Verify that bulk-import with large metadata doesn't crash or fail unexpectedly.
    Postgres automatically handles out-of-line storage (TOAST) for large JSONB.
    Expected: 200 (success) if no Pydantic limit, or 422 if a field limit is enforced.
    """
    large_metadata = {
        "long_field": "x" * 100_000,  # 100 KB string
        "nested": {
            "deep_value": "y" * 50_000,
        },
    }

    r = await http.post(
        f"{H.API_URL}/v1/memories",
        headers=H.auth_headers(H.ATTACKER_KEY),
        json={
            "items": [
                {
                    "user_id": "user_large_meta",
                    "memory_type": "semantic",
                    "content": "test content",
                    "metadata": large_metadata,
                    "client_id": "v76:large_metadata",
                }
            ]
        },
    )

    # Should succeed (200) or fail validation (422), but NOT crash (500)
    assert r.status_code in (200, 422), (
        f"V7.6: Large metadata returned {r.status_code}, expected 200 or 422. "
        f"Response: {r.text[:300]}"
    )
    H.assert_no_traceback_in(r)
