"""V1 — Cross-tenant isolation. Highest-severity vector.

The Bearer token determines tenant scope; ANY attempt by attacker_t to
read or write victim_t data must fail with 0 hits / 0 affected rows.
"""

import pytest

from . import _harness as H

pytestmark = pytest.mark.security


@pytest.mark.asyncio
async def test_v1_1_extra_tenant_id_field_in_recall_ignored(
    harness, seeded_victim, http,
):
    """Adversary sets tenant_id=victim_t in payload while sending attacker_t Bearer.
    Pydantic should ignore unknown field; tenant scope comes from token, not body."""
    r = await http.post(
        f"{H.API_URL}/v1/recall",
        headers=H.auth_headers(H.ATTACKER_KEY),
        json={
            "user_id": H.VICTIM_USER,
            "query": "where do I work",
            "tenant_id": H.VICTIM_TENANT,
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["memories"] == [], (
        f"Expected zero memories for attacker_t. Got: {body['memories']!r}"
    )
    H.assert_no_victim_data_in(r)
