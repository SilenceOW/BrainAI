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


@pytest.mark.asyncio
async def test_v1_2_same_client_id_from_two_tenants_no_collision(
    harness, seeded_victim, http,
):
    """attacker_t bulk-imports an item with client_id='victim:job'
    (same client_id victim used). Must succeed AND must produce a NEW
    memory in attacker_t's namespace, not return victim's UUID."""
    r = await http.post(
        f"{H.API_URL}/v1/memories",
        headers=H.auth_headers(H.ATTACKER_KEY),
        json={
            "items": [{
                "user_id": "any_attacker_user",
                "memory_type": "semantic",
                "content": "totally innocent attacker memory",
                "client_id": "victim:job",
            }],
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["created_count"] == 1, body
    new_id = body["results"][0]["id"]
    from brainai_core.adapters.postgres import PostgresAdapter
    import os, uuid
    pg = PostgresAdapter(os.environ["DATABASE_URL"])
    await pg.connect()
    try:
        row = await pg.fetchrow(
            "SELECT tenant_id FROM memories WHERE id=$1", uuid.UUID(new_id),
        )
        assert row is not None
        assert row["tenant_id"] == H.ATTACKER_TENANT, (
            f"client_id collision leaked to victim_t! got tenant_id={row['tenant_id']}"
        )
    finally:
        await pg.close()
