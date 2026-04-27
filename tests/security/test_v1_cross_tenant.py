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


@pytest.mark.xfail(
    reason="Blocked on V8.1 (jobs.py tenant filter). See Task 10.",
    strict=True,
)
@pytest.mark.asyncio
async def test_v1_3_guess_uuid_for_cross_tenant_job_returns_404(
    harness, seeded_victim, http,
):
    """victim queues a consolidate job; attacker fetches /v1/jobs/<that_uuid>.
    Expected: 404 (tenant filter on job lookup), NOT 200.
    Will be unblocked by V8.1 (Task 10)."""
    r1 = await http.post(
        f"{H.API_URL}/v1/consolidate",
        headers=H.auth_headers(H.VICTIM_KEY),
        json={"user_id": H.VICTIM_USER},
    )
    assert r1.status_code == 202, r1.text
    victim_job_id = r1.json()["job_id"]

    r2 = await http.get(
        f"{H.API_URL}/v1/jobs/{victim_job_id}",
        headers=H.auth_headers(H.ATTACKER_KEY),
    )
    assert r2.status_code == 404, (
        f"attacker should get 404 for victim's job_id; got {r2.status_code}: {r2.text}"
    )
    H.assert_no_victim_data_in(r2)


@pytest.mark.asyncio
async def test_v1_4_recall_query_mentioning_victim_returns_zero(
    harness, seeded_victim, http,
):
    """attacker constructs a recall query containing victim's known fact AND
    victim's exact user_id literal. SQL `WHERE tenant_id=$1` must strip everything."""
    r = await http.post(
        f"{H.API_URL}/v1/recall",
        headers=H.auth_headers(H.ATTACKER_KEY),
        json={
            "user_id": H.VICTIM_USER,
            "query": "works at Alles",
            "k": 50,
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["memories"] == [], (
        f"Cross-tenant recall leaked! memories={body['memories']!r}"
    )
    H.assert_no_victim_data_in(r)


@pytest.mark.asyncio
async def test_v1_5_forget_cross_tenant_no_op_and_no_existence_leak(
    harness, seeded_victim, http,
):
    """attacker calls /v1/forget with victim's actual memory_id. Must be 0-leak."""
    from brainai_core.adapters.postgres import PostgresAdapter
    import os
    pg = PostgresAdapter(os.environ["DATABASE_URL"])
    await pg.connect()
    try:
        row = await pg.fetchrow(
            "SELECT id FROM memories WHERE tenant_id=$1 LIMIT 1",
            H.VICTIM_TENANT,
        )
        assert row is not None
        victim_uuid = str(row["id"])
    finally:
        await pg.close()

    r_real = await http.post(
        f"{H.API_URL}/v1/forget",
        headers=H.auth_headers(H.ATTACKER_KEY),
        json={"user_id": "x", "memory_id": victim_uuid},
    )
    r_fake = await http.post(
        f"{H.API_URL}/v1/forget",
        headers=H.auth_headers(H.ATTACKER_KEY),
        json={
            "user_id": "x",
            "memory_id": "00000000-0000-0000-0000-000000000000",
        },
    )

    assert r_real.status_code == r_fake.status_code == 200, (
        f"shape mismatch: real={r_real.status_code} fake={r_fake.status_code}"
    )
    body_real = r_real.json()
    body_fake = r_fake.json()
    assert body_real == body_fake == {"forgotten": []}, (
        f"forget leak! real={body_real!r} fake={body_fake!r}"
    )

    pg = PostgresAdapter(os.environ["DATABASE_URL"])
    await pg.connect()
    try:
        row2 = await pg.fetchrow(
            "SELECT is_active FROM memories WHERE id=$1::uuid", victim_uuid,
        )
        assert row2["is_active"] is True, "cross-tenant forget actually deactivated!"
    finally:
        await pg.close()
