"""forget(memory_id) must invalidate via bitemporal RETRACT (invalid_at=NOW, is_active=false),
not run an ILIKE substring delete."""

import os
import pytest
import pytest_asyncio
from dataclasses import dataclass
from uuid import uuid4
from asgi_lifespan import LifespanManager
from httpx import AsyncClient, ASGITransport

from brainai_api.app import app
from brainai_api.auth import hash_api_key
from brainai_core.adapters.postgres import PostgresAdapter

DATABASE_URL = os.environ["DATABASE_URL"]


@dataclass
class _T:
    id: str
    api_key: str


@dataclass
class _M:
    id: str


@pytest_asyncio.fixture
async def seed_memory():
    pg = PostgresAdapter(DATABASE_URL)
    await pg.connect()
    tid = f"org_forget_{uuid4().hex[:6]}"
    key = f"forget_{uuid4().hex[:8]}"
    t = _T(id=tid, api_key=key)
    try:
        await pg.execute(
            "INSERT INTO tenants (id, name, api_key_hash) VALUES ($1,$1,$2) "
            "ON CONFLICT (id) DO UPDATE SET api_key_hash=$2",
            tid, hash_api_key(key),
        )
        # Adapt INSERT to actual `memories` schema (check db/init_v02.sql).
        # Required cols (likely): id, tenant_id, user_id, memory_type, content, confidence, is_active, valid_at
        # embedding is VECTOR(1536) NOT NULL — use a zero vector for fixture
        zero_vec = "[" + ",".join(["0"] * 1536) + "]"
        row = await pg.fetchrow(
            """INSERT INTO memories
                (tenant_id, user_id, memory_type, content, confidence,
                 is_active, valid_at, embedding)
               VALUES ($1, 'u1', 'semantic', 'forget-me-test', 0.9, TRUE, NOW(), $2::vector)
               RETURNING id""",
            tid, zero_vec,
        )
        m = _M(id=str(row["id"]))
        yield t, m
    finally:
        await pg.execute("DELETE FROM memories WHERE tenant_id=$1", tid)
        await pg.execute("DELETE FROM audit_log WHERE tenant_id=$1", tid)
        await pg.execute("DELETE FROM tenants WHERE id=$1", tid)
        await pg.close()


@pytest.mark.asyncio
async def test_forget_invalidates_bitemporally(seed_memory):
    tenant, memory = seed_memory
    async with LifespanManager(app):
        async with AsyncClient(transport=ASGITransport(app=app),
                                base_url="http://test") as ac:
            r = await ac.post(
                f"/v1/memories/{memory.id}/forget",
                headers={"Authorization": f"Bearer {tenant.api_key}"},
            )
    assert r.status_code in (200, 204), r.text

    pg = PostgresAdapter(DATABASE_URL)
    await pg.connect()
    try:
        row = await pg.fetchrow(
            "SELECT invalid_at, is_active FROM memories WHERE id=$1",
            memory.id,
        )
    finally:
        await pg.close()
    assert row is not None
    assert row["invalid_at"] is not None, "invalid_at should be set after forget"
    assert row["is_active"] is False


@pytest.mark.asyncio
async def test_forget_rejects_cross_tenant(seed_memory):
    """Tenant B trying to forget tenant A's memory must get 404."""
    tenant_a, memory = seed_memory
    pg = PostgresAdapter(DATABASE_URL)
    await pg.connect()
    key_b = f"other_{uuid4().hex[:8]}"
    tid_b = f"org_other_{uuid4().hex[:6]}"
    try:
        await pg.execute(
            "INSERT INTO tenants (id, name, api_key_hash) VALUES ($1,$1,$2) "
            "ON CONFLICT (id) DO UPDATE SET api_key_hash=$2",
            tid_b, hash_api_key(key_b),
        )
        async with LifespanManager(app):
            async with AsyncClient(transport=ASGITransport(app=app),
                                    base_url="http://test") as ac:
                r = await ac.post(
                    f"/v1/memories/{memory.id}/forget",
                    headers={"Authorization": f"Bearer {key_b}"},
                )
        assert r.status_code in (403, 404), r.text
    finally:
        await pg.execute("DELETE FROM audit_log WHERE tenant_id=$1", tid_b)
        await pg.execute("DELETE FROM tenants WHERE id=$1", tid_b)
        await pg.close()
