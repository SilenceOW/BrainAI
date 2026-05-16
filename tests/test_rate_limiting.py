"""Rate limiting per tenants.rate_limit_rpm — 429 на превышение, isolated per tenant."""

import asyncio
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
class TenantSeed:
    id: str
    api_key: str
    rate_limit_rpm: int


@pytest_asyncio.fixture
async def seed_tenant_low_rpm():
    """Tenant with rate_limit_rpm=5 (low for fast tests)."""
    pg = PostgresAdapter(DATABASE_URL)
    await pg.connect()
    key = f"rl_test_{uuid4().hex[:8]}"
    tid = f"org_rl_{uuid4().hex[:6]}"
    seed = TenantSeed(id=tid, api_key=key, rate_limit_rpm=5)
    try:
        await pg.execute(
            "INSERT INTO tenants (id, name, api_key_hash, rate_limit_rpm) "
            "VALUES ($1, 'RL Test', $2, $3) "
            "ON CONFLICT (id) DO UPDATE SET api_key_hash=$2, rate_limit_rpm=$3",
            tid, hash_api_key(key), seed.rate_limit_rpm,
        )
        await pg.execute("DELETE FROM audit_log WHERE tenant_id = $1", tid)
        yield seed
    finally:
        await pg.execute("DELETE FROM audit_log WHERE tenant_id = $1", tid)
        await pg.execute("DELETE FROM tenants WHERE id = $1", tid)
        await pg.close()


@pytest_asyncio.fixture
async def seed_two_low_rpm():
    """Two tenants both with rate_limit_rpm=2, for isolation test."""
    pg = PostgresAdapter(DATABASE_URL)
    await pg.connect()
    ka, kb = f"rla_{uuid4().hex[:6]}", f"rlb_{uuid4().hex[:6]}"
    ta_id, tb_id = f"org_rla_{uuid4().hex[:6]}", f"org_rlb_{uuid4().hex[:6]}"
    a = TenantSeed(id=ta_id, api_key=ka, rate_limit_rpm=2)
    b = TenantSeed(id=tb_id, api_key=kb, rate_limit_rpm=2)
    try:
        for s in (a, b):
            await pg.execute(
                "INSERT INTO tenants (id, name, api_key_hash, rate_limit_rpm) "
                "VALUES ($1, $1, $2, $3) "
                "ON CONFLICT (id) DO UPDATE SET api_key_hash=$2, rate_limit_rpm=$3",
                s.id, hash_api_key(s.api_key), s.rate_limit_rpm,
            )
            await pg.execute("DELETE FROM audit_log WHERE tenant_id = $1", s.id)
        yield a, b
    finally:
        for s in (a, b):
            await pg.execute("DELETE FROM audit_log WHERE tenant_id = $1", s.id)
            await pg.execute("DELETE FROM tenants WHERE id = $1", s.id)
        await pg.close()


@pytest.mark.asyncio
async def test_rate_limit_returns_429_after_rpm_exceeded(seed_tenant_low_rpm):
    tenant = seed_tenant_low_rpm
    headers = {"Authorization": f"Bearer {tenant.api_key}"}
    async with LifespanManager(app):
        async with AsyncClient(transport=ASGITransport(app=app),
                                base_url="http://test") as ac:
            # rate_limit_rpm = 5 — first 5 calls 200, 6th call 429
            for i in range(5):
                r = await ac.get("/v1/cost-events", headers=headers)
                assert r.status_code == 200, f"call {i+1}: {r.status_code} {r.text}"
            r = await ac.get("/v1/cost-events", headers=headers)
            assert r.status_code == 429, r.text
            assert "retry-after" in {k.lower() for k in r.headers}


@pytest.mark.asyncio
async def test_rate_limit_isolated_per_tenant(seed_two_low_rpm):
    tenant_a, tenant_b = seed_two_low_rpm
    async with LifespanManager(app):
        async with AsyncClient(transport=ASGITransport(app=app),
                                base_url="http://test") as ac:
            # A exhausts (rpm=2)
            for _ in range(2):
                r = await ac.get("/v1/cost-events",
                    headers={"Authorization": f"Bearer {tenant_a.api_key}"})
                assert r.status_code == 200
            r = await ac.get("/v1/cost-events",
                headers={"Authorization": f"Bearer {tenant_a.api_key}"})
            assert r.status_code == 429
            # B unaffected
            r = await ac.get("/v1/cost-events",
                headers={"Authorization": f"Bearer {tenant_b.api_key}"})
            assert r.status_code == 200
