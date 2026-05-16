"""Audit middleware writes one row per request — for both authed and unauth'd traffic."""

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
    name: str
    api_key: str


@pytest_asyncio.fixture
async def seed_audit_tenant():
    pg = PostgresAdapter(DATABASE_URL)
    await pg.connect()
    key = f"audit_test_{uuid4().hex[:8]}"
    tid = f"org_audit_{uuid4().hex[:6]}"
    seed = TenantSeed(id=tid, name="Audit Test", api_key=key)
    try:
        await pg.execute(
            "INSERT INTO tenants (id, name, api_key_hash) VALUES ($1, $2, $3) "
            "ON CONFLICT (id) DO UPDATE SET api_key_hash=$3",
            tid, seed.name, hash_api_key(key),
        )
        # Clean any leftover audit rows for deterministic counts
        await pg.execute("DELETE FROM audit_log WHERE tenant_id = $1", tid)
        yield seed
    finally:
        await pg.execute("DELETE FROM audit_log WHERE tenant_id = $1", tid)
        await pg.execute("DELETE FROM tenants WHERE id = $1", tid)
        await pg.close()


@pytest.mark.asyncio
async def test_audit_logs_authenticated_request(seed_audit_tenant):
    tenant = seed_audit_tenant
    async with LifespanManager(app):
        async with AsyncClient(transport=ASGITransport(app=app),
                                base_url="http://test") as ac:
            response = await ac.get(
                "/v1/cost-events",
                headers={"Authorization": f"Bearer {tenant.api_key}"},
            )
    assert response.status_code == 200, response.text

    pg = PostgresAdapter(DATABASE_URL)
    await pg.connect()
    try:
        row = await pg.fetchrow(
            """SELECT method, path, status_code, tenant_id, latency_ms, request_id
               FROM audit_log
               WHERE tenant_id = $1
               ORDER BY occurred_at DESC LIMIT 1""",
            tenant.id,
        )
    finally:
        await pg.close()
    assert row is not None
    assert row["method"] == "GET"
    assert row["path"] == "/v1/cost-events"
    assert row["status_code"] == 200
    assert row["tenant_id"] == tenant.id
    assert row["latency_ms"] >= 0
    assert row["request_id"]  # non-empty


@pytest.mark.asyncio
async def test_audit_logs_unauthenticated_request():
    """Unauth'd requests still get audit rows — with NULL tenant_id.

    Filters by a unique request_id so the assertion is deterministic
    across parallel runs and prior test debris.
    """
    test_request_id = f"audit-test-unauth-{uuid4().hex}"
    async with LifespanManager(app):
        async with AsyncClient(transport=ASGITransport(app=app),
                                base_url="http://test") as ac:
            response = await ac.get(
                "/v1/cost-events",
                headers={"x-request-id": test_request_id},
            )
    assert response.status_code == 401

    pg = PostgresAdapter(DATABASE_URL)
    await pg.connect()
    try:
        row = await pg.fetchrow(
            """SELECT status_code, tenant_id, request_id FROM audit_log
               WHERE request_id = $1 ORDER BY occurred_at DESC LIMIT 1""",
            test_request_id,
        )
        # cleanup the test row
        await pg.execute("DELETE FROM audit_log WHERE request_id = $1", test_request_id)
    finally:
        await pg.close()
    assert row is not None
    assert row["status_code"] == 401
    assert row["tenant_id"] is None
    assert row["request_id"] == test_request_id


@pytest.mark.asyncio
async def test_audit_insert_failure_does_not_break_request(
    seed_audit_tenant, monkeypatch,
):
    """Even if audit_log INSERT fails, the request must complete normally.

    Verifies the middleware contract: "Failures inside the middleware NEVER
    fail the request." Patches PostgresAdapter.execute to raise only on SQL
    referencing audit_log — handler queries pass through unaffected.
    """
    from brainai_core.adapters import postgres as pg_module

    real_execute = pg_module.PostgresAdapter.execute

    async def selectively_failing_execute(self, sql, *args):
        if "audit_log" in sql:
            raise RuntimeError("simulated audit failure")
        return await real_execute(self, sql, *args)

    monkeypatch.setattr(
        pg_module.PostgresAdapter, "execute", selectively_failing_execute,
    )

    tenant = seed_audit_tenant
    async with LifespanManager(app):
        async with AsyncClient(transport=ASGITransport(app=app),
                                base_url="http://test") as ac:
            response = await ac.get(
                "/v1/cost-events",
                headers={"Authorization": f"Bearer {tenant.api_key}"},
            )

    # Despite audit INSERT failure, request returns normally
    assert response.status_code == 200, response.text
